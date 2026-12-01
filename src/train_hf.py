"""Unified training script for Harmonic-Focus AST (HF-AST).

Supports all three experimental regimes with identical evaluation protocol & output format
(final.json, preds_*.npz, adapter.pt) to train_final.py and train_ssl.py:
  --task det      HumBugDB mosquito detection (100% labels, Test A / Test B / SNR sweep)
  --task ssl      HumBugDB semi-supervised detection (--frac 0.30 / 0.10 / 0.05)
  --task species  BioDCASE 2026 CD-MSC cross-domain species classification (BA_unseen / BA_seen / DSG)

Clean ablations via flags:
  --lifter 0|1        Frequency-contrast spectral liftering residual ("de-tinting the mic")
  --multilayer 0|1    Learnable fusion of AST layers 7..12 (Miron et al., ICASSP 2026)
  --patch_focus 0|1   Dual-branch patch-focus audibility gate (h_fg vs h_bg)
  --lam_irm           Oracle local patch-SNR (IRM) supervision weight on patch gate
  --lam_orth          Foreground-background orthogonality |cos(h_fg, h_bg)| weight
  --lam_fg            Foreground clean-vs-noisy cosine alignment weight
  --lam_cf            Counterfactual noise twin loss (neg BCE + margin + zero-gate)
  --lam_kl            Unweighted clean-vs-noisy KL consistency weight
  --lam_anchor        L2 anchor on LoRA weights (prevents domain drift on CD-MSC)
  --cosine_head 0|1   Cosine-similarity classifier head (species)
  --mmd               RBF-MMD domain alignment weight in fp32 (species)
  --lora_top_k        Apply LoRA only to top-k AST blocks (default 12; e.g. 6 for CD-MSC)
  --class_balance 0|1 Class+domain balanced sampling for CD-MSC species
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_utils as au
from hf_ast import HarmonicFocusAST, compute_patch_irm
from train_lora import humbug_tables, cdmsc_tables, rbf_mmd, worker_init, N
from train_final import EvalSet, kl_consistency, det_report, sp_report, fit_temperature, SWEEP_SNRS
from train_ssl import split_labelled


def smooth_tile_crop(y, crop_n, target_n, train=True):
    """Crop any audio clip to exactly crop_n samples (destroying the 0.62s D5 duration shortcut)
    and smooth-tile to target_n samples with a 20 ms cosine cross-fade."""
    if len(y) > crop_n:
        s = np.random.randint(0, len(y) - crop_n + 1) if train else (len(y) - crop_n) // 2
        y = y[s : s + crop_n]
    elif len(y) < crop_n:
        y = au.fix_length(y, crop_n)
    # Apply tiny 10ms fade-in/out on edges so tiling has no click artifact across any domain
    fade = min(160, crop_n // 10)
    if fade > 0:
        w = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
        y = y.copy()
        y[:fade] *= w
        y[-fade:] *= w[::-1]
    return au.fix_length(y, target_n)


# ----------------------------------------------------------------------------- physics dataset
class HFViews(Dataset):
    """Returns (x_clean, x_mix, x_sig_part, x_noise_part, label, snr, domain).

    x_sig_part and x_noise_part are the EXACT additive signal and noise components inside x_mix
    (sharing peak scaling, out-of-band noise, and channel coloration), enabling:
      1. Exact patch-level Ideal Ratio Mask (local SNR) supervision on AST's 216 patches
      2. Exact counterfactual noise twin (x_noise_part) without the mosquito
    """

    def __init__(self, items, bg, mix=True, snr_range=(-10, 20), p_oob=0.5, p_col=0.5, return_parts=True, match_dur=0.0):
        self.items = items.reset_index(drop=True)
        self.bg = bg.reset_index(drop=True)
        self.mix = mix
        self.snr_range = snr_range
        self.p_oob = p_oob
        self.p_col = p_col
        self.return_parts = return_parts
        self.crop_n = int(match_dur * au.SR_MODEL) if match_dur > 0 else 0

    def __len__(self):
        return len(self.items)

    def _load(self, r, crop=True, apply_match=True):
        off = r.get("offset", np.nan)
        y = au.load_bandlimited(r["path"], offset=off, duration=au.WIN_S) if not pd.isna(off) else au.load_bandlimited(r["path"])
        if apply_match and self.crop_n > 0:
            return smooth_tile_crop(y, self.crop_n, N, train=True)
        if crop and len(y) > N:
            s = np.random.randint(0, len(y) - N + 1)
            y = y[s : s + N]
        if 0 < len(y) < N // 2:
            y = np.tile(y, int(np.ceil(N / len(y))))[:N]
        return au.fix_length(y, N)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        x = self._load(r, apply_match=True)
        x = np.roll(x * np.random.uniform(0.5, 1.5), np.random.randint(-800, 800)).astype(np.float32)

        x2 = x.copy()
        x_sig = x.copy()
        x_noi = np.zeros_like(x)
        s = np.float32(np.inf)

        if self.mix and len(self.bg):
            s = np.float32(np.random.uniform(*self.snr_range))
            b = self._load(self.bg.iloc[np.random.randint(len(self.bg))], apply_match=False)
            ex, _, _ = au.band_energy(x, au.SR_MODEL, au.BAND)
            eb, _, _ = au.band_energy(b, au.SR_MODEL, au.BAND)
            g = float(np.sqrt(ex / (eb * 10.0 ** (float(s) / 10.0))))
            raw = x + g * b
            pk = float(np.abs(raw).max())
            sc = 0.9 / pk if pk > 1.0 else 1.0
            x2 = (raw * sc).astype(np.float32)
            if self.return_parts:
                x_sig = (x * sc).astype(np.float32)
                x_noi = ((g * b) * sc).astype(np.float32)

            if np.random.rand() < self.p_oob:
                o = self._load(self.bg.iloc[np.random.randint(len(self.bg))], apply_match=False)
                lo = np.random.uniform(200, 350)
                hi = np.random.uniform(2500, 3500)
                inb_x2 = au._bandpass(x2, lo, hi, au.SR_MODEL)
                outb_o = o - au._bandpass(o, lo, hi, au.SR_MODEL)
                g_o = np.std(x2 - inb_x2) / (np.std(outb_o) + 1e-8)
                x2 = (inb_x2 + g_o * outb_o).astype(np.float32)
                if self.return_parts:
                    x_sig = au._bandpass(x_sig, lo, hi, au.SR_MODEL).astype(np.float32)
                    inb_n = au._bandpass(x_noi, lo, hi, au.SR_MODEL)
                    x_noi = (inb_n + g_o * outb_o).astype(np.float32)

            if np.random.rand() < self.p_col:
                st = np.random.get_state()
                x2 = au.channel_colour(x2)
                if self.return_parts:
                    np.random.set_state(st)
                    x_sig = au.channel_colour(x_sig)
                    np.random.set_state(st)
                    x_noi = au.channel_colour(x_noi)

        return (
            x.astype(np.float32),
            x2.astype(np.float32),
            x_sig.astype(np.float32),
            x_noi.astype(np.float32),
            int(r["label"]),
            s,
            int(r.get("domain", 0)),
        )


class MatchEvalSet(Dataset):
    """EvalSet with identical duration-matched cropping when match_dur > 0."""

    def __init__(self, items, match_dur=0.60):
        self.items = items.reset_index(drop=True)
        self.crop_n = int(match_dur * au.SR_MODEL)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        off = r.get("offset", np.nan)
        x = au.load_bandlimited(r["path"], offset=off, duration=au.WIN_S) if not pd.isna(off) else au.load_bandlimited(r["path"])
        x = smooth_tile_crop(x, self.crop_n, N, train=False)
        return x.astype(np.float32), int(r["label"]), int(r.get("domain", 0))


def make_loader(ds, bs, n_samples, workers, weights=None):
    if weights is not None:
        sampler = WeightedRandomSampler(weights, num_samples=n_samples, replacement=True)
    else:
        sampler = RandomSampler(ds, replacement=True, num_samples=n_samples)
    return DataLoader(
        ds,
        bs,
        sampler=sampler,
        num_workers=workers,
        worker_init_fn=worker_init,
        drop_last=True,
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def eval_logits(model, ds, dev, workers, amp_dtype, bs=64):
    model.eval()
    Z, Y = [], []
    for x, y, _ in DataLoader(ds, bs, num_workers=workers):
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=amp_dtype):
            z, _, _ = model(x.to(dev))
        Z.append(z.float().cpu().numpy())
        Y.append(y.numpy())
    Z = np.concatenate(Z)
    return (Z[:, 0] if Z.shape[1] == 1 else Z), np.concatenate(Y)


def safe_rbf_mmd(x, y):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return rbf_mmd(x.float(), y.float())


def all_domain_mmd(feat, dom):
    """Pairwise RBF-MMD across EVERY pair of domains present in the batch (fp32)."""
    with torch.autocast(device_type=feat.device.type, enabled=False):
        f = feat.float()
        uniq = torch.unique(dom)
        losses = []
        for i in range(len(uniq)):
            fi = f[dom == uniq[i]]
            if len(fi) < 2:
                continue
            for j in range(i + 1, len(uniq)):
                fj = f[dom == uniq[j]]
                if len(fj) < 2:
                    continue
                losses.append(rbf_mmd(fi, fj))
        return torch.stack(losses).mean() if losses else torch.zeros((), device=feat.device)


def all_domain_coral(feat, dom):
    """Pairwise CORAL (mean + covariance alignment) across all domains in batch (fp32)."""
    with torch.autocast(device_type=feat.device.type, enabled=False):
        f = F.normalize(feat.float(), dim=-1)
        uniq = torch.unique(dom)
        losses = []
        for i in range(len(uniq)):
            fi = f[dom == uniq[i]]
            if len(fi) < 3:
                continue
            mi = fi.mean(0, keepdim=True)
            ci = ((fi - mi).T @ (fi - mi)) / (len(fi) - 1)
            for j in range(i + 1, len(uniq)):
                fj = f[dom == uniq[j]]
                if len(fj) < 3:
                    continue
                mj = fj.mean(0, keepdim=True)
                cj = ((fj - mj).T @ (fj - mj)) / (len(fj) - 1)
                losses.append((mi - mj).pow(2).mean() + (ci - cj).pow(2).mean())
        return torch.stack(losses).mean() if losses else torch.zeros((), device=feat.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["det", "ssl", "species"], required=True)
    ap.add_argument("--frac", type=float, default=0.30, help="labelled fraction for --task ssl")
    ap.add_argument("--mu", type=int, default=2, help="unlabelled clips per labelled clip for --task ssl")
    ap.add_argument("--lam_u", type=float, default=1.0, help="unlabelled consistency weight for --task ssl")

    # Architecture toggles
    ap.add_argument("--lifter", type=int, default=1)
    ap.add_argument("--lifter_kernel", type=int, default=17)
    ap.add_argument("--fdy_stem", type=int, default=0, help="Frequency-Dynamic 2D Conv residual stem (Nam 2025)")
    ap.add_argument("--multilayer", type=int, default=1)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--patch_focus", type=int, default=1)
    ap.add_argument("--last_loops", type=int, default=0, help="LAST weight-shared looped harmonic refinement passes (e.g. 3)")
    ap.add_argument("--cosine_head", type=int, default=0)
    ap.add_argument("--token_adapter", type=int, default=0, help="lightweight residual MLP on multi-layer tokens")
    ap.add_argument("--match_dur", type=float, default=0.0, help="if >0, crop & smooth-tile all clips to this duration (e.g. 0.60s for CD-MSC)")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--full_ft", action="store_true")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_top_k", type=int, default=12)

    # 2025-2026 SSL toggles
    ap.add_argument("--ssl_mode", choices=["kl", "sst"], default="kl", help="unlabelled SSL objective: kl (consistency) or sst (2025 self-adaptive thresholding)")
    ap.add_argument("--sst_mom", type=float, default=0.995, help="EMA momentum for SST global/class confidence thresholds")
    ap.add_argument("--focus_protect", type=int, default=0, help="Focus-Protected Strong Aug: mask low-focus bg patches while protecting mosquito patches")
    ap.add_argument("--fp_drop", type=float, default=0.40, help="fraction of low-focus background patches dropped when --focus_protect 1")
    ap.add_argument("--cond_mixup", type=int, default=0, help="ATST-SEDv2 conditional mixup on unlabelled pairs")
    ap.add_argument("--lam_nce", type=float, default=0.0, help="InfoNCE embedding contrastive loss weight on unlabelled clean/strong pairs")

    # Loss weights
    ap.add_argument("--lam_kl", type=float, default=1.0)
    ap.add_argument("--lam_irm", type=float, default=0.5, help="local patch-SNR spotlight supervision")
    ap.add_argument("--lam_orth", type=float, default=0.1, help="foreground-background orthogonality")
    ap.add_argument("--lam_fg", type=float, default=0.25, help="foreground clean-vs-noisy cosine alignment")
    ap.add_argument("--lam_cf", type=float, default=0.5, help="counterfactual noise twin loss")
    ap.add_argument("--lam_anchor", type=float, default=0.0, help="L2 anchor on LoRA parameters")
    ap.add_argument("--mmd", type=float, default=0.0, help="RBF-MMD weight (species)")
    ap.add_argument("--all_mmd", type=float, default=0.0, help="pairwise ALL-domain RBF-MMD weight")
    ap.add_argument("--coral", type=float, default=0.0, help="pairwise ALL-domain CORAL weight")
    ap.add_argument("--lam_dom_bg", type=float, default=0.0, help="route domain identity into Background Bucket h_bg")
    ap.add_argument("--lam_dom_adv", type=float, default=0.0, help="adversarial GRL scrubbing domain from Mosquito Bucket h_fg")
    ap.add_argument("--class_balance", type=int, default=1, help="class+domain balanced sampler (species)")
    ap.add_argument("--label_smooth", type=float, default=0.0, help="label smoothing for species CE")

    # Training schedule
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps_per_epoch", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sweep_n", type=int, default=200)
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/final.json"):
        print("already finished:", a.out)
        return

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = dev.type == "cuda" and not use_bf16

    binary = a.task in ("det", "ssl")
    n_cls = 1 if binary else 9
    need_parts = (a.patch_focus and a.lam_irm > 0) or (a.lam_cf > 0)

    # ------------------------------------------------------------------ data
    split_info = None
    if binary:
        trn, val, teA, teB, bg = humbug_tables(a.root)
        win = pd.read_parquet(f"{a.root}/data/humbug_windows.parquet")
        win = win[win.exists]
        bg_eval = win[win.bg_pool == "pool_eval"]
        tests = {"val": val, "testA": teA, "testB": teB}
        if a.limit:
            trn = trn.sample(min(len(trn), a.limit), random_state=0)
            tests = {k: v.groupby("label").head(max(2, a.limit // 8)) for k, v in tests.items()}
            a.sweep_n = min(a.sweep_n, max(2, a.limit // 8))
        if a.task == "ssl":
            lab, unl = split_labelled(trn, a.frac, a.seed)
            split_info = {
                "labelled_windows": len(lab),
                "labelled_recordings": int(lab.id.nunique()),
                "unlabelled_windows": len(unl),
                "unlabelled_recordings": int(unl.id.nunique()),
                "labelled_window_frac": len(lab) / max(len(trn), 1),
            }
            print("ssl split:", json.dumps(split_info), flush=True)
        else:
            lab, unl = trn, trn.iloc[:0]
        sample_weights = None
    else:
        trn, val, te, _ = cdmsc_tables(a.root, per_cell=600)
        bg = pd.read_parquet(f"{a.root}/data/esc50_bg.parquet")
        bg_eval = None
        tests = {"val": val, "test": te}
        if a.limit:
            trn = trn.sample(min(len(trn), a.limit), random_state=0)
            tests = {k: v.groupby("label").head(max(2, a.limit // 9)) for k, v in tests.items()}
        lab, unl = trn, trn.iloc[:0]
        sample_weights = None
        if a.class_balance:
            # Equal probability per species; within each species, inverse-sqrt balanced across domains
            sp_cnt = lab.groupby("label")["label"].transform("count").values.astype(np.float64)
            cell_cnt = lab.groupby(["label", "domain"])["label"].transform("count").values.astype(np.float64)
            n_dom_per_sp = lab.groupby("label")["domain"].transform("nunique").values.astype(np.float64)
            sample_weights = (1.0 / (sp_cnt ** 0.5 * cell_cnt ** 0.5 * n_dom_per_sp ** 0.5))
            sample_weights = torch.tensor(sample_weights / sample_weights.sum(), dtype=torch.double)

    # Remap training domain labels cleanly to 0 .. n_dom-1
    if "domain" in lab.columns:
        uniq_doms = sorted(lab["domain"].unique())
        d_map = {v: idx for idx, v in enumerate(uniq_doms)}
        lab = lab.copy()
        lab["domain"] = lab["domain"].map(d_map).astype(int)
        n_domains = len(uniq_doms) if (a.lam_dom_bg > 0 or a.lam_dom_adv > 0) else 0
    else:
        n_domains = 0

    dl_l = make_loader(
        HFViews(lab, bg, mix=True, return_parts=need_parts, match_dur=a.match_dur),
        a.bs,
        a.steps_per_epoch * a.bs,
        a.workers,
        weights=sample_weights,
    )
    dl_u = (
        make_loader(
            HFViews(unl, bg, mix=True, return_parts=need_parts, match_dur=a.match_dur),
            a.bs * a.mu,
            a.steps_per_epoch * a.bs * a.mu,
            a.workers,
        )
        if a.task == "ssl"
        else None
    )

    def make_eval_ds(df):
        return MatchEvalSet(df, match_dur=a.match_dur) if a.match_dur > 0 else EvalSet(df)

    # ------------------------------------------------------------------ model
    model = HarmonicFocusAST(
        n_out=n_cls,
        lora_r=a.lora_r,
        frozen=a.frozen,
        full_ft=a.full_ft,
        n_genus=0 if binary else 3,
        n_domains=n_domains,
        use_lifter=bool(a.lifter),
        lifter_kernel=a.lifter_kernel,
        use_multilayer=bool(a.multilayer),
        n_layers=a.n_layers,
        use_patch_focus=bool(a.patch_focus),
        cosine_head=bool(a.cosine_head),
        lora_top_k=a.lora_top_k,
        token_adapter=bool(a.token_adapter),
        use_fdy_stem=bool(a.fdy_stem),
        last_loops=a.last_loops,
        use_proj=(a.lam_nce > 0),
    ).to(dev)
    genus_map = torch.tensor([0, 0, 2, 1, 1, 1, 2, 1, 1], device=dev)

    params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"task={a.task} trainable={sum(p.numel() for p in params):,} dev={dev} dtype={amp_dtype} "
        f"lifter={a.lifter} fdy={a.fdy_stem} ml={a.multilayer} pf={a.patch_focus} loops={a.last_loops} "
        f"ssl={a.ssl_mode} fp={a.focus_protect} cmix={a.cond_mixup} nce={a.lam_nce} "
        f"irm={a.lam_irm} cf={a.lam_cf} kl={a.lam_kl} anchor={a.lam_anchor} mmd={a.mmd} all_mmd={a.all_mmd} coral={a.coral}",
        flush=True,
    )

    opt = torch.optim.AdamW(params, lr=a.lr if not a.full_ft else 2.5e-5, weight_decay=0.01)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=total, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=use_scaler)

    def trainable_sd():
        keep_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep_keys}

    ep0, step, log = 0, 0, []
    # SST (2025) smooth self-adaptive threshold EMA state (global + per-class [neg, pos])
    sst_tau_g = 0.55
    sst_p_cls = [0.55, 0.55]
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"], strict=False)
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        if use_scaler and "scaler" in c:
            scaler.load_state_dict(c["scaler"])
        ep0, step, log = c["epoch"] + 1, c["step"], c["log"]
        sst_tau_g = c.get("sst_tau_g", sst_tau_g)
        sst_p_cls = c.get("sst_p_cls", sst_p_cls)
        torch.set_rng_state(c["rng"].cpu())
        np.random.set_state(c["np_rng"])
        print(f"resumed from epoch {ep0}", flush=True)

    # ------------------------------------------------------------------ train loop
    for ep in range(ep0, a.epochs):
        model.train()
        t0 = time.time()
        agg, ag_irm, ag_cf, ag_mask = [], [], [], []
        it_u = iter(dl_u) if dl_u is not None else None

        for x1, x2, x_sig, x_noi, y, s, d in dl_l:
            x1, x2 = x1.to(dev), x2.to(dev)
            y, s, d = y.to(dev), s.to(dev).float(), d.to(dev)
            if need_parts:
                x_sig, x_noi = x_sig.to(dev), x_noi.to(dev)

            # Compute exact patch-IRM outside autocast (fp32, no grad)
            irm_l = None
            if a.patch_focus and a.lam_irm > 0:
                irm_l = compute_patch_irm(x_sig, x_noi)  # (B, 216)

            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=amp_dtype):
                B = len(y)
                prog = float(step) / max(total, 1)
                grl_s = float(2.0 / (1.0 + np.exp(-5.0 * prog)) - 1.0)
                out_l = model(torch.cat([x1, x2], dim=0), return_all=True, grl_scale=grl_s)
                z1, z2 = out_l["logits"].chunk(2)
                fg1, fg2 = out_l["h_fg"].chunk(2)
                bg1, bg2 = (out_l["h_bg"].chunk(2) if out_l["h_bg"] is not None else (None, None))
                gl1, gl2 = (out_l["gate_logits"].chunk(2) if out_l["gate_logits"] is not None else (None, None))

                # 1. Supervised loss on both views
                yy = torch.cat([y, y], dim=0)
                if binary:
                    loss = F.binary_cross_entropy_with_logits(out_l["logits"].squeeze(-1), yy.float())
                else:
                    loss = F.cross_entropy(out_l["logits"], yy, label_smoothing=a.label_smooth)
                    if out_l["genus"] is not None:
                        loss = loss + 0.5 * F.cross_entropy(out_l["genus"], genus_map[yy])

                # 2. Clean-vs-noisy KL consistency
                if a.lam_kl > 0:
                    loss = loss + a.lam_kl * kl_consistency(z1, z2, binary).mean()

                # 3. Local Patch-SNR (IRM) Spotlight Supervision
                l_irm_val = 0.0
                if a.patch_focus and a.lam_irm > 0 and gl2 is not None:
                    with torch.autocast(device_type=dev.type, enabled=False):
                        if binary:
                            # Positive clips -> oracle IRM; negative clips -> 0 everywhere
                            tgt_irm = torch.where(y[:, None] == 1, irm_l, torch.zeros_like(irm_l))
                        else:
                            # Species clips are all mosquitoes -> spotlight harmonic ridges
                            tgt_irm = irm_l
                        l_irm = F.binary_cross_entropy_with_logits(gl2.float(), tgt_irm.float())
                    loss = loss + a.lam_irm * l_irm
                    l_irm_val = float(l_irm.detach())

                # 4. Foreground-background orthogonality + foreground invariance
                if a.patch_focus and bg2 is not None and a.lam_orth > 0:
                    with torch.autocast(device_type=dev.type, enabled=False):
                        l_orth = F.cosine_similarity(fg2.float(), bg2.float().detach(), dim=-1).abs().mean()
                    loss = loss + a.lam_orth * l_orth
                if a.lam_fg > 0:
                    with torch.autocast(device_type=dev.type, enabled=False):
                        l_fg = (1.0 - F.cosine_similarity(fg2.float(), fg1.float().detach(), dim=-1)).mean()
                    loss = loss + a.lam_fg * l_fg

                # 5. Counterfactual noise twin (exact noise without mosquito)
                l_cf_val = 0.0
                if a.lam_cf > 0:
                    mp = ((y == 1) if binary else torch.ones_like(y, dtype=torch.bool)) & torch.isfinite(s)
                    if mp.any():
                        out_cf = model(x_noi[mp], return_all=True)
                        with torch.autocast(device_type=dev.type, enabled=False):
                            l_cf = torch.zeros((), device=dev)
                            if binary:
                                zc = out_cf["logits"].float().squeeze(-1)
                                zm = z2.float().squeeze(-1)[mp]
                                l_cf = l_cf + F.binary_cross_entropy_with_logits(zc, torch.zeros_like(zc))
                                l_cf = l_cf + F.relu(1.0 - (zm - zc)).mean()
                            if a.patch_focus and out_cf["gate_logits"] is not None:
                                # Pure background twin must have patch spotlight = 0 everywhere!
                                l_cf = l_cf + 0.5 * F.binary_cross_entropy_with_logits(
                                    out_cf["gate_logits"].float(), torch.zeros_like(out_cf["gate_logits"].float())
                                )
                        loss = loss + a.lam_cf * l_cf
                        l_cf_val = float(l_cf.detach())

                # 6. Pretrained LoRA anchor + fp32 domain alignment + Dual-Bucket disentanglement
                if a.lam_anchor > 0 and not a.frozen and not a.full_ft:
                    loss = loss + a.lam_anchor * model.lora_anchor_loss()
                if a.mmd > 0 and len(torch.unique(d)) > 1:
                    dm = d == torch.mode(d).values
                    if dm.any() and (~dm).any():
                        loss = loss + a.mmd * safe_rbf_mmd(fg1[dm], fg1[~dm])
                if a.all_mmd > 0 and len(torch.unique(d)) > 1:
                    loss = loss + a.all_mmd * all_domain_mmd(fg1, d)
                if a.coral > 0 and len(torch.unique(d)) > 1:
                    loss = loss + a.coral * all_domain_coral(fg1, d)
                if a.lam_dom_bg > 0 and out_l["z_dom_bg"] is not None:
                    # Route recording-domain cues explicitly into Background Bucket h_bg
                    loss = loss + a.lam_dom_bg * F.cross_entropy(out_l["z_dom_bg"][:B], d)
                if a.lam_dom_adv > 0 and out_l["z_dom_fg"] is not None:
                    # Adversarially scrub recording-domain cues out of Mosquito Bucket h_fg (GRL)
                    loss = loss + a.lam_dom_adv * F.cross_entropy(out_l["z_dom_fg"][:B], d)

                # 7. Semi-supervised unlabelled branch (KL / SST 2025 + Focus-Protected Aug + Cond-Mixup + InfoNCE + Patch-IRM!)
                if it_u is not None:
                    u1, u2, u_sig, u_noi, _, _, _ = next(it_u)
                    u1, u2 = u1.to(dev), u2.to(dev)
                    with torch.no_grad():
                        out_uw = model(u1, return_all=True)
                        zw = out_uw["logits"].float()
                        pw = torch.sigmoid(zw.squeeze(-1))
                        fg_uw = out_uw["h_fg"].float()
                        ap_uw = out_uw["a_p"].float() if out_uw["a_p"] is not None else None
                        proj_uw = out_uw["proj"].float() if out_uw["proj"] is not None else None

                    # Optional Focus-Protected Strong Augmentation (Sept 2026 Dual-Domain idea):
                    # Mask ~40% of LOW-focus background patches while protecting HIGH-focus mosquito patches!
                    keep_mask = None
                    if a.focus_protect and ap_uw is not None:
                        with torch.no_grad():
                            is_pos_pred = (pw > 0.5)[:, None]
                            # Protect patches with high focus on predicted mosquito clips
                            protected = is_pos_pred & (ap_uw >= 0.35)
                            rand_drop = torch.rand_like(ap_uw) < a.fp_drop
                            keep_mask = (~(rand_drop & (~protected))).float()

                    out_us = model(u2, return_all=True, patch_keep_mask=keep_mask)
                    zs = out_us["logits"].float()

                    if a.ssl_mode == "sst":
                        # SST / SAT-SED (2025): smooth EMA global + per-class self-adaptive thresholding
                        with torch.no_grad():
                            conf = torch.maximum(pw, 1.0 - pw)
                            pl = (pw >= 0.5).float()
                            m_mom = a.sst_mom
                            sst_tau_g = m_mom * sst_tau_g + (1.0 - m_mom) * float(conf.mean().item())
                            for cls_i in (0, 1):
                                cm = (pl == cls_i)
                                if cm.any():
                                    sst_p_cls[cls_i] = m_mom * sst_p_cls[cls_i] + (1.0 - m_mom) * float(conf[cm].mean().item())
                            p_max = max(sst_p_cls[0], sst_p_cls[1], 1e-6)
                            tau_0 = float(np.clip(sst_tau_g * (sst_p_cls[0] / p_max), 0.50, 0.95))
                            tau_1 = float(np.clip(sst_tau_g * (sst_p_cls[1] / p_max), 0.50, 0.95))
                            thr = torch.where(pl > 0.5, torch.full_like(pw, tau_1), torch.full_like(pw, tau_0))
                            mask_u = (conf >= thr).float()
                        with torch.autocast(device_type=dev.type, enabled=False):
                            bce_u = F.binary_cross_entropy_with_logits(zs.squeeze(-1), pl, reduction="none")
                            lu = (bce_u * mask_u).mean()
                        ag_mask.append(float(mask_u.mean().item()))
                    else:
                        lu = kl_consistency(zw, zs, True).mean()

                    # Optional ATST-SEDv2 Conditional Mixup on unlabelled strong views (SMC 2026)
                    if a.cond_mixup:
                        Bu = u2.shape[0]
                        perm = torch.randperm(Bu, device=dev)
                        lam_m = torch.from_numpy(np.random.beta(0.5, 0.5, size=(Bu,)).astype(np.float32)).to(dev)
                        u2_mix = lam_m[:, None] * u2 + (1.0 - lam_m[:, None]) * u2[perm]
                        pw_mix = (lam_m * pw + (1.0 - lam_m) * pw[perm]).clamp(1e-5, 1.0 - 1e-5).detach()
                        out_um = model(u2_mix, return_all=True)
                        # Conditional gate: apply mixup pseudo-label loss where clips genuinely mix
                        is_mixed = (torch.maximum(lam_m, 1.0 - lam_m) < 0.85).float()
                        with torch.autocast(device_type=dev.type, enabled=False):
                            zm = out_um["logits"].float().squeeze(-1)
                            bce_mix = F.binary_cross_entropy_with_logits(zm, pw_mix, reduction="none")
                            if is_mixed.sum() > 0:
                                lu = lu + 0.5 * (bce_mix * is_mixed).sum() / (is_mixed.sum() + 1e-6)

                    # Optional InfoNCE embedding contrastive loss on unmixed clean/noisy pairs (ATST-SEDv2)
                    if a.lam_nce > 0 and proj_uw is not None and out_us["proj"] is not None:
                        with torch.autocast(device_type=dev.type, enabled=False):
                            z_q = F.normalize(out_us["proj"].float(), dim=-1)
                            z_k = F.normalize(proj_uw.float().detach(), dim=-1)
                            sim = (z_q @ z_k.T) / 0.15
                            tgt_nce = torch.arange(len(z_q), device=dev)
                            lu = lu + a.lam_nce * F.cross_entropy(sim, tgt_nce)

                    if a.patch_focus and a.lam_irm > 0 and out_us["gate_logits"] is not None:
                        irm_u = compute_patch_irm(u_sig.to(dev), u_noi.to(dev))
                        with torch.autocast(device_type=dev.type, enabled=False):
                            # Soft self-guided spotlight: pw * local_IRM (mosquito -> spotlight; bg -> 0)
                            tgt_u = (pw[:, None] * irm_u).detach()
                            # Don't penalise dropped background patches inside focus_protect
                            if keep_mask is not None:
                                irm_bce = F.binary_cross_entropy_with_logits(
                                    out_us["gate_logits"].float(), tgt_u, reduction="none"
                                )
                                lu = lu + 0.5 * a.lam_irm * (irm_bce * keep_mask).sum() / (keep_mask.sum() + 1e-6)
                            else:
                                lu = lu + 0.5 * a.lam_irm * F.binary_cross_entropy_with_logits(
                                    out_us["gate_logits"].float(), tgt_u
                                )
                    if a.lam_fg > 0:
                        with torch.autocast(device_type=dev.type, enabled=False):
                            lu = lu + 0.5 * a.lam_fg * (
                                1.0 - F.cosine_similarity(out_us["h_fg"].float(), fg_uw.detach(), dim=-1)
                            ).mean()
                    loss = loss + a.lam_u * lu

            opt.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
            step += 1
            agg.append(float(loss.detach()))
            ag_irm.append(l_irm_val)
            ag_cf.append(l_cf_val)

        res = {
            "epoch": ep,
            "loss": float(np.nanmean(agg)),
            "loss_irm": float(np.nanmean(ag_irm)),
            "loss_cf": float(np.nanmean(ag_cf)),
            "nan_steps": int(np.isnan(agg).sum()),
            "sec": time.time() - t0,
        }
        if a.lifter:
            res["lifter_gamma"] = float(model.lifter_gamma.detach().cpu())
        if a.multilayer:
            res["layer_w"] = [round(float(x), 3) for x in F.softmax(model.layer_logits.detach().float(), dim=0).cpu()]
        if a.ssl_mode == "sst" and ag_mask:
            p_max = max(sst_p_cls[0], sst_p_cls[1], 1e-6)
            res["sst_tau_neg"] = round(float(np.clip(sst_tau_g * (sst_p_cls[0] / p_max), 0.50, 0.95)), 4)
            res["sst_tau_pos"] = round(float(np.clip(sst_tau_g * (sst_p_cls[1] / p_max), 0.50, 0.95)), 4)
            res["sst_mask_rate"] = round(float(np.mean(ag_mask)), 4)
        if ep == a.epochs - 1 or ep % 3 == 2:
            zv, yv = eval_logits(model, make_eval_ds(tests["val"]), dev, a.workers, amp_dtype)
            res["val"] = det_report(zv, yv) if binary else sp_report(zv, yv)
        print(json.dumps(res), flush=True)
        log.append(res)

        if not a.full_ft:
            state = {
                "model": trainable_sd(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
                "step": step,
                "log": log,
                "sst_tau_g": sst_tau_g,
                "sst_p_cls": sst_p_cls,
                "rng": torch.get_rng_state(),
                "np_rng": np.random.get_state(),
            }
            if use_scaler:
                state["scaler"] = scaler.state_dict()
            torch.save(state, ck + ".tmp")
            os.replace(ck + ".tmp", ck)

    # ------------------------------------------------------------------ final eval
    out = {"args": vars(a), "log": log}
    if split_info is not None:
        out["split"] = split_info
    if a.lifter:
        out["lifter_gamma"] = float(model.lifter_gamma.detach().cpu())
    if a.multilayer:
        out["layer_weights"] = [float(x) for x in F.softmax(model.layer_logits.detach().float(), dim=0).cpu()]

    Z = {k: eval_logits(model, make_eval_ds(v), dev, a.workers, amp_dtype) for k, v in tests.items()}
    T = fit_temperature(*Z["val"], binary)
    T = float(np.clip(T, 0.1, 20.0)) if np.isfinite(T) else 1.0
    out["temperature"] = T
    for k, (z, y) in Z.items():
        if "id" in tests[k].columns:
            np.savez_compressed(f"{a.out}/preds_{k}.npz", z=z, y=y, id=tests[k].id.astype(str).values.astype("U"))
        else:
            np.savez_compressed(f"{a.out}/preds_{k}.npz", z=z, y=y)
        if binary:
            out[k] = det_report(z, y)
            out[k + "_ts"] = det_report(z, y, T)
        else:
            part = tests[k].partition.values if "partition" in tests[k] else None
            out[k] = sp_report(z, y, part)
            out[k + "_ts"] = sp_report(z, y, part, T)
            # Also log per-species unseen recall for deep diagnostics
            if part is not None:
                m_u = part == "unseen"
                pred_u = z[m_u].argmax(1)
                y_u = y[m_u]
                out["recall_unseen_per_species"] = {
                    str(c): float((pred_u[y_u == c] == c).mean()) if (y_u == c).any() else float("nan")
                    for c in range(9)
                }

    if binary:
        sw = teA.sample(frac=1, random_state=0).groupby("label").head(a.sweep_n)
        out["sweep"] = {}
        for snr in SWEEP_SNRS + [None]:
            z, y = eval_logits(model, EvalSet(sw, bg_eval, snr, seed=1), dev, a.workers, amp_dtype)
            key = "clean" if snr is None else str(snr)
            out["sweep"][key] = det_report(z, y)
            np.savez_compressed(f"{a.out}/preds_sweep_{key}.npz", z=z, y=y, id=sw.id.astype(str).values.astype("U"))

    if not a.full_ft:
        torch.save(trainable_sd(), f"{a.out}/adapter.pt")
    json.dump(out, open(f"{a.out}/final.json", "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    summary_keys = ("testA", "testB", "sweep") if binary else ("val", "test", "recall_unseen_per_species")
    print("FINAL", json.dumps({k: out[k] for k in summary_keys if k in out}), flush=True)


if __name__ == "__main__":
    main()
