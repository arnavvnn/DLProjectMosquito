"""LoRA fine-tuning of the AudioSet AST with an SNR-weighted consistency loss.

Tasks
  det      HumBugDB mosquito event detection (official split: train / Test A / Test B)
  species  BioDCASE 2026 CD-MSC species classification (official dev split, BA_unseen)

Arms (--mode)
  h0       two views, hard-label loss on both (noise mixing as augmentation)  [main control]
  fixed    h0 + consistency KL with weight 1
  snr      h0 + consistency KL weighted by w(s) = sigmoid(a (s - s0(t)))      [proposed]
  clean    single clean view only (no background mixing)
  frozen   LoRA disabled, head only (linear probe on frozen AST)
Optional: --mmd > 0 adds an RBF-MMD term between domains (species task),
          --full_ft trains all AST weights instead of LoRA (capacity control).

Loss (per batch):
  L = CE(z1, y) + lam_sup CE(z2, y) + lam_c * mean_i[ w(s_i) KL(stopgrad p1_i || p2_i) ] + mmd * MMD
Gradient on view-2 logits: (lam_sup + lam_c w) p2 - (lam_sup y + lam_c w p1_detached)

Runs on a Colab / Kaggle T4 (AMP). On CPU use --limit for smoke tests.
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
import audio_utils as au
from ast_short import load_ast_short

N = int(au.WIN_S * au.SR_MODEL)


# ----------------------------------------------------------------------------- data
class TwoViewDataset(Dataset):
    """Returns (view1, view2, label, snr, domain). view2 is the acquisition-perturbed copy."""

    def __init__(self, items, bg_items, two_view=True, snr_range=(-10, 20), p_oob=0.5, p_col=0.5,
                 train=True, seed=0):
        self.items, self.bg = items.reset_index(drop=True), bg_items.reset_index(drop=True)
        self.two_view, self.snr_range, self.p_oob, self.p_col, self.train = two_view, snr_range, p_oob, p_col, train
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def _load(self, r):
        if "offset" in r and not pd.isna(r["offset"]):
            y = au.load_bandlimited(r["path"], offset=r["offset"], duration=au.WIN_S)
        else:
            y = au.load_bandlimited(r["path"])
        if self.train and len(y) > N:            # random crop for long clips
            s = np.random.randint(0, len(y) - N + 1); y = y[s:s + N]
        return au.fix_length(y, N)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        x = self._load(r)
        if self.train:                            # view-1 light augmentation: gain and shift
            x = np.roll(x * np.random.uniform(0.5, 1.5), np.random.randint(-800, 800)).astype(np.float32)
        x2, s = x, np.float32(np.nan)
        if self.two_view and len(self.bg):
            b = self._load(self.bg.iloc[np.random.randint(len(self.bg))])
            s = np.float32(np.random.uniform(*self.snr_range))
            x2 = au.mix_at_inband_snr(x, b, s)
            if np.random.rand() < self.p_oob:
                x2 = au.out_of_band_replace(x2, self._load(self.bg.iloc[np.random.randint(len(self.bg))]))
            if np.random.rand() < self.p_col:
                x2 = au.channel_colour(x2)
        return x, x2, int(r["label"]), s, int(r.get("domain", 0))


def worker_init(i):
    np.random.seed((torch.initial_seed() + i) % 2**32)


def humbug_tables(root, n_per_cell=None):
    win = pd.read_parquet(f"{root}/data/humbug_windows.parquet")
    win = win[win.exists]
    tr = win[(win.split == "train") & (win.bg_pool != "pool_eval")]
    if n_per_cell:
        tr = tr.sample(frac=1, random_state=0).groupby(["experiment", "label"]).head(n_per_cell)
    tr = tr.assign(domain=tr.experiment.astype("category").cat.codes)
    bg = win[win.bg_pool == "pool_train"]
    # validation = one whole held-out training experiment (no test-site information)
    val = tr[tr.experiment == "Thailand/cup/telinga"]
    trn = tr[tr.experiment != "Thailand/cup/telinga"]
    return trn, val, win[win.split == "testA"], win[win.split == "testB"], bg


def cdmsc_tables(root, per_cell=600):
    d = f"{root}/data/cdmsc/Development_data"
    meta = json.load(open(f"{d}/metadata/split_summary.json"))
    unseen = meta.get("unseen_domain_by_species", {})
    def read(name):
        ids = [l.strip() for l in open(f"{d}/metadata/{name}") if l.strip()]
        t = pd.DataFrame({"id": ids})
        p = t.id.str.extract(r"S_(\d+)_D_(\d+)_")
        t["label"] = p[0].astype(int) - 1; t["domain"] = p[1].astype(int)
        t["path"] = f"{d}/raw_audio/" + t.id + ("" if t.id.iloc[0].endswith(".wav") else ".wav")
        return t
    tr, va, te = read("Training_ids.txt"), read("Validation_ids.txt"), read("Test_ids.txt")
    # cap each (species, domain) cell so the 98 %-D5 imbalance does not dominate an epoch
    tr = tr.sample(frac=1, random_state=0).groupby(["label", "domain"]).head(per_cell)
    names = [s["species"] for s in meta["species_summary"]]      # species ID k+1 = names[k] (official order)
    unseen_dom = {k: int(unseen[n].lstrip("D")) for k, n in enumerate(names)}
    te["partition"] = np.where(te.domain.values == te.label.map(unseen_dom).values, "unseen", "seen")
    va = va.sample(min(len(va), 3000), random_state=0)          # validation subsample for speed
    return tr, va, te, pd.DataFrame(columns=tr.columns)  # background pool supplied separately


# ----------------------------------------------------------------------------- model
class ASTClassifier(nn.Module):
    def __init__(self, n_out, lora_r=8, full_ft=False, frozen=False, n_genus=0):
        super().__init__()
        self.fe, self.ast = load_ast_short(192)
        if full_ft:
            pass
        elif frozen:
            for p in self.ast.parameters(): p.requires_grad = False
        else:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, target_modules=os.environ.get("LORA_TARGETS", "q_proj,v_proj").split(","))
            self.ast = get_peft_model(self.ast, cfg)
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.1), nn.Linear(768, n_out))
        self.genus = nn.Linear(768, n_genus) if n_genus else None
        mean, std = self.fe.mean, self.fe.std
        import torchaudio
        self.fbank = lambda w: torch.stack([
            (torchaudio.compliance.kaldi.fbank(x.unsqueeze(0) - x.mean(), htk_compat=True, sample_frequency=16000,
                                               use_energy=False, window_type="hanning", num_mel_bins=128,
                                               dither=0.0, frame_shift=10)[:192] - mean) / (2 * std) for x in w])

    def add_arch(self, pool="mean", harm=False, bandgate=False):
        """Architectural variants borrowed from other fields.
        pool='attn': gated attention-MIL pooling over patch tokens (computational pathology, Ilse et al. 2018):
                     a faint mosquito occupies few time-frequency patches, and mean pooling dilutes it.
        harm: harmonic stacking of the log-mel input (pitch detection / pulsar harmonic summing): each bin also
              sees the mean energy at 2x, 3x and 4x its frequency, so a wingbeat f0 with harmonics lights up.
        bandgate: input-adaptive frequency-band gating (RFI excision in radio astronomy): per-bin gates predicted
                  from each clip's per-bin mean/std can switch off bands dominated by interference."""
        self.pool_mode = pool
        if pool == "attn":
            self.head_attn_v = nn.Linear(768, 128); self.head_attn_u = nn.Linear(768, 128); self.head_attn_w = nn.Linear(128, 1)
        if harm:
            import math as _m
            mel = lambda f: 1127 * _m.log(1 + f / 700.0); imel = lambda m: 700 * (_m.exp(m / 1127) - 1)
            lo, hi = mel(20.0), mel(8000.0); centres = [imel(lo + (hi - lo) * (i + 1) / 129) for i in range(128)]
            mels = torch.tensor([mel(c) for c in centres])
            idx = []
            for k in (2, 3, 4):
                tgt = torch.tensor([mel(min(k * c, 7999.0)) for c in centres])
                idx.append(torch.argmin((mels[None, :] - tgt[:, None]).abs(), 1))
            self.register_buffer("harm_idx", torch.stack(idx))          # (3, 128)
            self.head_harm_alpha = nn.Parameter(torch.tensor(0.0))
        self.harm = harm
        if bandgate:
            self.head_gate = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 128))
            nn.init.zeros_(self.head_gate[2].weight); nn.init.constant_(self.head_gate[2].bias, 3.0)
        self.bandgate = bandgate

    def forward(self, wav):
        feats = self.fbank(wav)
        if feats.shape[1] < 192:
            feats = F.pad(feats, (0, 0, 0, 192 - feats.shape[1]))
        if self.training and getattr(self, "feat_aug", None) is not None:
            feats = self.feat_aug(feats)
        if getattr(self, "bandgate", False):
            st = torch.cat([feats.mean(1), feats.std(1)], -1)
            g = torch.sigmoid(self.head_gate(st.float())).to(feats.dtype)
            feats = feats * g[:, None, :]
        if getattr(self, "harm", False):
            H = torch.stack([feats[:, :, i] for i in self.harm_idx]).mean(0)
            feats = feats + self.head_harm_alpha.to(feats.dtype) * H
        h = self.ast(input_values=feats).last_hidden_state
        if getattr(self, "pool_mode", "mean") == "attn":
            t = h[:, 2:].float()
            a = self.head_attn_w(torch.tanh(self.head_attn_v(t)) * torch.sigmoid(self.head_attn_u(t)))
            emb = (torch.softmax(a, 1) * t).sum(1).to(h.dtype)
        else:
            emb = h[:, 2:].mean(1)
        return self.head(emb), (self.genus(emb) if self.genus is not None else None), emb


def rbf_mmd(x, y):
    xy = torch.cat([x, y]); d = torch.cdist(xy, xy) ** 2
    bw = d.detach().median() + 1e-6
    k = sum(torch.exp(-d / (bw * s)) for s in (0.5, 1, 2))
    n = len(x)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


# ----------------------------------------------------------------------------- loss
def consistency_loss(z1, z2, w, binary):
    p1 = (torch.sigmoid(z1) if binary else F.softmax(z1, -1)).detach()
    if binary:
        kl = F.binary_cross_entropy_with_logits(z2.squeeze(-1), p1.squeeze(-1), reduction="none") \
             - F.binary_cross_entropy(p1.squeeze(-1).clamp(1e-6, 1 - 1e-6), p1.squeeze(-1), reduction="none")
    else:
        kl = (p1 * (torch.log(p1 + 1e-8) - F.log_softmax(z2, -1))).sum(-1)
    return (w * kl).mean()


def sup_loss(z, y, binary, class_w=None, w=None):
    """Supervised loss; optional per-example weight w (SNR reliability weight on the noisy view)."""
    if binary:
        l = F.binary_cross_entropy_with_logits(z.squeeze(-1), y.float(), reduction="none")
    else:
        l = F.cross_entropy(z, y, weight=class_w, reduction="none")
    return l.mean() if w is None else (w * l).mean()


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, loader, dev, binary):
    model.eval(); P, Y, D = [], [], []
    for x, _, y, _, d in loader:
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            z, _, _ = model(x.to(dev))
        P.append((torch.sigmoid(z.squeeze(-1)) if binary else F.softmax(z.float(), -1)).cpu().numpy()); Y.append(y.numpy()); D.append(d.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(D)


def det_metrics(p, y):
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["det", "species"], required=True)
    ap.add_argument("--mode", choices=["h0", "fixed", "snr", "snr_sup", "snr_both", "mean_sup", "shuffled_sup", "clean", "frozen"], default="snr")
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps_per_epoch", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--full_ft", action="store_true")
    ap.add_argument("--lam_sup", type=float, default=1.0)
    ap.add_argument("--lam_c", type=float, default=1.0)
    ap.add_argument("--a", type=float, default=0.4)
    ap.add_argument("--s0_start", type=float, default=10.0)
    ap.add_argument("--s0_end", type=float, default=0.0)
    ap.add_argument("--mmd", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="CPU smoke test: cap items per split")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    binary = a.task == "det"

    if binary:
        trn, val, teA, teB, bg = humbug_tables(a.root)
        evals = {"val": val, "testA": teA, "testB": teB}
    else:
        trn, val, te, _ = cdmsc_tables(a.root)
        bg = pd.read_parquet(f"{a.root}/data/esc50_bg.parquet")   # public non-mosquito backgrounds only
        evals = {"val": val, "test": te}
    if a.limit:
        trn = trn.sample(min(len(trn), a.limit), random_state=0)
        evals = {k: v.sample(min(len(v), a.limit // 2), random_state=0) for k, v in evals.items()}
    evals = {k: v for k, v in evals.items() if len(v) and v.label.nunique() > (1 if binary else 0)}
    two = a.mode not in ("clean", "frozen")
    ds = TwoViewDataset(trn, bg, two_view=two)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=a.steps_per_epoch * a.bs)
    dl = DataLoader(ds, a.bs, sampler=sampler, num_workers=a.workers, worker_init_fn=worker_init, drop_last=True)
    eval_dl = {k: DataLoader(TwoViewDataset(v, bg, two_view=False, train=False), 32, num_workers=a.workers)
               for k, v in evals.items()}

    n_out = 1 if binary else 9
    model = ASTClassifier(n_out, a.lora_r, a.full_ft, a.mode == "frozen", n_genus=0 if binary else 3).to(dev)
    genus_map = torch.tensor([0, 0, 2, 1, 1, 1, 2, 1, 1], device=dev)  # Ae aeg, Ae alb, Cx qui, An gam, An ara, An dir, Cx pip, An min, An ste
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params):,}")
    opt = torch.optim.AdamW(params, lr=a.lr if not a.full_ft else 2.5e-5, weight_decay=0.01)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=total, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    log, step = [], 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); agg = []
        for x1, x2, y, s, d in dl:
            frac = min(1.0, step / (0.5 * total))
            s0 = a.s0_start + frac * (a.s0_end - a.s0_start)
            x1, x2, y, s, d = x1.to(dev), x2.to(dev), y.to(dev), s.to(dev), d.to(dev)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                if two:
                    z, g, e = model(torch.cat([x1, x2]))
                    z1, z2 = z.float().chunk(2); e1 = e.float()[: len(x1)]
                else:
                    z1, g, e1 = model(x1); z1 = z1.float(); z2 = None
                loss = sup_loss(z1, y, binary)
                if two:
                    w = torch.sigmoid(a.a * (s.float() - s0))                       # SNR reliability weight
                    if a.mode == "shuffled_sup": w = w[torch.randperm(len(w), device=w.device)]   # control
                    if a.mode == "mean_sup": w = torch.full_like(w, float(w.mean()))             # control
                    w_sup = w if a.mode in ("snr_sup", "snr_both", "mean_sup", "shuffled_sup") else None
                    loss = loss + a.lam_sup * sup_loss(z2, y, binary, w=w_sup)
                    if a.mode in ("fixed", "snr", "snr_both"):
                        wk = torch.ones_like(s.float()) if a.mode == "fixed" else w
                        loss = loss + a.lam_c * consistency_loss(z1, z2, wk, binary)
                if g is not None:
                    gy = genus_map[y]
                    gz = g.float()
                    loss = loss + 0.5 * F.cross_entropy(gz[: len(y)], gy) + (0.5 * F.cross_entropy(gz[len(y):], gy) if two else 0)
                if a.mmd > 0 and len(torch.unique(d)) > 1:
                    dm = d == torch.mode(d).values
                    if dm.any() and (~dm).any():
                        loss = loss + a.mmd * rbf_mmd(e1[dm], e1[~dm])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            agg.append(loss.item())
        res = {"epoch": ep, "loss": float(np.mean(agg)), "sec": time.time() - t0, "s0": s0}
        for k, l in eval_dl.items():
            p, yy, dd = predict(model, l, dev, binary)
            if binary:
                res[k] = det_metrics(p, yy)
            else:
                pred = p.argmax(1); r = {"acc": float((pred == yy).mean())}
                if k == "test":
                    part = evals["test"].partition.values
                    for nm in ("seen", "unseen"):
                        m = part == nm
                        if m.any(): r[f"BA_{nm}"] = float(balanced_accuracy_score(yy[m], pred[m]))
                    if "BA_seen" in r and "BA_unseen" in r: r["DSG"] = abs(r["BA_seen"] - r["BA_unseen"])
                res[k] = r
        print(json.dumps(res), flush=True); log.append(res)
    out = a.out or f"{a.root}/results/runs/{a.task}_{a.mode}_s{a.seed}"
    os.makedirs(out, exist_ok=True)
    json.dump({"args": vars(a), "log": log}, open(f"{out}/log.json", "w"), indent=1)
    torch.save({k: v for k, v in model.state_dict().items() if "lora" in k or k.startswith("head") or k.startswith("genus")},
               f"{out}/adapter.pt")


if __name__ == "__main__":
    main()
