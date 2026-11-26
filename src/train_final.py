"""Final-stage training: LoRA-adapted AudioSet AST with SNR-aware reliability weighting.

Unified loss over a pooled batch of clean views (s = +inf, w = 1) and noisy views (SNR s):

  L = mean_i  w(s_i) * CE( f(x_i), t_i )                        reliability-weighted supervised loss
      + lam_kl  * mean_i  w_kl(s_i) * KL( stopgrad p(clean_i) || p(noisy_i) )     optional (old idea)
      + lam_con * SupCon_w                                          optional, SNR-weighted supervised contrastive
      + mmd     * MMD(domains)                                      optional (species task)

  w(s)  = sigmoid(a (s - s0(t))), s0 annealed s0_start -> s0_end over the first half of training
  t_i   = soft target: binary  y (1 - alpha + alpha w);   multiclass  (1 - eps) onehot + eps / K,  eps = alpha (1 - w)

--weight   none | snr | mean | shuffled      how noisy views are weighted (mean / shuffled = controls)
--alpha    0 = hard targets; >0 = SNR-aware soft targets (calibration variant)
--views    both (clean + noisy pooled) | noisy (noisy view only; a fraction --p_clean of noisy views are left clean)
--mix      1 = mix background into view 2; 0 = no mixing at all ("clean" baseline)
--frozen   head only on frozen AST;   --full_ft  all AST weights trained (capacity control)

Robust to Slurm preemption: checkpoints every epoch to <out>/ckpt.pt and resumes automatically.
Writes <out>/final.json (metrics) and <out>/preds_*.npz (logits, labels) for offline analysis.
"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
import audio_utils as au
from train_lora import ASTClassifier, humbug_tables, cdmsc_tables, rbf_mmd, worker_init, N

SWEEP_SNRS = [-10, -5, 0, 5, 10]


# ----------------------------------------------------------------------------- data
class Views(Dataset):
    """Returns (clean view, noisy view, label, snr, domain). snr = +inf when view 2 is left clean."""

    def __init__(self, items, bg, mix=True, p_clean=0.0, snr_range=(-10, 20), p_oob=0.5, p_col=0.5, cf=False):
        self.cf = cf
        self.items, self.bg = items.reset_index(drop=True), bg.reset_index(drop=True)
        self.mix, self.p_clean, self.snr_range, self.p_oob, self.p_col = mix, p_clean, snr_range, p_oob, p_col

    def __len__(self):
        return len(self.items)

    def _load(self, r, crop=True):
        off = r.get("offset", np.nan)
        y = au.load_bandlimited(r["path"], offset=off, duration=au.WIN_S) if not pd.isna(off) else au.load_bandlimited(r["path"])
        if crop and len(y) > N:
            s = np.random.randint(0, len(y) - N + 1); y = y[s:s + N]
        if 0 < len(y) < N // 2:   # short clips (CD-MSC ~0.8 s): tile instead of zero-padding
            y = np.tile(y, int(np.ceil(N / len(y))))[:N]
        return au.fix_length(y, N)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        x = self._load(r)
        x = np.roll(x * np.random.uniform(0.5, 1.5), np.random.randint(-800, 800)).astype(np.float32)
        x2, s = x, np.float32(np.inf); cf = np.zeros_like(x)
        if self.mix and len(self.bg) and np.random.rand() >= self.p_clean:
            s = np.float32(np.random.uniform(*self.snr_range))
            b = self._load(self.bg.iloc[np.random.randint(len(self.bg))])
            x2 = au.mix_at_inband_snr(x, b, s)
            if self.cf:      # counterfactual twin: exactly the same scaled noise, without the mosquito
                ex, _, _ = au.band_energy(x, au.SR_MODEL, au.BAND); eb, _, _ = au.band_energy(b, au.SR_MODEL, au.BAND)
                g = np.sqrt(ex / (eb * 10 ** (s / 10.0))); raw = x + g * b; pk = np.abs(raw).max()
                cf = (g * b) * (0.9 / pk if pk > 1 else 1.0)
            if np.random.rand() < self.p_oob:
                o = self._load(self.bg.iloc[np.random.randint(len(self.bg))])
                x2 = au.out_of_band_replace(x2, o)
                if self.cf: cf = au.out_of_band_replace(cf, o)
            if np.random.rand() < self.p_col:
                st = np.random.get_state(); x2 = au.channel_colour(x2)
                if self.cf: np.random.set_state(st); cf = au.channel_colour(cf)
        if self.cf:
            return x, x2.astype(np.float32), int(r["label"]), s, int(r.get("domain", 0)), cf.astype(np.float32)
        return x, x2.astype(np.float32), int(r["label"]), s, int(r.get("domain", 0))


class EvalSet(Dataset):
    """Deterministic evaluation windows; optionally re-mixed with held-out background at a fixed SNR."""

    def __init__(self, items, bg=None, snr=None, seed=0):
        self.items, self.bg, self.snr = items.reset_index(drop=True), (None if bg is None else bg.reset_index(drop=True)), snr
        self.bgi = np.random.RandomState(seed).randint(0, 1 << 30, len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        off = r.get("offset", np.nan)
        x = au.load_bandlimited(r["path"], offset=off, duration=au.WIN_S) if not pd.isna(off) else au.load_bandlimited(r["path"])
        x = au.fix_length(x, N)
        if self.snr is not None:
            b = self.bg.iloc[self.bgi[i] % len(self.bg)]
            bo = b.get("offset", np.nan)
            bx = au.load_bandlimited(b["path"], offset=bo, duration=au.WIN_S) if not pd.isna(bo) else au.load_bandlimited(b["path"])
            x = au.mix_at_inband_snr(x, au.fix_length(bx, N), self.snr)
        return x.astype(np.float32), int(r["label"]), int(r.get("domain", 0))


# ----------------------------------------------------------------------------- losses
def weighted_ce(z, y, w, alpha, binary, n_cls, wt=None):
    """w = per-example loss weight; wt = reliability used for the soft target (defaults to w).
    Soft targets always use the raw SNR reliability, so --alpha works with any --weight setting."""
    wt = w if wt is None else wt
    if binary:
        t = y.float() * (1 - alpha + alpha * wt)
        l = F.binary_cross_entropy_with_logits(z.squeeze(-1), t, reduction="none")
    else:
        eps = (alpha * (1 - wt)).unsqueeze(1)
        t = (1 - eps) * F.one_hot(y, n_cls).float() + eps / n_cls
        l = -(t * F.log_softmax(z, -1)).sum(-1)
    return (w * l).sum() / w.numel()


def kl_consistency(z1, z2, binary):
    """KL(stopgrad p(clean) || p(noisy)), computed in fp32 with log-sigmoids (autocast-safe)."""
    with torch.autocast(device_type=z1.device.type, enabled=False):
        z1, z2 = z1.float(), z2.float()
        if binary:
            z1, z2 = z1.squeeze(-1), z2.squeeze(-1)
            p1 = torch.sigmoid(z1).detach()
            lp1, lq1 = F.logsigmoid(z1).detach(), F.logsigmoid(z2)
            lp0, lq0 = F.logsigmoid(-z1).detach(), F.logsigmoid(-z2)
            return p1 * (lp1 - lq1) + (1 - p1) * (lp0 - lq0)
        lp1 = F.log_softmax(z1, -1).detach()
        return (lp1.exp() * (lp1 - F.log_softmax(z2, -1))).sum(-1)


def supcon_w(feat, y, w, tau=0.1):
    """Supervised contrastive loss (Khosla et al. 2020) where each anchor and each positive pair
    is weighted by the reliability of the views involved (w_i * w_j)."""
    with torch.autocast(device_type=feat.device.type, enabled=False):   # fp16 would overflow the -1e9 mask
        return _supcon_w(feat.float(), y, w.float(), tau)


def _supcon_w(feat, y, w, tau):
    f = F.normalize(feat, dim=1); n = len(f)
    sim = f @ f.T / tau
    eye = torch.eye(n, dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    pw = pos.float() * w[None, :]
    per_anchor = -(pw * logp).sum(1) / pw.sum(1).clamp_min(1e-6)
    has = pos.any(1)
    return (w[has] * per_anchor[has]).sum() / w[has].sum().clamp_min(1e-6)


def freq_mixstyle(f, p=0.5, alpha=0.4, eps=1e-6):
    """Freq-MixStyle: per-frequency mean/std over time are mixed between examples, simulating unseen
    recording devices (frequency responses). f: (B, T, F) log-mel features."""
    if torch.rand(1).item() > p or f.shape[0] < 2:
        return f
    mu = f.mean(1, keepdim=True); sd = (f.var(1, keepdim=True) + eps).sqrt()
    fn = (f - mu) / sd
    lam = torch.distributions.Beta(alpha, alpha).sample((f.shape[0], 1, 1)).to(f.device)
    perm = torch.randperm(f.shape[0], device=f.device)
    return fn * (lam * sd + (1 - lam) * sd[perm]) + (lam * mu + (1 - lam) * mu[perm])


def device_eq(f, amp=0.15, p=0.8, half=True):
    """Random microphone/channel colouration (cf. device impulse-response augmentation in DCASE ASC):
    a smooth random EQ curve (low-order cosine series, about +-6 dB) plus, half the time, a random
    high-frequency roll-off (phone-like band-limiting). Added in the log-mel domain, i.e. a filter.
    Applied only to the noisy view (second half of the batch) so KL consistency also asks for
    channel invariance."""
    B, T, Fq = f.shape; i0 = B // 2 if half else 0
    g = f[i0:]; n = g.shape[0]; dev = f.device
    x = torch.linspace(0, 1, Fq, device=dev); k = torch.arange(1, 6, device=dev).float()
    a = (torch.rand(n, 5, device=dev) * 2 - 1) * amp / k
    curve = (a[:, :, None] * torch.cos(math.pi * k[None, :, None] * x[None, None, :])).sum(1)
    cut = 0.3 + 0.5 * torch.rand(n, 1, device=dev)
    roll = -4 * amp * torch.clamp(x[None, :] - cut, min=0) / 0.5
    curve = curve + roll * (torch.rand(n, 1, device=dev) < 0.5).float()
    m = (torch.rand(n, 1, device=dev) < p).float()
    return torch.cat([f[:i0], g + (m * curve)[:, None, :].to(g.dtype)])


def js_consistency(z1, z2, binary):
    """Symmetric Jensen-Shannon consistency, gradients through both views (GJS-style, Englesson & Azizpour 2021)."""
    with torch.autocast(device_type=z1.device.type, enabled=False):
        z1, z2 = z1.float(), z2.float()
        if binary:
            p1 = torch.sigmoid(z1.squeeze(-1)); p2 = torch.sigmoid(z2.squeeze(-1))
            P1 = torch.stack([p1, 1 - p1], -1).clamp_min(1e-6); P2 = torch.stack([p2, 1 - p2], -1).clamp_min(1e-6)
        else:
            P1 = F.softmax(z1, -1).clamp_min(1e-6); P2 = F.softmax(z2, -1).clamp_min(1e-6)
        M = 0.5 * (P1 + P2)
        return 0.5 * (P1 * (P1.log() - M.log())).sum(-1) + 0.5 * (P2 * (P2.log() - M.log())).sum(-1)


# ----------------------------------------------------------------------------- metrics
def ece_binary(p, y, nb=15):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0.0
    for k in range(nb):
        m = b == k
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def ece_top(P, y, nb=15):
    c = P.max(1); ok = (P.argmax(1) == y).astype(float)
    b = np.minimum((c * nb).astype(int), nb - 1); e = 0.0
    for k in range(nb):
        m = b == k
        if m.any(): e += m.mean() * abs(c[m].mean() - ok[m].mean())
    return float(e)


def fit_temperature(z, y, binary):
    z, y = torch.tensor(z, dtype=torch.float64), torch.tensor(y)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad()
        zz = z / logT.exp()
        l = F.binary_cross_entropy_with_logits(zz, y.double()) if binary else F.cross_entropy(zz, y.long())
        l.backward(); return l
    opt.step(closure)
    return float(np.clip(logT.detach().exp().item(), 0.05, 20.0))


def det_report(z, y, T=1.0):
    p = 1 / (1 + np.exp(-z / T)); pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "ece": ece_binary(p, y), "brier": float(np.mean((p - y) ** 2)),
            "nll": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))), "mean_conf_pos": float(p[y == 1].mean())}


def sp_report(z, y, part=None, T=1.0):
    P = np.exp(z / T - (z / T).max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    pred = P.argmax(1)
    r = {"acc": float((pred == y).mean()), "ece": ece_top(P, y), "nll": float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-9)))}
    if part is not None:
        for nm in ("seen", "unseen"):
            m = part == nm
            if m.any(): r[f"BA_{nm}"] = float(balanced_accuracy_score(y[m], pred[m])); r[f"ece_{nm}"] = ece_top(P[m], y[m])
        if "BA_seen" in r and "BA_unseen" in r: r["DSG"] = abs(r["BA_seen"] - r["BA_unseen"])
    return r


@torch.no_grad()
def logits(model, ds, dev, workers, bs=64):
    model.eval(); Z, Y = [], []
    for x, y, _ in DataLoader(ds, bs, num_workers=workers):
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            z, _, _ = model(x.to(dev))
        Z.append(z.float().cpu().numpy()); Y.append(y.numpy())
    Z = np.concatenate(Z); return (Z[:, 0] if Z.shape[1] == 1 else Z), np.concatenate(Y)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["det", "species"], required=True)
    ap.add_argument("--weight", choices=["none", "snr", "mean", "shuffled", "inv"], default="snr")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--fms", type=float, default=0.0, help="Freq-MixStyle probability per batch (device-style mixing of per-frequency statistics; Schmid et al. 2022)")
    ap.add_argument("--pos_only", type=int, default=0, help="1 = SNR weight applies only to mosquito (positive) noisy views; background+background mixtures keep weight 1")
    ap.add_argument("--eq", type=float, default=0.0, help="device EQ augmentation amplitude on the noisy view (normalised log-mel units; 0.15 ~ 6 dB)")
    ap.add_argument("--snr_aux", type=float, default=0.0, help="weight of auxiliary regression of the (known) mixture SNR from the noisy-view embedding, positives only")
    ap.add_argument("--kl_sym", type=int, default=0, help="1 = symmetric JS consistency with gradients through both views instead of KL(stopgrad clean || noisy)")
    ap.add_argument("--swa_start", type=int, default=-1, help=">=0: average trainable weights every 50 steps from this epoch on (SWA/SWAD, domain generalisation) and evaluate the average")
    ap.add_argument("--cf", type=float, default=0.0, help="counterfactual-twin weight: the exact noise used in a positive mixture, without the mosquito, is trained as a negative plus a ranking margin z(mix) > z(noise)")
    ap.add_argument("--inv_beta", type=float, default=0.0, help="with --weight inv: positives' noisy views get weight 1 + beta*sigmoid(-a*s) (emphasise faint mosquitoes)")
    ap.add_argument("--train_val", type=int, default=0, help="1 = add the validation windows to training")
    ap.add_argument("--extra_pos", type=int, default=0, help="1 = add CD-MSC clips from domains 2-5 as extra mosquito positives")
    ap.add_argument("--pool", choices=["mean", "attn"], default="mean")
    ap.add_argument("--harm", type=int, default=0); ap.add_argument("--bandgate", type=int, default=0)
    ap.add_argument("--views", choices=["both", "noisy"], default="both")
    ap.add_argument("--p_clean", type=float, default=0.0)
    ap.add_argument("--mix", type=int, default=1)
    ap.add_argument("--lam_kl", type=float, default=0.0)
    ap.add_argument("--kl_weight", choices=["none", "snr"], default="snr")
    ap.add_argument("--lam_con", type=float, default=0.0)
    ap.add_argument("--con_weight", choices=["none", "snr"], default="snr")
    ap.add_argument("--mmd", type=float, default=0.0)
    ap.add_argument("--frozen", action="store_true"); ap.add_argument("--full_ft", action="store_true")
    ap.add_argument("--a", type=float, default=0.4); ap.add_argument("--s0_start", type=float, default=10.0)
    ap.add_argument("--s0_end", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--steps_per_epoch", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora_r", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap items per split")
    ap.add_argument("--sweep_n", type=int, default=200, help="Test A windows per label for the SNR sweep")
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/final.json"):
        print("already finished:", a.out); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    binary = a.task == "det"; n_cls = 1 if binary else 9

    if binary:
        trn, val, teA, teB, bg = humbug_tables(a.root)
        win = pd.read_parquet(f"{a.root}/data/humbug_windows.parquet"); win = win[win.exists]
        bg_eval = win[win.bg_pool == "pool_eval"]
        tests = {"val": val, "testA": teA, "testB": teB}
        if a.train_val:      # fold the (saturated, unused-for-selection) Thailand validation windows into training
            trn = pd.concat([trn, val], ignore_index=True)
        if a.extra_pos:      # extra mosquito positives from other labs/devices: CD-MSC training clips, domains 2-5 (D1 = HumBug, excluded)
            cd = cdmsc_tables(a.root)[0]; cd = cd[cd.domain != 1].copy()
            cd["label"] = 1; cd["offset"] = np.nan
            trn = pd.concat([trn, cd[["path", "offset", "label", "domain"]]], ignore_index=True)
        print(f"training windows: {len(trn)} (positives {int((trn.label == 1).sum())})", flush=True)
    else:
        trn, val, te, _ = cdmsc_tables(a.root)
        bg = pd.read_parquet(f"{a.root}/data/esc50_bg.parquet"); bg_eval = None
        tests = {"val": val, "test": te}
    if a.limit:
        trn = trn.sample(min(len(trn), a.limit), random_state=0)
        tests = {k: v.groupby("label").head(max(2, a.limit // 8)) for k, v in tests.items()}
        a.sweep_n = min(a.sweep_n, max(2, a.limit // 8))

    ds = Views(trn, bg, mix=bool(a.mix), p_clean=a.p_clean, cf=a.cf > 0)
    dl = DataLoader(ds, a.bs, sampler=torch.utils.data.RandomSampler(ds, replacement=True, num_samples=a.steps_per_epoch * a.bs),
                    num_workers=a.workers, worker_init_fn=worker_init, drop_last=True, persistent_workers=a.workers > 0)
    model = ASTClassifier(n_cls, a.lora_r, a.full_ft, a.frozen, n_genus=0 if binary else 3).to(dev)
    if a.pool != "mean" or a.harm or a.bandgate:
        model.add_arch(a.pool, bool(a.harm), bool(a.bandgate)); model.to(dev)
    augs = []
    if a.fms > 0: augs.append(lambda f: freq_mixstyle(f, a.fms))
    if a.eq > 0: augs.append(lambda f: device_eq(f, a.eq, 0.8, half=(a.views == "both")))
    if augs:
        def _aug(f):
            for fn in augs: f = fn(f)
            return f
        model.feat_aug = _aug
    snr_head = nn.Linear(768, 1).to(dev) if a.snr_aux > 0 else None
    proj = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128)).to(dev) if a.lam_con > 0 else None
    genus_map = torch.tensor([0, 0, 2, 1, 1, 1, 2, 1, 1], device=dev)
    params = [p for p in model.parameters() if p.requires_grad] + (list(proj.parameters()) if proj else []) + (list(snr_head.parameters()) if snr_head else [])
    print(f"trainable params: {sum(p.numel() for p in params):,}  device={dev}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr if not a.full_ft else 2.5e-5, weight_decay=0.01)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=total, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    trainable = lambda: {k: v for k, v in model.state_dict().items() if "lora" in k or k.startswith(("head", "genus")) or a.full_ft}
    ep0, step, log = 0, 0, []
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):                                     # resume after preemption / requeue
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"]); ep0, step, log = c["epoch"] + 1, c["step"], c["log"]
        if proj and c.get("proj"): proj.load_state_dict(c["proj"])
        torch.set_rng_state(c["rng"].cpu()); np.random.set_state(c["np_rng"])
        print(f"resumed from epoch {ep0}", flush=True)

    noisy_used = bool(a.mix)
    swa = {"n": 0, "p": None}
    def swa_update():
        ps = [p.detach().float() for p in params]
        if swa["p"] is None: swa["p"] = [p.clone() for p in ps]
        else:
            for q, p in zip(swa["p"], ps): q.mul_(swa["n"] / (swa["n"] + 1)).add_(p / (swa["n"] + 1))
        swa["n"] += 1
    amp_dtype = torch.bfloat16 if a.full_ft else torch.float16
    for ep in range(ep0, a.epochs):
        model.train(); t0 = time.time(); agg = []
        for batch in dl:
            x1, x2, y, s, d = batch[:5]; xcf = batch[5].to(dev) if len(batch) > 5 else None
            frac = min(1.0, step / (0.5 * total)); s0 = a.s0_start + frac * (a.s0_end - a.s0_start)
            x1, x2, y, s, d = x1.to(dev), x2.to(dev), y.to(dev), s.to(dev).float(), d.to(dev)
            w2 = torch.sigmoid(a.a * (s - s0)); w2 = torch.where(torch.isinf(s), torch.ones_like(w2), w2)
            w_raw = w2
            if a.weight == "none": w2 = torch.ones_like(w2)
            elif a.weight == "shuffled": w2 = w2[torch.randperm(len(w2), device=dev)]
            elif a.weight == "mean": w2 = torch.full_like(w2, float(w2.mean()))
            elif a.weight == "inv":
                w2 = torch.where((y == 1) & torch.isfinite(s), 1 + a.inv_beta * torch.sigmoid(-a.a * s.clamp(-30, 30)), torch.ones_like(w2))
            if a.pos_only: w2 = torch.where(y.to(dev) == 1, w2, torch.ones_like(w2))
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=amp_dtype):
                if a.views == "both" and noisy_used:
                    z, g, e = model(torch.cat([x1, x2])); z, e = z.float(), e.float()
                    yy, ww = torch.cat([y, y]), torch.cat([torch.ones_like(w2), w2]); wt = torch.cat([torch.ones_like(w_raw), w_raw])
                    z1, z2 = z.chunk(2)
                elif a.views == "noisy" and noisy_used:
                    z, g, e = model(x2); z, e = z.float(), e.float(); yy, ww, z1, z2 = y, w2, None, z; wt = w_raw
                else:
                    z, g, e = model(x1); z, e = z.float(), e.float(); yy, ww, z1, z2 = y, torch.ones_like(w2), z, None; wt = torch.ones_like(w2)
                loss = weighted_ce(z, yy, ww, a.alpha, binary, 9, wt)
                if xcf is not None and z2 is not None:
                    mp = (y == 1) & torch.isfinite(s)
                    if mp.any():
                        zc = model(xcf[mp])[0].float().squeeze(-1)
                        lcf = F.binary_cross_entropy_with_logits(zc, torch.zeros_like(zc)) + F.relu(1.0 - (z2.squeeze(-1)[mp] - zc)).mean()
                        loss = loss + a.cf * lcf
                if a.lam_kl > 0 and z1 is not None and z2 is not None:
                    wk = w_raw if a.kl_weight == "snr" else torch.ones_like(w2)
                    cons = js_consistency(z1, z2, binary) if a.kl_sym else kl_consistency(z1, z2, binary)
                    loss = loss + a.lam_kl * (wk * cons).mean()
                if snr_head is not None and z2 is not None:
                    e2 = e[len(y):] if z1 is not None else e
                    mpos = (y == 1) & torch.isfinite(s)
                    if mpos.any():
                        tgt = (s[mpos].clamp(-15, 25) / 10.0)
                        loss = loss + a.snr_aux * F.mse_loss(snr_head(e2[mpos]).squeeze(-1).float(), tgt)
                if proj is not None:
                    loss = loss + a.lam_con * supcon_w(proj(e), yy, ww if a.con_weight == "snr" else torch.ones_like(ww))
                if g is not None:
                    loss = loss + 0.5 * F.cross_entropy(g.float(), genus_map[yy])
                if a.mmd > 0 and len(torch.unique(d)) > 1:
                    e1 = e[: len(y)]; dm = d == torch.mode(d).values
                    if dm.any() and (~dm).any(): loss = loss + a.mmd * rbf_mmd(e1[dm], e1[~dm])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1; agg.append(loss.item())
            if a.swa_start >= 0 and ep >= a.swa_start and step % 50 == 0: swa_update()
        res = {"epoch": ep, "loss": float(np.nanmean(agg)), "nan_steps": int(np.isnan(agg).sum()), "sec": time.time() - t0, "s0": s0}
        if ep == a.epochs - 1 or ep % 3 == 2:               # cheap progress check on validation
            zv, yv = logits(model, EvalSet(tests["val"]), dev, a.workers)
            res["val"] = det_report(zv, yv) if binary else sp_report(zv, yv)
        print(json.dumps(res), flush=True); log.append(res)
        if not a.full_ft:   # full fine-tuning checkpoints (~1 GB) hit write errors on scratch; those runs are short and not preempted
          torch.save({"model": trainable(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": ep, "step": step, "log": log, "proj": proj.state_dict() if proj else None,
                    "rng": torch.get_rng_state(), "np_rng": np.random.get_state()}, ck + ".tmp")
          os.replace(ck + ".tmp", ck)

    # ---------------- final evaluation: raw and temperature-scaled (T fitted on validation only)
    if swa["p"] is not None:
        with torch.no_grad():
            for p, q in zip(params, swa["p"]): p.copy_(q.to(p.dtype))
        print(f"SWA: evaluating average of {swa['n']} snapshots", flush=True)
    out = {"args": vars(a), "log": log, "swa_n": swa["n"]}
    Z = {k: logits(model, EvalSet(v), dev, a.workers) for k, v in tests.items()}
    T = fit_temperature(*Z["val"], binary); out["temperature"] = T
    for k, (z, y) in Z.items():
        np.savez_compressed(f"{a.out}/preds_{k}.npz", z=z, y=y)
        if binary:
            out[k] = det_report(z, y); out[k + "_ts"] = det_report(z, y, T)
        else:
            part = tests[k].partition.values if "partition" in tests[k] else None
            out[k] = sp_report(z, y, part); out[k + "_ts"] = sp_report(z, y, part, T)
    if binary:                                                 # controlled SNR sweep on Test A (held-out background)
        sw = teA.sample(frac=1, random_state=0).groupby("label").head(a.sweep_n)
        out["sweep"] = {}
        for snr in SWEEP_SNRS + [None]:
            z, y = logits(model, EvalSet(sw, bg_eval, snr, seed=1), dev, a.workers)
            key = "clean" if snr is None else str(snr)
            out["sweep"][key] = det_report(z, y); np.savez_compressed(f"{a.out}/preds_sweep_{key}.npz", z=z, y=y)
    if not a.full_ft: torch.save(trainable(), f"{a.out}/adapter.pt")
    json.dump(out, open(f"{a.out}/final.json", "w"), indent=1)
    if os.path.exists(ck): os.remove(ck)
    print("FINAL", json.dumps({k: v for k, v in out.items() if k not in ("args", "log")}), flush=True)


if __name__ == "__main__":
    main()
