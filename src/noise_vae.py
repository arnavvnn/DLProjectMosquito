"""Track 2a: convolutional VAE trained on background-only noise (no mosquitoes).

Data: HumBugDB windows with bg_pool == "pool_train" plus ESC-50 (insects class already excluded).
pool_eval (the held-out noise of the SNR sweep) is NEVER used. 10% is held out for a validation curve.

Input = exactly the AST input features (kaldi fbank, 128 mel bins x 192 frames, AST normalisation).
Encoder: 4 stride-2 convs (32, 64, 128, 256) -> 256 x 12 x 8 -> mu, log var (d_z = 64); decoder mirrors it.
Loss: summed MSE + beta * KL, beta = 1 with linear warm-up over the first 5 epochs.

Writes to --out: vae.pt, final.json (curves, mean-spectrogram MSE floor, active units, shortcut probe),
latents_val.npz (mu + source of held-out noise), latents_testB.npz (mu + label/id of Test B windows),
recon_examples.npz. Extra CLI flags (e.g. --epochs from the queue runner) are ignored.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_utils as au

N = int(au.WIN_S * au.SR_MODEL)
AST_MEAN, AST_STD = -4.2677393, 4.5689974


def fbank(w):
    """(N,) waveform tensor -> (192, 128) normalised AST features (as ASTClassifier.fbank)."""
    import torchaudio
    f = torchaudio.compliance.kaldi.fbank(w.unsqueeze(0) - w.mean(), htk_compat=True, sample_frequency=16000, use_energy=False,
                                          window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)[:192]
    if f.shape[0] < 192: f = F.pad(f, (0, 0, 0, 192 - f.shape[0]))
    return (f - AST_MEAN) / (2 * AST_STD)


class FeatSet(Dataset):
    def __init__(self, items, seed=0):
        self.items = items.reset_index(drop=True); self.rs = np.random.RandomState(seed).randint(0, 1 << 30, len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items.iloc[i]; off = r.get("offset", np.nan)
        y = au.load_bandlimited(r["path"], offset=off, duration=au.WIN_S) if not pd.isna(off) else au.load_bandlimited(r["path"])
        if len(y) > N:                                    # long clips (ESC-50, 5 s): deterministic random crop
            s = self.rs[i] % (len(y) - N + 1); y = y[s:s + N]
        return fbank(torch.from_numpy(au.fix_length(y, N).astype(np.float32)))


def featurise(items, workers, seed=0):
    out = []
    for x in DataLoader(FeatSet(items, seed), 64, num_workers=workers):
        out.append(x.half().numpy())
    return np.concatenate(out) if out else np.zeros((0, 192, 128), np.float16)


class Encoder(nn.Module):
    def __init__(self, dz=64):
        super().__init__()
        ch = [1, 32, 64, 128, 256]; L = []
        for i in range(4):
            L += [nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1), nn.GroupNorm(8 if ch[i + 1] >= 8 else 1, ch[i + 1]), nn.SiLU()]
        self.conv = nn.Sequential(*L); self.mu = nn.Linear(256 * 12 * 8, dz); self.lv = nn.Linear(256 * 12 * 8, dz); self.dz = dz

    def forward(self, x):                                 # x: (B, 1, 192, 128)
        h = self.conv(x).flatten(1); return self.mu(h), self.lv(h).clamp(-12, 8)


class Decoder(nn.Module):
    def __init__(self, dz=64):
        super().__init__()
        self.fc = nn.Linear(dz, 256 * 12 * 8); ch = [256, 128, 64, 32]; L = []
        for i in range(3):
            L += [nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.GroupNorm(8, ch[i + 1]), nn.SiLU()]
        L += [nn.ConvTranspose2d(32, 1, 4, 2, 1)]
        self.deconv = nn.Sequential(*L)

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, 256, 12, 8))


class VAE(nn.Module):
    def __init__(self, dz=64):
        super().__init__(); self.enc, self.dec = Encoder(dz), Decoder(dz)

    def forward(self, x):
        mu, lv = self.enc(x); z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.dec(z), mu, lv


def vae_losses(x, xh, mu, lv):
    rec = ((xh - x) ** 2).flatten(1).sum(1).mean()
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
    return rec, kl


def load_encoder(path, map_location="cpu"):
    c = torch.load(path, map_location=map_location, weights_only=False)
    enc = Encoder(c["dz"]); enc.load_state_dict(c["enc"]); enc.eval()
    for p in enc.parameters(): p.requires_grad = False
    return enc, c["dz"]


@torch.no_grad()
def encode(enc, X, dev, bs=256):
    M = []
    for i in range(0, len(X), bs):
        M.append(enc(torch.from_numpy(X[i:i + bs]).float().unsqueeze(1).to(dev))[0].cpu().numpy())
    return np.concatenate(M) if M else np.zeros((0, enc.dz))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dz", type=int, default=64); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--warmup", type=float, default=5.0, help="KL warm-up epochs")
    ap.add_argument("--vae_epochs", type=int, default=40); ap.add_argument("--vae_bs", type=int, default=128)
    ap.add_argument("--vae_lr", type=float, default=3e-4); ap.add_argument("--n_max", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", ".")); ap.add_argument("--out", required=True)
    a, unknown = ap.parse_known_args()
    if unknown: print("ignoring flags:", unknown)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/final.json"):
        print("already finished:", a.out); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    win = pd.read_parquet(f"{a.root}/data/humbug_windows.parquet"); win = win[win.exists]
    hb = win[win.bg_pool == "pool_train"].assign(source="HumBugDB: " + win.experiment)
    assert not (hb.bg_pool == "pool_eval").any()
    esc = pd.read_parquet(f"{a.root}/data/esc50_bg.parquet") if os.path.exists(f"{a.root}/data/esc50_bg.parquet") else pd.DataFrame(columns=["path", "category"])
    esc = esc.assign(offset=np.nan, source="ESC-50: " + esc.category.astype(str))
    n_max = a.limit or a.n_max
    esc = esc.sample(min(len(esc), n_max // 4), random_state=a.seed)
    hb = hb.sample(min(len(hb), n_max - len(esc)), random_state=a.seed)
    pool = pd.concat([hb[["path", "offset", "source"]], esc[["path", "offset", "source"]]], ignore_index=True)
    teB = win[win.split == "testB"]
    if a.limit: teB = teB.groupby("label").head(max(2, a.limit // 8))

    cache = f"{a.root}/data/cache/noise_vae_feats_{len(pool)}_{a.seed}{'_lim' if a.limit else ''}.npz"
    if os.path.exists(cache):
        X = np.load(cache)["X"]
    else:
        t0 = time.time(); X = featurise(pool, a.workers, a.seed)
        os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache, X=X); print(f"featurised {len(X)} noise windows in {time.time()-t0:.0f}s", flush=True)
    XB = featurise(teB, a.workers, a.seed)
    rng = np.random.RandomState(a.seed); perm = rng.permutation(len(X)); nv = max(1, len(X) // 10)
    iv, it = perm[:nv], perm[nv:]
    Xtr, Xva = torch.from_numpy(X[it]), torch.from_numpy(X[iv])
    mean_spec = Xtr.float().mean(0, keepdim=True)
    floor = float(((Xva.float() - mean_spec) ** 2).flatten(1).sum(1).mean())
    print(f"noise pool: {len(X)} windows ({len(it)} train / {nv} val); mean-spectrogram MSE floor {floor:.1f}", flush=True)

    vae = VAE(a.dz).to(dev); opt = torch.optim.Adam(vae.parameters(), lr=a.vae_lr)
    log = []; nb = max(1, len(Xtr) // a.vae_bs)
    for ep in range(a.vae_epochs):
        vae.train(); t0 = time.time(); p = torch.randperm(len(Xtr)); R, K = [], []
        for b in range(nb):
            beta = a.beta * min(1.0, (ep + b / nb) / max(a.warmup, 1e-9))
            x = Xtr[p[b * a.vae_bs:(b + 1) * a.vae_bs]].float().unsqueeze(1).to(dev)
            xh, mu, lv = vae(x); rec, kl = vae_losses(x, xh, mu, lv); loss = rec + beta * kl
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0); opt.step()
            R.append(rec.item()); K.append(kl.item())
        vae.eval(); VR, VK = [], []
        with torch.no_grad():
            for i in range(0, len(Xva), 256):
                x = Xva[i:i + 256].float().unsqueeze(1).to(dev); mu, lv = vae.enc(x)
                rec, kl = vae_losses(x, vae.dec(mu), mu, lv); VR.append(rec.item() * len(x)); VK.append(kl.item() * len(x))
        r = {"epoch": ep, "beta": beta, "train_rec": float(np.mean(R)), "train_kl": float(np.mean(K)),
             "val_rec": sum(VR) / len(Xva), "val_kl": sum(VK) / len(Xva), "sec": time.time() - t0}
        print(json.dumps(r), flush=True); log.append(r)

    vae.eval(); torch.save({"enc": vae.enc.state_dict(), "dec": vae.dec.state_dict(), "dz": a.dz}, f"{a.out}/vae.pt")
    Mv = encode(vae.enc, X[iv], dev); MB = encode(vae.enc, XB, dev)
    active = int((Mv.var(0) > 0.01).sum())
    np.savez_compressed(f"{a.out}/latents_val.npz", mu=Mv, source=pool.source.values[iv].astype("U"))
    np.savez_compressed(f"{a.out}/latents_testB.npz", mu=MB, y=teB.label.values, id=teB.id.astype(str).values.astype("U"),
                        experiment=teB.experiment.astype(str).values.astype("U"))
    with torch.no_grad():
        ex = Xva[:4].float().unsqueeze(1).to(dev); exh = vae.dec(vae.enc(ex)[0])
    np.savez_compressed(f"{a.out}/recon_examples.npz", x=ex.squeeze(1).cpu().numpy(), xh=exh.squeeze(1).cpu().numpy())

    # shortcut probe: can a linear model read mosquito presence off the NOISE latent of Test B windows?
    probe = None
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold, cross_val_predict
        from sklearn.metrics import roc_auc_score, average_precision_score
        yB, gB = teB.label.values, teB.id.astype(str).values.astype("U")
        k = min(5, len(np.unique(gB)))
        if k >= 2 and len(np.unique(yB)) == 2:
            pp = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), MB, yB, groups=gB, cv=GroupKFold(k), method="predict_proba")[:, 1]
            probe = {"roc_auc": float(roc_auc_score(yB, pp)), "pr_auc": float(average_precision_score(yB, pp)), "pos_rate": float(yB.mean()),
                     "folds": k, "note": "recording-grouped CV, logistic regression on VAE mu of Test B windows"}
    except Exception as e:
        probe = {"error": repr(e)}
    final = {"args": vars(a), "log": log, "n_pool": len(X), "n_train": len(it), "n_val": int(nv),
             "sources": pool.source.str.split(":").str[0].value_counts().to_dict(),
             "mean_spec_mse_floor": floor, "final_val_rec": log[-1]["val_rec"] if log else None,
             "final_val_kl": log[-1]["val_kl"] if log else None, "active_units": active, "dz": a.dz, "testB_noise_latent_probe": probe}
    json.dump(final, open(f"{a.out}/final.json", "w"), indent=1)
    print("FINAL", json.dumps({k: v for k, v in final.items() if k not in ("args", "log")}), flush=True)


if __name__ == "__main__":
    main()
