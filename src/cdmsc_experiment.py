"""CD-MSC pilot on frozen AST embeddings (CPU-feasible).

Embeds a balanced subset: training cap 150 clips per (species, domain) cell from the
official Training split; test cap 300 per species for unseen-domain clips and 100 per
(species, domain) cell for seen-domain clips. Balanced accuracy is computed per species,
so capping per class does not bias its expectation. A noisy view per training clip
(ESC-50 background at random in-band SNR + out-of-band replacement + channel colour) is
also embedded for the consistency pilot.

Probes (5 seeds each): linear CE; MLP CE; MLP CE + RBF-MMD between domains (frozen-
embedding recipe of Gong et al. 2026); MLP H0 (noisy view, hard labels); MLP SNR-weighted
consistency.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, os.path.dirname(__file__))
import audio_utils as au
from ast_short import load_ast_short

ROOT = os.environ.get("MOSQ_ROOT", "."); D = f"{ROOT}/data/cdmsc/Development_data"; E = f"{ROOT}/data/emb"
N = int(au.WIN_S * au.SR_MODEL)
torch.set_num_threads(2)


def subsets():
    info = pd.read_parquet(f"{ROOT}/data/cdmsc_info.parquet")
    tr = info[info.split == "Training"].sample(frac=1, random_state=0).groupby(["sp", "dom"]).head(150)
    te = info[info.split == "Test"].sample(frac=1, random_state=0)
    un = te[te.partition == "unseen"].groupby("sp").head(300)
    se = te[te.partition == "seen"].groupby(["sp", "dom"]).head(100)
    return tr.reset_index(drop=True), pd.concat([un, se]).reset_index(drop=True)


def embed_set(rows, out, noisy=False, seed=0, bs=16):
    if os.path.exists(out): return
    fe, m = load_ast_short(192); rng = np.random.RandomState(seed)
    bg = pd.read_parquet(f"{ROOT}/data/esc50_bg.parquet")
    def bgclip():
        y = au.load_bandlimited(bg.path.iloc[rng.randint(len(bg))])
        s = rng.randint(0, max(1, len(y) - N)); return au.fix_length(y[s:s + N], N)
    M, S, batch = [], [], []; t0 = time.time()
    for i, p in enumerate(rows.path):
        x = au.fix_length(au.load_bandlimited(p), N); s = np.nan
        if noisy:
            s = rng.uniform(-10, 20); x = au.mix_at_inband_snr(x, bgclip(), s)
            if rng.rand() < 0.5: x = au.out_of_band_replace(x, bgclip(), rng=rng)
            if rng.rand() < 0.5: x = au.channel_colour(x, rng=rng)
        batch.append(x); S.append(s)
        if len(batch) == bs or i == len(rows) - 1:
            inp = fe(batch, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode(): M.append(m(**inp).last_hidden_state[:, 2:].mean(1).numpy())
            batch = []
    np.savez_compressed(out, mean=np.concatenate(M), snr=np.array(S), sp=rows.sp.values, dom=rows.dom.values,
                        part=rows.get("partition", pd.Series([""] * len(rows))).values)
    print("saved", out, len(rows), f"{(time.time() - t0) / len(rows):.3f}s/clip", flush=True)


def rbf_mmd(x, y):
    xy = torch.cat([x, y]); d = torch.cdist(xy, xy) ** 2; bw = d.detach().median() + 1e-6
    k = sum(torch.exp(-d / (bw * s)) for s in (0.5, 1, 2)); n = len(x)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def train(arm, X, y, dom, Xn, s, seed, epochs=60):
    torch.manual_seed(seed); np.random.seed(seed)
    lin = arm == "linear"
    h = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 9)) if lin else \
        nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 9))
    opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=1e-3)
    X, Xn, s = (torch.tensor(t, dtype=torch.float32) for t in (X, Xn, s))
    y, dom = torch.tensor(y), torch.tensor(dom)
    cw = torch.tensor(len(y) / (9 * np.bincount(y.numpy(), minlength=9).clip(1)), dtype=torch.float32)
    n, bs = len(y), 128; steps = epochs * (n // bs); st = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]; z1 = h(X[idx])
            loss = F.cross_entropy(z1, y[idx], weight=cw)
            if arm in ("h0", "snr", "snr_mmd"):
                z2 = h(Xn[idx]); loss = loss + F.cross_entropy(z2, y[idx], weight=cw)
                if arm in ("snr", "snr_mmd"):
                    p1 = F.softmax(z1, -1).detach()
                    kl = (p1 * (torch.log(p1 + 1e-8) - F.log_softmax(z2, -1))).sum(-1)
                    s0 = 10.0 - 10.0 * min(1.0, st / (0.5 * steps))
                    loss = loss + (torch.sigmoid(0.4 * (s[idx] - s0)) * kl).mean()
            if arm in ("mmd", "snr_mmd"):
                feat = h[:3](X[idx]) if not lin else X[idx]
                d5 = dom[idx] == 5
                if d5.any() and (~d5).any(): loss = loss + 1.0 * rbf_mmd(feat[d5], feat[~d5])
            opt.zero_grad(); loss.backward(); opt.step(); st += 1
    h.eval(); return h


def main():
    tr, te = subsets()
    print("train", len(tr), "test", len(te), te.partition.value_counts().to_dict(), flush=True)
    os.makedirs(E, exist_ok=True)
    embed_set(tr, f"{E}/cd_train_clean.npz")
    embed_set(te, f"{E}/cd_test_clean.npz")
    embed_set(tr, f"{E}/cd_train_noisy.npz", noisy=True, seed=1)
    A = np.load(f"{E}/cd_train_clean.npz", allow_pickle=True); T = np.load(f"{E}/cd_test_clean.npz", allow_pickle=True)
    Nz = np.load(f"{E}/cd_train_noisy.npz", allow_pickle=True)
    res = {}
    for arm in ["linear", "mlp", "mmd", "h0", "snr", "snr_mmd"]:
        rs = []
        for seed in range(5):
            h = train(arm, A["mean"], A["sp"], A["dom"], Nz["mean"], Nz["snr"], seed)
            with torch.no_grad(): pr = h(torch.tensor(T["mean"], dtype=torch.float32)).argmax(1).numpy()
            r = {}
            for nm in ("seen", "unseen"):
                m = T["part"] == nm; r[f"BA_{nm}"] = float(balanced_accuracy_score(T["sp"][m], pr[m]))
            r["DSG"] = abs(r["BA_seen"] - r["BA_unseen"])
            m = T["part"] == "unseen"
            r["recall_unseen_per_species"] = {int(k): float((pr[m][T["sp"][m] == k] == k).mean()) for k in np.unique(T["sp"][m])}
            rs.append(r)
        res[arm] = rs
        print(arm, " ".join(f"{k} {np.mean([r[k] for r in rs]):.3f}±{np.std([r[k] for r in rs]):.3f}" for k in ("BA_seen", "BA_unseen", "DSG")), flush=True)
    json.dump(res, open(f"{ROOT}/results/cdmsc_probe_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
