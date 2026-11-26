"""Pilot experiments on cached frozen-AST embeddings (CPU-feasible stand-in for LoRA).

Head = 2-layer MLP on the 768-d mean-token embedding. Arms (same head, same epochs,
same data; only the loss / views differ):
  clean     clean view only
  h0        clean + noisy views, hard labels on both            (noise mixing as augmentation)
  fixed     h0 + KL(stopgrad p_clean || p_noisy), weight 1
  snr       h0 + KL weighted by w(s) = sigmoid(0.4 (s - s0)), s0: 10 -> 0 dB
Also: logistic-regression probes on band-limited vs native (non-band-limited) training
audio to measure the sample-rate shortcut.
Metrics: Test A / Test B ROC-AUC and PR-AUC, and PR-AUC on Test A re-mixed with
held-out background at fixed in-band SNRs. 5 seeds per arm.
"""
import glob, json, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = os.environ.get("MOSQ_ROOT", "."); E = f"{ROOT}/data/emb"
torch.set_num_threads(2)
L = lambda f: np.load(f"{E}/{f}", allow_pickle=True)


def metrics(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def head(d=768):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))


def train_arm(arm, Xc, Xn, y, s, seed, epochs=30, lam_c=1.0, a=0.4):
    torch.manual_seed(seed); np.random.seed(seed)
    h = head(); opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=1e-3)
    Xc, Xn, y, s = map(lambda t: torch.tensor(t, dtype=torch.float32), (Xc, Xn, y, s))
    n_views = Xn.shape[0] // Xc.shape[0]
    n, bs = len(y), 128; steps = epochs * (n // bs); st = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]; v = torch.randint(0, n_views, (len(idx),))
            xn_i = Xn[v * n + idx]; s_i = s[v * n + idx]
            z1 = h(Xc[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(z1, y[idx])
            if arm != "clean":
                z2 = h(xn_i).squeeze(-1)
                loss = loss + F.binary_cross_entropy_with_logits(z2, y[idx])
                if arm in ("fixed", "snr"):
                    p1 = torch.sigmoid(z1).detach()
                    kl = F.binary_cross_entropy_with_logits(z2, p1, reduction="none") - \
                         F.binary_cross_entropy(p1.clamp(1e-6, 1 - 1e-6), p1, reduction="none")
                    s0 = 10.0 - 10.0 * min(1.0, st / (0.5 * steps))
                    w = torch.ones_like(s_i) if arm == "fixed" else torch.sigmoid(a * (s_i - s0))
                    loss = loss + lam_c * (w * kl).mean()
            opt.zero_grad(); loss.backward(); opt.step(); st += 1
    h.eval(); return h


def pred(h, X):
    with torch.no_grad(): return torch.sigmoid(h(torch.tensor(X, dtype=torch.float32)).squeeze(-1)).numpy()


def main():
    out = {}
    tr = L("train_clean_s0.npz"); A = L("testA_clean_s0.npz"); B = L("testB_clean_s0.npz")
    noisy = [L(os.path.basename(f)) for f in sorted(glob.glob(f"{E}/train_noisy_s*.npz"))]
    noisy = [z for z in noisy if np.array_equal(z["id"], tr["id"]) and np.array_equal(z["offset"], tr["offset"])]
    print("noisy views:", len(noisy))
    Xc, y = tr["mean"], tr["label"].astype(float)
    Xn = np.concatenate([z["mean"] for z in noisy]); s = np.concatenate([z["snr"] for z in noisy])
    sweeps = {int(os.path.basename(f).split("_")[1].replace("sweep", "")): L(os.path.basename(f))
              for f in glob.glob(f"{E}/sweepA_sweep*_s0.npz")}
    sweepA_clean = L("sweepA_clean_s0.npz") if os.path.exists(f"{E}/sweepA_clean_s0.npz") else None

    # 1) Linear probes: band-limited vs native training audio (sample-rate shortcut)
    for tag in ["clean", "native"]:
        f = f"{E}/train_{tag}_s0.npz"
        if not os.path.exists(f): continue
        z = L(os.path.basename(f)); sc = StandardScaler().fit(z["mean"])
        lr = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(z["mean"]), z["label"])
        out[f"linear_probe_train_{tag}"] = {"testA": metrics(A["label"], lr.predict_proba(sc.transform(A["mean"]))[:, 1]),
                                            "testB": metrics(B["label"], lr.predict_proba(sc.transform(B["mean"]))[:, 1])}
        # how well does a probe separate 8 kHz from 44.1 kHz recordings? (shortcut capacity)
    print(json.dumps({k: v for k, v in out.items()}, indent=1))

    # 2) Consistency pilot: 4 arms x 5 seeds
    arms = ["clean", "h0", "fixed", "snr"] if noisy else ["clean"]
    for arm in arms:
        rs = []
        for seed in range(5):
            h = train_arm(arm, Xc, Xn if noisy else Xc, y, s if noisy else np.zeros(len(y)), seed)
            r = {"testA": metrics(A["label"], pred(h, A["mean"])), "testB": metrics(B["label"], pred(h, B["mean"]))}
            if sweepA_clean is not None:
                r["sweep_pr"] = {"clean": float(average_precision_score(sweepA_clean["label"], pred(h, sweepA_clean["mean"])))}
                for snr, z in sorted(sweeps.items()):
                    r["sweep_pr"][str(snr)] = float(average_precision_score(z["label"], pred(h, z["mean"])))
            rs.append(r)
        out[f"mlp_{arm}"] = rs
        agg = lambda k, m: (np.mean([r[k][m] for r in rs]), np.std([r[k][m] for r in rs]))
        print(arm, "A roc %.3f±%.3f pr %.3f±%.3f | B roc %.3f±%.3f pr %.3f±%.3f" %
              (*agg("testA", "roc_auc"), *agg("testA", "pr_auc"), *agg("testB", "roc_auc"), *agg("testB", "pr_auc")), flush=True)
    json.dump(out, open(f"{ROOT}/results/probe_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
