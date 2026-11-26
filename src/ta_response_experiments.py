"""Experiments answering the TA's two objections (13 Nov), on the cached frozen-AST embeddings.

D1  Is class information destroyed at low SNR? Out-of-fold (grouped by file) logistic probe on the
    noisy training view, ROC-AUC per SNR bin. If AUC falls toward 0.5, low-SNR mixtures carry a hard
    "mosquito" label that the audio no longer supports, i.e. label noise.
D2  Does the embedding already "know" the SNR? Out-of-fold ridge regression of SNR from the embedding.
New arms (same head, data, seeds as the pilot):
  snr_sup   w(s) on the noisy-view supervised loss only (no KL): isolates SNR weighting from consistency
  snr_both  w(s) on the noisy-view supervised loss AND on the KL term
Extra metrics: Test B calibration (ECE), and prediction drift |p(clean) - p(noisy)| on the held-out sweep.
"""
import glob, json, os, sys
import numpy as np, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
sys.path.insert(0, os.path.dirname(__file__))
from probe_experiments import head, pred, metrics, L, E, ROOT

torch.set_num_threads(2)


def train_arm(arm, Xc, Xn, y, s, seed, epochs=30, lam_c=1.0, a=0.4):
    torch.manual_seed(seed); np.random.seed(seed)
    h = head(); opt = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=1e-3)
    Xc, Xn, y, s = map(lambda t: torch.tensor(t, dtype=torch.float32), (Xc, Xn, y, s))
    n, bs = len(y), 128; steps = epochs * (n // bs); st = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            z1 = h(Xc[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(z1, y[idx])
            if arm != "clean":
                s0 = 10.0 - 10.0 * min(1.0, st / (0.5 * steps))
                w = torch.sigmoid(a * (s[idx] - s0))
                if arm == "shuffled_sup": w = w[torch.randperm(len(w))]      # same weights, SNR link broken
                if arm == "mean_sup": w = torch.full_like(w, float(w.mean()))  # same total weight, uniform
                z2 = h(Xn[idx]).squeeze(-1)
                sup = F.binary_cross_entropy_with_logits(z2, y[idx], reduction="none")
                loss = loss + ((w * sup).mean() if arm in ("snr_sup", "snr_both", "shuffled_sup", "mean_sup") else sup.mean())
                if arm in ("fixed", "snr", "snr_both"):
                    p1 = torch.sigmoid(z1).detach()
                    kl = F.binary_cross_entropy_with_logits(z2, p1, reduction="none") - \
                         F.binary_cross_entropy(p1.clamp(1e-6, 1 - 1e-6), p1, reduction="none")
                    wk = torch.ones_like(w) if arm == "fixed" else w
                    loss = loss + lam_c * (wk * kl).mean()
            opt.zero_grad(); loss.backward(); opt.step(); st += 1
    h.eval(); return h


def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0.0
    for k in range(nb):
        m = b == k
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


ARMS = ["clean", "h0", "fixed", "snr", "snr_sup", "snr_both", "shuffled_sup", "mean_sup"]


def main():
    out = {}
    tr = L("train_clean_s0.npz"); nz = L("train_noisy_s1.npz"); A = L("testA_clean_s0.npz"); B = L("testB_clean_s0.npz")
    assert np.array_equal(tr["id"], nz["id"])
    y = tr["label"].astype(float); s = nz["snr"]; g = tr["id"]
    sw_clean = L("sweepA_clean_s0.npz")
    sweeps = {int(os.path.basename(f).split("_")[1].replace("sweep", "")): L(os.path.basename(f))
              for f in glob.glob(f"{E}/sweepA_sweep*_s0.npz")}

    # D1: information left in the noisy view, per SNR bin (out-of-fold, grouped by file)
    oof = np.zeros(len(y)); oof_c = np.zeros(len(y)); oof_s = np.zeros(len(y))
    for trn, te in GroupKFold(5).split(nz["mean"], y, g):
        sc = StandardScaler().fit(nz["mean"][trn])
        lr = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(nz["mean"][trn]), y[trn])
        oof[te] = lr.predict_proba(sc.transform(nz["mean"][te]))[:, 1]
        scc = StandardScaler().fit(tr["mean"][trn])
        lrc = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(scc.transform(tr["mean"][trn]), y[trn])
        oof_c[te] = lrc.predict_proba(scc.transform(tr["mean"][te]))[:, 1]
        rg = Ridge(alpha=10.0).fit(sc.transform(nz["mean"][trn]), s[trn]); oof_s[te] = rg.predict(sc.transform(nz["mean"][te]))
    bins = [(-10, -5), (-5, 0), (0, 5), (5, 10), (10, 20)]
    d1 = {"clean_view_auc": float(roc_auc_score(y, oof_c)), "bins": []}
    for lo, hi in bins:
        m = (s >= lo) & (s < hi)
        neg_med = np.median(oof[m & (y == 0)])
        d1["bins"].append({"bin": f"{lo} to {hi} dB", "n": int(m.sum()), "auc": float(roc_auc_score(y[m], oof[m])),
                           "pos_below_neg_median": float((oof[m & (y == 1)] < neg_med).mean())})
    out["D1_info_vs_snr"] = d1
    out["D2_snr_regression"] = {"r2": float(r2_score(s, oof_s)), "mae_db": float(np.mean(np.abs(s - oof_s))),
                                "r2_mosquito_only": float(r2_score(s[y == 1], oof_s[y == 1])),
                                "r2_background_only": float(r2_score(s[y == 0], oof_s[y == 0]))}
    print(json.dumps(out, indent=1), flush=True)

    # Arms
    pos = sw_clean["label"] == 1
    for arm in ARMS:
        rs = []
        for seed in range(5):
            h = train_arm(arm, tr["mean"], nz["mean"], y, s, seed)
            pB = pred(h, B["mean"]); pc = pred(h, sw_clean["mean"])
            r = {"testA": metrics(A["label"], pred(h, A["mean"])), "testB": metrics(B["label"], pB),
                 "ece_B": ece(B["label"], pB), "sweep_pr": {}, "sweep_roc": {}, "drift_pos": {}}
            for snr, z in sorted(sweeps.items()):
                pz = pred(h, z["mean"])
                r["sweep_pr"][str(snr)] = float(average_precision_score(z["label"], pz))
                r["sweep_roc"][str(snr)] = float(roc_auc_score(z["label"], pz))
                r["drift_pos"][str(snr)] = float(np.mean(np.abs(pc[pos] - pz[pos])))
            rs.append(r)
        out[arm] = rs
        f = lambda k, m: "%.3f±%.3f" % (np.mean([r[k][m] for r in rs]), np.std([r[k][m] for r in rs]))
        print(arm, "B roc", f("testB", "roc_auc"), "pr", f("testB", "pr_auc"), "| A pr", f("testA", "pr_auc"),
              "| ECE_B %.3f" % np.mean([r["ece_B"] for r in rs]),
              "| PR@-10 %.3f" % np.mean([r["sweep_pr"]["-10"] for r in rs]),
              "| drift@0 %.3f" % np.mean([r["drift_pos"]["0"] for r in rs]), flush=True)
    json.dump(out, open(f"{ROOT}/results/ta_response_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
