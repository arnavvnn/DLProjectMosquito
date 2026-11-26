"""Aggregate the HPC runs (results/runs/<id>/final.json + preds_*.npz) into the final tables,
significance tests and figures.   python src/analyze_final.py [--runs results/runs] [--out results/final]

Pre-registered primary endpoint: Test B PR-AUC, proposed (det_snr) vs H0 (det_h0).
Decision rule: proposed wins if its seed-mean beats H0 by more than 2 x H0's seed sd AND the paired
bootstrap 95% CI on seed-averaged Test B predictions excludes 0.
"""
import argparse, glob, json, os, re
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc

ARMS_DET = [("det_clean", "Clean only (no mixing)"), ("det_frozen", "Frozen AST + head, H0"), ("det_h0", "H0: noise mixing"),
            ("det_mean", "Control: uniform down-weight"), ("det_shuf", "Control: shuffled w(s)"),
            ("det_snr", "Proposed: SNR reliability weight"), ("det_snrsoft", "Proposed + SNR soft targets (alpha 0.5)")]
ARMS_SP = [("sp_frozen", "Frozen AST + head"), ("sp_h0", "H0: noise mixing (ESC-50)"), ("sp_snr", "Proposed: SNR reliability weight"),
           ("sp_snrmmd", "Proposed + MMD domain alignment")]
ARMS_ABL = [("abl_supconw", "Proposed + SNR-weighted SupCon"),
            ("abl_supconu", "H0 + unweighted SupCon"), ("abl_klold", "H0 + SNR-weighted KL (old proposal)"),
            ("fu_klfixed", "H0 + unweighted KL consistency (follow-up)"), ("fu_softonly", "SNR soft targets only, no weighting (follow-up)"),
            ("abl_noisyonly", "Proposed, pooled noisy-only views (25% clean)"), ("abl_nocurr", "Proposed, no curriculum (s0 = 5 dB)"),
            ("abl_fullftsnr", "Proposed, full fine-tuning"), ("abl_fullfth0", "H0, full fine-tuning")]
sig = lambda z: 1 / (1 + np.exp(-z))
ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v) else "n/a"


def load(runs):
    R = {}
    for f in glob.glob(f"{runs}/*/final.json"):
        rid = os.path.basename(os.path.dirname(f)); m = re.match(r"(.+)_s(\d+)$", rid)
        if not m: continue
        R.setdefault(m.group(1), {})[int(m.group(2))] = (json.load(open(f)), os.path.dirname(f))
    return R


def preds(d, split):
    z = np.load(f"{d}/preds_{split}.npz"); return z["z"], z["y"]


def seed_avg_prob(R, arm, split, seeds):
    P, y = [], None
    for s in seeds:
        z, y = preds(R[arm][s][1], split); P.append(sig(z))
    return np.mean(P, 0), y


def boot(y, pa, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        d.append(ap(y[i], pa[i]) - ap(y[i], pb[i]))
    d = np.array(d); return float(ap(y, pa) - ap(y, pb)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def main():
    ag = argparse.ArgumentParser(); ag.add_argument("--runs", default="results/runs"); ag.add_argument("--out", default="results/final")
    a = ag.parse_args(); os.makedirs(a.out, exist_ok=True); R = load(a.runs); L = []; J = {"n_runs": sum(len(v) for v in R.values())}
    g = lambda arm, key, sub: [R[arm][s][0][key][sub] for s in sorted(R.get(arm, {})) if key in R[arm][s][0]]

    # ---------------- 1. detection main table
    L.append(f"# Final results ({J['n_runs']} runs)\n\n## 1. Detection, HumBugDB official split (LoRA AST, 10 epochs x 600 steps)\n")
    L.append("| Arm | seeds | Test B PR-AUC (primary) | Test B ROC-AUC | Test A PR-AUC | Test A ROC-AUC | Test B ECE raw | Test B ECE after temp. scaling | Test B Brier |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm, nm in ARMS_DET:
        if arm not in R: continue
        L.append(f"| {nm} | {len(R[arm])} | {ms(g(arm,'testB','pr_auc'))} | {ms(g(arm,'testB','roc_auc'))} | {ms(g(arm,'testA','pr_auc'))} | "
                 f"{ms(g(arm,'testA','roc_auc'))} | {ms(g(arm,'testB','ece'))} | {ms(g(arm,'testB_ts','ece'))} | {ms(g(arm,'testB','brier'))} |")
        J[arm] = {k: {m: g(arm, k, m) for m in ("pr_auc", "roc_auc", "ece", "brier")} for k in ("testA", "testB", "testB_ts")}
    L.append("\nPublished reference (Kiskin et al. 2021, Bayesian CNN): Test A ROC 0.985 / PR 0.981, Test B ROC 0.770 / PR 0.749.\n")

    # ---------------- 2. paired comparisons + bootstrap + decision rule
    L.append("## 2. Pre-registered comparisons (Test B PR-AUC)\n\n| Comparison | paired seed diff (mean ± sd, wins) | bootstrap on seed-averaged predictions: delta [95% CI], P(delta <= 0) |\n|---|---|---|")
    J["comparisons"] = {}
    for x, yv in [("det_snr", "det_h0"), ("det_snr", "det_mean"), ("det_snr", "det_shuf"), ("det_snrsoft", "det_snr"), ("det_snrsoft", "det_h0"), ("det_mean", "det_h0")]:
        if x not in R or yv not in R: continue
        seeds = sorted(set(R[x]) & set(R[yv]))
        if not seeds: continue
        d = np.array([R[x][s][0]["testB"]["pr_auc"] - R[yv][s][0]["testB"]["pr_auc"] for s in seeds])
        pa, yb = seed_avg_prob(R, x, "testB", seeds); pb, _ = seed_avg_prob(R, yv, "testB", seeds)
        b = boot(yb, pa, pb)
        J["comparisons"][f"{x}-{yv}"] = {"seed_diffs": d.tolist(), "boot": b}
        L.append(f"| {x} vs {yv} | {d.mean():+.4f} ± {d.std():.4f} ({int((d > 0).sum())}/{len(d)}) | {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}], p = {b[3]:.3f} |")
    if "det_snr" in R and "det_h0" in R and "det_snr-det_h0" in J["comparisons"]:
        h0 = g("det_h0", "testB", "pr_auc"); c = J["comparisons"]["det_snr-det_h0"]
        passed = (np.mean(g("det_snr", "testB", "pr_auc")) - np.mean(h0) > 2 * np.std(h0)) and c["boot"][1] > 0
        J["decision_rule_passed"] = bool(passed)
        L.append(f"\n**Decision rule (beat H0 by > 2 seed sd AND bootstrap CI excludes 0): {'PASSED' if passed else 'NOT PASSED'}.**\n")

    # ---------------- 3. SNR sweep + calibration vs SNR
    sw_arms = [x for x in ("det_clean", "det_h0", "det_mean", "det_snr", "det_snrsoft") if x in R]
    if sw_arms:
        keys = ["-10", "-5", "0", "5", "10", "clean"]; xs = [-10, -5, 0, 5, 10, 15]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        L.append("## 3. Controlled SNR sweep (Test A windows re-mixed with held-out background)\n\n| Arm | " + " | ".join(f"{k} dB" if k != "clean" else "clean" for k in keys) + " | ECE @ -10 dB | ECE clean |")
        L.append("|---|" + "---|" * (len(keys) + 2))
        for arm in sw_arms:
            nm = dict(ARMS_DET)[arm]
            M = np.array([[R[arm][s][0]["sweep"][k]["pr_auc"] for k in keys] for s in sorted(R[arm])])
            E = np.array([[R[arm][s][0]["sweep"][k]["ece"] for k in keys] for s in sorted(R[arm])])
            ax[0].errorbar(xs, M.mean(0), yerr=M.std(0), marker="o", capsize=3, label=nm)
            ax[1].errorbar(xs, E.mean(0), yerr=E.std(0), marker="o", capsize=3, label=nm)
            L.append(f"| {nm} | " + " | ".join(f"{m:.3f}" for m in M.mean(0)) + f" | {E.mean(0)[0]:.3f} | {E.mean(0)[-1]:.3f} |")
        for i, t in enumerate(("PR-AUC", "Expected calibration error")):
            ax[i].set_xticks(xs); ax[i].set_xticklabels([k if k != "clean" else "clean" for k in keys])
            ax[i].set_xlabel("in-band SNR of added held-out background (dB)"); ax[i].set_ylabel(t)
        ax[0].legend(fontsize=7); ax[0].set_title("Ranking under controlled noise", fontsize=10); ax[1].set_title("Calibration under controlled noise (lower is better)", fontsize=10)
        plt.tight_layout(); plt.savefig(f"{a.out}/fig_snr_sweep.png", dpi=150); plt.close()

    # ---------------- 4. reliability diagram on Test B
    rel = [x for x in ("det_h0", "det_snr", "det_snrsoft") if x in R]
    if rel:
        fig, ax = plt.subplots(figsize=(4.6, 4.2)); ax.plot([0, 1], [0, 1], "k:", lw=1)
        for arm in rel:
            p, y = seed_avg_prob(R, arm, "testB", sorted(R[arm])); b = np.minimum((p * 10).astype(int), 9)
            cx = [p[b == k].mean() for k in range(10) if (b == k).sum() > 10]; cy = [y[b == k].mean() for k in range(10) if (b == k).sum() > 10]
            ax.plot(cx, cy, "o-", label=dict(ARMS_DET)[arm])
        ax.set_xlabel("predicted probability of mosquito"); ax.set_ylabel("observed fraction mosquito"); ax.set_title("Test B reliability (seed-averaged)", fontsize=10)
        ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{a.out}/fig_reliability_testB.png", dpi=150); plt.close()

    # ---------------- 5. species
    if any(x in R for x, _ in ARMS_SP):
        L.append("\n## 4. Species, BioDCASE 2026 CD-MSC development test split\n\n| Arm | seeds | BA_unseen (primary) | BA_seen | DSG | ECE unseen (raw) | ECE unseen (temp. scaled) |\n|---|---|---|---|---|---|---|")
        L.append("| Official MTRCNN baseline (released outputs) | 10 | 0.185 ± 0.014 | 0.879 ± 0.010 | 0.694 ± 0.019 | n/a | n/a |")
        for arm, nm in ARMS_SP:
            if arm not in R: continue
            L.append(f"| {nm} | {len(R[arm])} | {ms(g(arm,'test','BA_unseen'))} | {ms(g(arm,'test','BA_seen'))} | {ms(g(arm,'test','DSG'))} | {ms(g(arm,'test','ece_unseen'))} | {ms(g(arm,'test_ts','ece_unseen'))} |")
            J[arm] = {m: g(arm, "test", m) for m in ("BA_unseen", "BA_seen", "DSG", "ece_unseen")}

    # ---------------- 6. ablations: each arm vs H0 on exactly the same seeds (paired)
    if any(x in R for x, _ in ARMS_ABL):
        L.append("\n## 5. Ablations and follow-ups (each compared with H0 on the same seeds)\n\n| Arm | seeds | Test B PR-AUC | H0, same seeds | paired diff (wins) | Test A PR-AUC | Test B ECE raw | H0 ECE, same seeds |\n|---|---|---|---|---|---|---|---|")
        for arm, nm in [("det_snr", "Proposed (reference)")] + ARMS_ABL:
            if arm not in R or "det_h0" not in R: continue
            ss = [s for s in sorted(R[arm]) if s in R["det_h0"]]
            if not ss: continue
            v = lambda a_, k, m: [R[a_][s][0][k][m] for s in ss]
            d = np.array(v(arm, "testB", "pr_auc")) - np.array(v("det_h0", "testB", "pr_auc"))
            L.append(f"| {nm} | {len(ss)} | {ms(v(arm,'testB','pr_auc'))} | {ms(v('det_h0','testB','pr_auc'))} | {d.mean():+.3f} ({int((d>0).sum())}/{len(d)}) | "
                     f"{ms(v(arm,'testA','pr_auc'))} | {ms(v(arm,'testB','ece'))} | {ms(v('det_h0','testB','ece'))} |")
            J[arm] = {"seeds": ss, "testB_pr": v(arm, "testB", "pr_auc"), "testB_roc": v(arm, "testB", "roc_auc"), "testB_ece": v(arm, "testB", "ece"), "paired_diff_vs_h0": d.tolist()}
        if "fu_spmmd01" in R:
            arm = "fu_spmmd01"
            L.append(f"\nSpecies follow-up, proposed + MMD at weight 0.1 ({len(R[arm])} seeds): BA_unseen {ms(g(arm,'test','BA_unseen'))}, BA_seen {ms(g(arm,'test','BA_seen'))}.")

    # ---------------- 7. bar figure of the primary endpoint
    bars = [(x, n) for x, n in ARMS_DET if x in R]
    if bars:
        fig, ax = plt.subplots(figsize=(10, 3.6)); m = [np.mean(g(x, "testB", "pr_auc")) for x, _ in bars]; sd = [np.std(g(x, "testB", "pr_auc")) for x, _ in bars]
        ax.bar(range(len(bars)), m, yerr=sd, capsize=3, color=["#c0392b" if "snr" in x else "#7f8c8d" if x in ("det_mean", "det_shuf") else "#2980b9" for x, _ in bars])
        for i, v in enumerate(m): ax.text(i, v + sd[i] + 0.003, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(bars))); ax.set_xticklabels([n.replace(": ", ":\n").replace(" + ", "\n+ ").replace(" (", "\n(") for _, n in bars], fontsize=7)
        lo = min(np.array(m) - np.array(sd)); ax.set_ylim(min(0.73, lo - 0.03), min(1, max(m) + 0.04)); ax.set_ylabel("Test B PR-AUC (mean ± sd over seeds)")
        ax.axhline(0.749, color="k", ls=":", lw=1); ax.text(-0.45, 0.752, "published Bayesian CNN (0.749)", fontsize=7, ha="left")
        plt.tight_layout(); plt.savefig(f"{a.out}/fig_testB_bars.png", dpi=150); plt.close()

    open(f"{a.out}/summary.md", "w").write("\n".join(L) + "\n"); json.dump(J, open(f"{a.out}/final_results.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
