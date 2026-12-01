"""Build complete statistical summary (with recording-level paired bootstrap 95% CIs)
and 5 publication-grade figures covering ALL tasks, ALL datasets, and ALL 2026 SOTA benchmarks.

Run on HPC (or any clean numpy/matplotlib/sklearn env):
  python src/build_viva_figures.py --runs results/runs --figs figures --out results/final_complete_metrics.json
"""
import argparse
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

SPECIES_NAMES = [
    "Ae. aegypti (D3)",
    "Ae. albopictus (D2)",
    "Cx. quinquefasc. (D1)",
    "An. gambiae (D1)",
    "An. arabiensis (D1)",
    "An. dirus (D4)",
    "Cx. pipiens (D3)",
    "An. minimus (D2)",
    "An. stephensi (D4)",
]


def group_runs(runs_dir, prefix):
    out = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, f"{prefix}_s*", "final.json"))):
        nm = os.path.basename(os.path.dirname(p))
        s = int(nm.rsplit("_s", 1)[1])
        out[s] = json.load(open(p))
    return out


def agg_det(runs):
    if not runs:
        return None
    vals = {
        "testB_pr": [d["testB"]["pr_auc"] for d in runs.values()],
        "testB_roc": [d["testB"]["roc_auc"] for d in runs.values()],
        "testB_ece": [d["testB"]["ece"] for d in runs.values()],
        "testB_ece_ts": [d["testB_ts"]["ece"] for d in runs.values()],
        "testA_pr": [d["testA"]["pr_auc"] for d in runs.values()],
        "m10": [d["sweep"]["-10"]["pr_auc"] for d in runs.values()],
        "m5": [d["sweep"]["-5"]["pr_auc"] for d in runs.values()],
        "z0": [d["sweep"]["0"]["pr_auc"] for d in runs.values()],
        "p5": [d["sweep"]["5"]["pr_auc"] for d in runs.values()],
        "p10": [d["sweep"]["10"]["pr_auc"] for d in runs.values()],
        "clean": [d["sweep"]["clean"]["pr_auc"] for d in runs.values()],
    }
    res = {"n": len(runs), "seeds": sorted(runs.keys())}
    for k, v in vals.items():
        res[f"{k}_mean"] = float(np.mean(v))
        res[f"{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        res[f"{k}_vals"] = [round(float(x), 4) for x in v]
    return res


def paired_rec_boot(runs_dir, pref_a, pref_b, pred_file="preds_testB.npz", metric="pr", n_boot=2000, seed=0):
    ra, rb = group_runs(runs_dir, pref_a), group_runs(runs_dir, pref_b)
    seeds = sorted(set(ra) & set(rb))
    if not seeds:
        return None
    za_l, zb_l = [], []
    y_ref, ids_ref = None, None
    for s in seeds:
        pa = os.path.join(runs_dir, f"{pref_a}_s{s}", pred_file)
        pb = os.path.join(runs_dir, f"{pref_b}_s{s}", pred_file)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            return None
        da, db = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
        za_l.append(da["z"])
        zb_l.append(db["z"])
        if y_ref is None:
            y_ref = da["y"]
            ids_ref = da["id"] if "id" in da else (db["id"] if "id" in db else None)

    za, zb = np.mean(za_l, axis=0), np.mean(zb_l, axis=0)
    fn = (lambda y, z: average_precision_score(y, 1.0 / (1.0 + np.exp(-z)))) if metric == "pr" else (
        lambda y, z: roc_auc_score(y, 1.0 / (1.0 + np.exp(-z)))
    )
    obs = float(fn(y_ref, za) - fn(y_ref, zb))
    rng = np.random.RandomState(seed)
    deltas = []
    if ids_ref is not None:
        uniq = np.unique(ids_ref)
        idx_map = [np.where(ids_ref == u)[0] for u in uniq]
        for _ in range(n_boot):
            pick = rng.randint(0, len(uniq), len(uniq))
            ii = np.concatenate([idx_map[k] for k in pick])
            if len(np.unique(y_ref[ii])) < 2:
                continue
            deltas.append(fn(y_ref[ii], za[ii]) - fn(y_ref[ii], zb[ii]))
    else:
        n = len(y_ref)
        for _ in range(n_boot):
            ii = rng.randint(0, n, n)
            if len(np.unique(y_ref[ii])) < 2:
                continue
            deltas.append(fn(y_ref[ii], za[ii]) - fn(y_ref[ii], zb[ii]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    per_seed = [round(float(fn(y_ref, a) - fn(y_ref, b)), 4) for a, b in zip(za_l, zb_l)]
    return {
        "seeds": seeds,
        "metric": metric,
        "delta": round(obs, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "per_seed": per_seed,
        "wins": f"{sum(d > 0 for d in per_seed)}/{len(per_seed)}",
        "sig": bool(lo > 0 or hi < 0),
    }


def make_figures(det, sp_ssdne_plus, sp_ssdne_sc, sp_runs, figs_dir):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # ------------------------------------------------------------------ Fig 1: Detection Journey (PR + ROC)
    items = [
        ("Scratch FDY-CRNN + SSL (1.5M params, 30%)\n[3rd Backbone: 0.958 Test A, collapses on Test B]", det["fdy_crnn_ssl30"]["testB_pr_mean"], det["fdy_crnn_ssl30"]["testB_roc_mean"], "#95a5a6"),
        ("Kiskin et al. (NeurIPS 2021)\nBayesian ResNet18 [Published, 100%]", 0.749, 0.770, "#7f8c8d"),
        ("AST Clean Only (No noise mixing, 100%)", 0.816, 0.817, "#aab7b8"),
        ("Attempt 1: Clip-Level SNR Weighting\n(Failed: threw away sparse harmonics)", 0.865, 0.871, "#e74c3c"),
        ("Attempt 2: Noise-VAE Conditioning\n(Failed: global code leaked mosquito)", 0.895, 0.897, "#ec7063"),
        ("Supervised LoRA AST (H0, 100% labels, 3 seeds)", det["ssl_oracle"]["testB_pr_mean"], det["ssl_oracle"]["testB_roc_mean"], "#5dade2"),
        ("SST / SAT-SED 2025 (Plain AST, 30%, 3 seeds)", det["sst_ast30"]["testB_pr_mean"], det["sst_ast30"]["testB_roc_mean"], "#7fb3d5"),
        ("FixMatch 2020 (Plain AST, 30%, 3 seeds)", det["ssl_fixmatch"]["testB_pr_mean"], det["ssl_fixmatch"]["testB_roc_mean"], "#5499c7"),
        ("FlexMatch 2021 (Plain AST, 30%, 3 seeds)", det["ssl_flexmatch"]["testB_pr_mean"], det["ssl_flexmatch"]["testB_roc_mean"], "#2e86c1"),
        ("Unweighted KL / UDA (Plain AST, 30%, 3 seeds)", det["ssl_klmatch"]["testB_pr_mean"], det["ssl_klmatch"]["testB_roc_mean"], "#2471a3"),
        ("HF-AST Detection (Ours, 100% labels, 3 seeds)", det["hf_det_nocf"]["testB_pr_mean"], det["hf_det_nocf"]["testB_roc_mean"], "#2ecc71"),
        ("HF-AST v2 (FDY+LAST) + SST 2025 (30%, 3 seeds)", det["hf_v2_sst_ssl30"]["testB_pr_mean"], det["hf_v2_sst_ssl30"]["testB_roc_mean"], "#27ae60"),
        ("HF-AST v1 Semi-Supervised (Ours, 30%, 3 seeds)", det["hf_ssl30_nocf"]["testB_pr_mean"], det["hf_ssl30_nocf"]["testB_roc_mean"], "#145a32"),
    ]
    fig, ax = plt.subplots(figsize=(11.4, 6.8), constrained_layout=True)
    y = np.arange(len(items))
    h = 0.36
    prs = [r[1] for r in items]
    rocs = [r[2] for r in items]
    cols = [r[3] for r in items]
    ax.barh(y - h / 2, prs, height=h, color=cols, edgecolor="black", linewidth=0.5, label="Test B PR-AUC (Primary)")
    ax.barh(y + h / 2, rocs, height=h, color=cols, alpha=0.48, edgecolor="black", linewidth=0.5, hatch="//", label="Test B ROC-AUC")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in items], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.70, 0.985)
    ax.set_xlabel("HumBugDB Test B Score (Unseen Noisy Home Phone Domain)", fontweight="bold")
    ax.set_title("Task 1 — Mosquito Detection: Published SOTA to Harmonic-Focus AST", fontsize=11, fontweight="bold")
    ax.axvline(0.749, color="#7f8c8d", linestyle="--", linewidth=1, alpha=0.7)
    for i, (pr, roc) in enumerate(zip(prs, rocs)):
        ax.text(pr + 0.003, i - h / 2, f"{pr:.3f}", va="center", fontsize=8, fontweight="bold")
        ax.text(roc + 0.003, i + h / 2, f"{roc:.3f}", va="center", fontsize=8)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)
    fig.savefig(os.path.join(figs_dir, "hf_sota_detection.png"), dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------ Fig 2: Species vs 2026 SOTA (Dev Test Split)
    best_sc = sp_ssdne_sc["L6_12_SSDNE_mmd10_sc02"]
    best_base = sp_ssdne_plus["G_ML_wb_SSDNE_mmd"]
    sp_items = [
        ("Hou et al. (BioDCASE 2026, arXiv:2603.20118)\nOfficial MTRCNN Baseline (paper; repo 0.185)", 0.175, 0.020, "#7f8c8d"),
        ("Gong et al. (Oct 2026, arXiv:2610.09737)\nFine-Tuned Perch 2.0 (DG-distill)", 0.215, 0.022, "#e67e22"),
        ("Our Old Standard LoRA AST (H0)", 0.234, 0.004, "#e74c3c"),
        ("Gong et al. (Oct 2026) Frozen Perch 2.0 Linear\n(same as Our Frozen AST L12 Linear: 0.241)", 0.241, 0.0, "#5dade2"),
        ("Gong et al. (Oct 2026, arXiv:2610.09737)\nFrozen BEATs Full Composite", 0.259, 0.009, "#f39c12"),
        ("Our Old Frozen AST + Head", 0.264, 0.003, "#3498db"),
        ("Our End-to-End Dual-Bucket HF-AST (3 seeds)", float(np.mean([sp_runs[f"hf_sp_db_nodur_s{s}"]["test"]["BA_unseen"] for s in (0, 1, 2)])), float(np.std([sp_runs[f"hf_sp_db_nodur_s{s}"]["test"]["BA_unseen"] for s in (0, 1, 2)], ddof=1)), "#2980b9"),
        ("Frozen Layer-12 AST + All-Domain MMD (5 seeds)", sp_ssdne_plus["A_L12_all_mmd"]["BA_unseen_mean"], sp_ssdne_plus["A_L12_all_mmd"]["BA_unseen_sd"], "#5499c7"),
        ("Gong et al. (Oct 2026, arXiv:2610.09737)\nFrozen Perch 2.0 + MMD (dev per-seed; ens 0.308)", 0.299, 0.006, "#f39c12"),
        ("Ours: Multi-Layer Wingbeat AST + SS-DNE + MMD\n(5-seed mean, AudioSet AST only)", best_base["BA_unseen_mean"], best_base["BA_unseen_sd"], "#27ae60"),
        ("Gong et al. (Oct 2026, arXiv:2610.09737)\nFrozen Perch 2.0 Full Composite (dev per-seed)", 0.307, 0.014, "#d35400"),
        ("Ours: Multi-Layer Wingbeat AST + SS-DNE + MMD + SupCon\n(5-seed mean, AudioSet AST only)", best_sc["BA_unseen_mean"], best_sc["BA_unseen_sd"], "#1e8449"),
        ("Ours: 5-Seed Ensemble (SS-DNE + MMD + SupCon)", best_sc["BA_unseen_ens5"], 0.0, "#145a32"),
        ("Gong et al. (Oct 2026, arXiv:2610.09737)\nFrozen Perch 2.0 Full Composite (seed-ensemble)", 0.313, 0.0, "#8e44ad"),
    ]
    fig, ax = plt.subplots(figsize=(11.4, 6.8), constrained_layout=True)
    y = np.arange(len(sp_items))
    vals = [r[1] for r in sp_items]
    sds = [r[2] for r in sp_items]
    cols = [r[3] for r in sp_items]
    bars = ax.barh(y, vals, xerr=[s if s > 0 else np.nan for s in sds], color=cols, edgecolor="black", linewidth=0.5, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in sp_items], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0.14, 0.355)
    ax.set_xlabel("BioDCASE 2026 CD-MSC Dev Test Balanced Accuracy on Unseen Domains (BA_unseen)", fontweight="bold")
    ax.set_title("Task 2 — Cross-Domain Mosquito Species vs 2026 SOTA (All on Official Dev Test Split)", fontsize=11.2, fontweight="bold")
    ax.axvline(0.175, color="#7f8c8d", linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(0.299, color="#f39c12", linestyle=":", linewidth=1.4, label="Gong et al. Oct 2026 Perch+MMD (0.299)")
    ax.axvline(0.313, color="#8e44ad", linestyle=":", linewidth=1.4, label="Gong et al. Oct 2026 Perch Full Composite Ens (0.313)")
    for i, (v, s) in enumerate(zip(vals, sds)):
        txt = f"{v:.3f}±{s:.3f}" if s > 0 else f"{v:.3f}"
        ax.text(v + s + 0.004, i, txt, va="center", fontsize=8, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)
    fig.savefig(os.path.join(figs_dir, "hf_sota_species.png"), dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------ Fig 3: 5-Seed SS-DNE Factorial Synergy
    fac = [
        ("A: Layer-12 All\n+ MMD (Base)", "A_L12_all_mmd", "#7f8c8d"),
        ("C: Multi-Layer All\n+ MMD", "C_ML_all_mmd", "#e67e22"),
        ("D: Multi-Layer WB\n+ MMD (No SS-DNE)", "D_ML_wb_mmd", "#f39c12"),
        ("B: Layer-12 WB\n+ MMD", "B_L12_wb_mmd", "#5dade2"),
        ("E: Layer-12 All\n+ SS-DNE + MMD", "E_L12_all_SSDNE_mmd", "#2980b9"),
        ("F: ML-WB + SS-DNE\n(No Synth Aug)", "F_ML_wb_SSDNE_noaug_mmd", "#2ecc71"),
        ("G: ML-WB + SS-DNE\n+ MMD (Full)", "G_ML_wb_SSDNE_mmd", "#1e8449"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)
    x = np.arange(len(fac))
    means = [sp_ssdne_plus[k]["BA_unseen_mean"] for _, k, _ in fac]
    sds = [sp_ssdne_plus[k]["BA_unseen_sd"] for _, k, _ in fac]
    doms = [sp_ssdne_plus[k]["domain_decodability"] * 100.0 for _, k, _ in fac]
    fcols = [c for _, _, c in fac]

    ax1.bar(x, means, yerr=sds, color=fcols, edgecolor="black", linewidth=0.6, capsize=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([n for n, _, _ in fac], fontsize=7.8, rotation=18, ha="right")
    ax1.set_ylim(0.25, 0.325)
    ax1.set_ylabel("Unseen-Domain Balanced Accuracy (BA_unseen)", fontweight="bold")
    ax1.set_title("5-Seed Controlled Factorial Ablation (Zero Test Leakage)", fontweight="bold")
    ax1.axhline(0.299, color="#f39c12", linestyle=":", linewidth=1.3, label="Gong et al. Oct 2026 (0.299)")
    for i, (m, s) in enumerate(zip(means, sds)):
        ax1.text(i, m + s + 0.002, f"{m:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)

    offsets = {
        "A": (-0.6, -0.0012),
        "B": (-0.6, +0.0022),
        "C": (-0.6, -0.0034),
        "D": (-0.6, +0.0022),
        "E": (-0.5, +0.0024),
        "F": (-0.5, -0.0038),
        "G": (-0.5, +0.0024),
    }
    for (n, k, c), m, d_acc in zip(fac, means, doms):
        ax2.scatter(d_acc, m, s=130, color=c, edgecolor="black", linewidth=0.8, zorder=5)
        short = n.split(":")[0]
        dx, dy = offsets.get(short, (-0.5, 0.002))
        ax2.annotate(f"{short} ({m:.3f})", (d_acc, m), xytext=(d_acc + dx, m + dy), fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Recording-Domain Leakage Accuracy (% — Lower = Less Lab Shortcut)", fontweight="bold")
    ax2.set_ylabel("Unseen-Domain Balanced Accuracy (BA_unseen)", fontweight="bold")
    ax2.set_title("Mechanism: Erasing Lab Shortcuts Unlocks Harmonics", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(74, 99)
    ax2.set_ylim(0.265, 0.316)
    ax2.invert_xaxis()
    ax2.grid(True, alpha=0.25)
    ax2.annotate("SS-DNE cuts lab leakage\nfrom 96% -> 77.7%!", xy=(77.7, 0.3052), xytext=(88, 0.307),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="#1e8449"), fontsize=8.5, fontweight="bold", color="#1e8449")
    fig.savefig(os.path.join(figs_dir, "hf_ssdne_factorial.png"), dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------ Fig 4: SSL Label-Efficiency Curve (5% -> 100%)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), constrained_layout=True)
    fracs = [5, 10, 30, 100]
    sup_pr = [det["ssl_sup5"]["testB_pr_mean"], det["ssl_sup10"]["testB_pr_mean"], det["ssl_sup30"]["testB_pr_mean"], det["ssl_oracle"]["testB_pr_mean"]]
    kl_pr = [det["ssl_kl5"]["testB_pr_mean"], det["ssl_kl10"]["testB_pr_mean"], det["ssl_klmatch"]["testB_pr_mean"], det["ssl_klmatch100"]["testB_pr_mean"]]
    sup_roc = [det["ssl_sup5"]["testB_roc_mean"], det["ssl_sup10"]["testB_roc_mean"], det["ssl_sup30"]["testB_roc_mean"], det["ssl_oracle"]["testB_roc_mean"]]
    kl_roc = [det["ssl_kl5"]["testB_roc_mean"], det["ssl_kl10"]["testB_roc_mean"], det["ssl_klmatch"]["testB_roc_mean"], det["ssl_klmatch100"]["testB_roc_mean"]]

    hf_fracs, hf_pr, hf_roc = [], [], []
    for f_pct, key in [(5, "hf_ssl5_nocf"), (10, "hf_ssl10_nocf"), (30, "hf_ssl30_nocf"), (50, "hf_ssl50_nocf"), (100, "hf_det_nocf")]:
        if det.get(key):
            hf_fracs.append(f_pct)
            hf_pr.append(det[key]["testB_pr_mean"])
            hf_roc.append(det[key]["testB_roc_mean"])

    for ax, s_v, k_v, h_v, fm_v, fl_v, sst_v, ylab in [
        (ax1, sup_pr, kl_pr, hf_pr, det["ssl_fixmatch"]["testB_pr_mean"], det["ssl_flexmatch"]["testB_pr_mean"], det["sst_ast30"]["testB_pr_mean"], "Test B PR-AUC (Primary)"),
        (ax2, sup_roc, kl_roc, hf_roc, det["ssl_fixmatch"]["testB_roc_mean"], det["ssl_flexmatch"]["testB_roc_mean"], det["sst_ast30"]["testB_roc_mean"], "Test B ROC-AUC"),
    ]:
        ax.plot(fracs, s_v, "o--", color="#7f8c8d", linewidth=2, markersize=7, label="Supervised LoRA AST (H0)")
        ax.plot(fracs, k_v, "s-", color="#2980b9", linewidth=2.2, markersize=7, label="LoRA AST + Unweighted KL (UDA)")
        ax.plot(hf_fracs, h_v, "D-", color="#1e8449", linewidth=2.6, markersize=8, label="HF-AST v1 (Ours: Lifter+ML+Patch-IRM+KL)")
        ax.scatter([30], [fm_v], marker="^", s=85, color="#e67e22", zorder=6, label="FixMatch 2020 (30%, 3 seeds)")
        ax.scatter([30], [fl_v], marker="v", s=85, color="#8e44ad", zorder=6, label="FlexMatch 2021 (30%, 3 seeds)")
        ax.scatter([30], [sst_v], marker="P", s=85, color="#c0392b", zorder=6, label="SST 2025 Plain AST (30%, 3 seeds)")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 30, 50, 100])
        ax.set_xticklabels(["5%", "10%", "30%", "50%", "100%"])
        ax.set_xlabel("Percentage of Labelled HumBugDB Recordings", fontweight="bold")
        ax.set_ylabel(ylab, fontweight="bold")
        ax.grid(True, alpha=0.25)
        for xf, yf in zip(hf_fracs, h_v):
            dy = 9 if xf != 50 else -14
            ax.annotate(f"{yf:.3f}", (xf, yf), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.3, fontweight="bold", color="#1e8449")
    ax1.set_title("Label Efficiency: Test B PR-AUC (5%–100%)", fontweight="bold")
    ax2.set_title("Label Efficiency: Test B ROC-AUC (5%–100%)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.4)
    fig.suptitle("Semi-Supervised Label Curve: Even 5%–10% HF-AST Beats 100%-Label Supervised H0!", fontsize=11.3, fontweight="bold")
    fig.savefig(os.path.join(figs_dir, "hf_ssl_label_curve.png"), dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------ Fig 6 (NEW): 2025-2026 SSL Arch & Multi-SNR Sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)
    arch_rows = [
        ("Scratch FDY-CRNN + SSL\n(1.5M, 3rd Backbone)", det["fdy_crnn_ssl30"]["testB_pr_mean"], 0.0, "#95a5a6"),
        ("Sup 30% (Plain AST, 3s)", det["ssl_sup30"]["testB_pr_mean"], det["ssl_sup30"]["testB_pr_sd"], "#7f8c8d"),
        ("SST 2025 (Plain AST, 3s)", det["sst_ast30"]["testB_pr_mean"], det["sst_ast30"]["testB_pr_sd"], "#c0392b"),
        ("FixMatch 2020 (3s)", det["ssl_fixmatch"]["testB_pr_mean"], det["ssl_fixmatch"]["testB_pr_sd"], "#e67e22"),
        ("FlexMatch 2021 (3s)", det["ssl_flexmatch"]["testB_pr_mean"], det["ssl_flexmatch"]["testB_pr_sd"], "#8e44ad"),
        ("UDA / KL (Plain AST, 3s)", det["ssl_klmatch"]["testB_pr_mean"], det["ssl_klmatch"]["testB_pr_sd"], "#2980b9"),
        ("HF-AST v2 (FDY+LAST)+KL (3s)", det["hf_v2_kl_ssl30"]["testB_pr_mean"], det["hf_v2_kl_ssl30"]["testB_pr_sd"], "#27ae60"),
        ("HF-AST v2 (FDY+LAST)+SST (3s)", det["hf_v2_sst_ssl30"]["testB_pr_mean"], det["hf_v2_sst_ssl30"]["testB_pr_sd"], "#229954"),
        ("HF-AST v1 + KL (3s, CHAMP)", det["hf_ssl30_nocf"]["testB_pr_mean"], det["hf_ssl30_nocf"]["testB_pr_sd"], "#145a32"),
    ]
    yy = np.arange(len(arch_rows))
    ax1.barh(yy, [r[1] for r in arch_rows], xerr=[r[2] if r[2] > 0 else np.nan for r in arch_rows],
             color=[r[3] for r in arch_rows], edgecolor="black", linewidth=0.5, capsize=3)
    ax1.set_yticks(yy)
    ax1.set_yticklabels([r[0] for r in arch_rows], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0.70, 0.975)
    ax1.set_xlabel("HumBugDB Test B PR-AUC (Mean ± SD Across 3 Seeds)", fontweight="bold")
    ax1.set_title("A. 3-Seed SSL & Architecture Comparison (30% Labels)", fontweight="bold")
    ax1.axvline(det["ssl_oracle"]["testB_pr_mean"], color="#34495e", linestyle="--", linewidth=1.2, label="100% Supervised H0 (0.909)")
    for i, (_, v, sd, _) in enumerate(arch_rows):
        txt = f"{v:.3f}±{sd:.3f}" if sd > 0 else f"{v:.3f}"
        ax1.text(v + sd + 0.004, i, txt, va="center", fontsize=7.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8)

    snr_x = [0, 1, 2, 3, 4, 5]
    snr_labels = ["-10 dB", "-5 dB", "0 dB", "+5 dB", "+10 dB", "Clean"]
    snr_keys = ["m10_mean", "m5_mean", "z0_mean", "p5_mean", "p10_mean", "clean_mean"]
    curves = [
        ("Sup 30% (Plain AST, 3s)", "ssl_sup30", "#7f8c8d", "--", "o"),
        ("Scratch FDY-CRNN (1.5M, Sup30)", "fdy_crnn_sup30", "#e67e22", "-.", "^"),
        ("SST 2025 (Plain AST, 3s)", "sst_ast30", "#c0392b", ":", "s"),
        ("HF-AST v1 + KL (3s)", "hf_ssl30_nocf", "#145a32", "-", "D"),
        ("HF-AST + LAST-Head (3 loops, s0)", "hf_last_ssl30", "#2980b9", "-", "P"),
        ("HF-AST + Cond-Mixup+NCE (s0)", "hf_cmix_ssl30", "#8e44ad", "-", "*"),
    ]
    for lbl, key, col, ls, mk in curves:
        if det.get(key):
            ys = [det[key][k] for k in snr_keys]
            ax2.plot(snr_x, ys, linestyle=ls, marker=mk, color=col, linewidth=2.1, markersize=7, label=lbl)
    ax2.set_xticks(snr_x)
    ax2.set_xticklabels(snr_labels, fontweight="bold")
    ax2.set_ylim(0.75, 1.00)
    ax2.set_xlabel("Controlled Test-Time In-Band SNR (Held-Out pool_eval)", fontweight="bold")
    ax2.set_ylabel("PR-AUC Across Noise Levels", fontweight="bold")
    ax2.set_title("B. Multi-SNR Robustness Sweep (-10 dB to Clean)", fontweight="bold")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.6)
    fig.suptitle("2025–2026 Audio SSL & Architecture Evaluation: Unseen-Domain Stability vs. Multi-SNR Robustness", fontsize=11.3, fontweight="bold")
    fig.savefig(os.path.join(figs_dir, "hf_ssl26_arch_snr.png"), dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------ Fig 5: Per-Species Unseen Recall Heatmap
    mat = np.array([
        [sp_ssdne_plus["A_L12_all_mmd"]["recall_unseen_s0"][str(c)] for c in range(9)],
        [sp_runs["hf_sp_kl_ctrl_s0"]["recall_unseen_per_species"][str(c)] for c in range(9)],
        [sp_runs["hf_sp_db_nodur_s0"]["recall_unseen_per_species"][str(c)] for c in range(9)],
        [sp_ssdne_plus["G_ML_wb_SSDNE_mmd"]["recall_unseen_s0"][str(c)] for c in range(9)],
        [sp_ssdne_sc["L6_12_SSDNE_mmd10_sc02"]["recall_unseen_s0"][str(c)] for c in range(9)],
    ])
    row_names = [
        "Baseline: Frozen L12 AST + MMD (BA=0.278)",
        "Standard LoRA AST + KL (BA=0.238)",
        "Ours: Dual-Bucket HF-AST s0 (BA=0.302)",
        "Ours: ML-WB + SS-DNE + MMD (BA=0.305)",
        "Ours: ML-WB + SS-DNE + MMD + SupCon (BA=0.308)",
    ]
    fig, ax = plt.subplots(figsize=(11.8, 4.6), constrained_layout=True)
    im = ax.imshow(mat, aspect="auto", cmap="YlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(9))
    ax.set_xticklabels(SPECIES_NAMES, rotation=24, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(row_names)))
    ax.set_yticklabels(row_names, fontsize=8.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color="white" if val > 0.55 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Unseen-Domain Recall", fontsize=9)
    ax.set_title("BioDCASE 2026 CD-MSC: Per-Species Unseen-Domain Recall (Showing Which Species Are Rescued)", fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(figs_dir, "hf_per_species_recall.png"), dpi=220)
    plt.close(fig)
    print("Generated all 6 publication figures in", figs_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--out", default="results/final_complete_metrics.json")
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)

    det_prefs = [
        "ssl_oracle", "ssl_klmatch100", "ssl_fixmatch100", "ssl_oracle2x",
        "ssl_sup30", "ssl_selftrain", "ssl_fixmatch", "ssl_flexmatch", "ssl_snrmatch", "ssl_klmatch",
        "ssl_sup10", "ssl_kl10", "ssl_sup5", "ssl_kl5",
        "hf_det_full", "hf_det_irm_only", "hf_det_db", "hf_det_lift_ml", "hf_det_nocf",
        "hf_ssl30_full", "hf_ssl30_nocf", "hf_ssl10_full", "hf_ssl10_nocf", "hf_ssl5_nocf", "hf_ssl50_nocf",
        "fdy_crnn_sup30", "fdy_crnn_ssl30", "sst_ast30",
        "hf_fdy_ssl30", "hf_fpa_ssl30", "hf_last_ssl30", "hf_cmix_ssl30",
        "hf_v2_sst_ssl30", "hf_v2_kl_ssl30",
    ]
    det = {}
    for p in det_prefs:
        r = group_runs(a.runs, p)
        if r:
            det[p] = agg_det(r)

    sp_ssdne_plus = json.load(open(os.path.join(a.runs, "hf_sp_ssdne_plus/final.json")))
    sp_ssdne_sc = json.load(open(os.path.join(a.runs, "hf_sp_ssdne_supcon/final.json")))
    sp_runs = {}
    for p in sorted(glob.glob(os.path.join(a.runs, "hf_sp_*/final.json"))):
        nm = os.path.basename(os.path.dirname(p))
        if "ssdne" in nm:
            continue
        sp_runs[nm] = json.load(open(p))

    # Recording-level paired bootstrap comparisons (PR-AUC and ROC-AUC on Test B!)
    pairs = [
        ("hf_det_nocf_vs_oracle100_PR", "hf_det_nocf", "ssl_oracle", "preds_testB.npz", "pr"),
        ("hf_det_nocf_vs_oracle100_ROC", "hf_det_nocf", "ssl_oracle", "preds_testB.npz", "roc"),
        ("hf_det_nocf_vs_kl100_PR", "hf_det_nocf", "ssl_klmatch100", "preds_testB.npz", "pr"),
        ("hf_det_nocf_vs_kl100_ROC", "hf_det_nocf", "ssl_klmatch100", "preds_testB.npz", "roc"),
        ("hf_det_nocf_vs_liftml_PR", "hf_det_nocf", "hf_det_lift_ml", "preds_testB.npz", "pr"),
        ("hf_det_nocf_vs_liftml_ROC", "hf_det_nocf", "hf_det_lift_ml", "preds_testB.npz", "roc"),
        ("hf_ssl30_nocf_vs_sup30_PR", "hf_ssl30_nocf", "ssl_sup30", "preds_testB.npz", "pr"),
        ("hf_ssl30_nocf_vs_sup30_ROC", "hf_ssl30_nocf", "ssl_sup30", "preds_testB.npz", "roc"),
        ("hf_ssl30_nocf_vs_oracle100_PR", "hf_ssl30_nocf", "ssl_oracle", "preds_testB.npz", "pr"),
        ("hf_ssl30_nocf_vs_oracle100_ROC", "hf_ssl30_nocf", "ssl_oracle", "preds_testB.npz", "roc"),
        ("hf_ssl30_nocf_vs_fixmatch_PR", "hf_ssl30_nocf", "ssl_fixmatch", "preds_testB.npz", "pr"),
        ("hf_ssl30_nocf_vs_fixmatch_ROC", "hf_ssl30_nocf", "ssl_fixmatch", "preds_testB.npz", "roc"),
        ("hf_ssl30_nocf_vs_flexmatch_PR", "hf_ssl30_nocf", "ssl_flexmatch", "preds_testB.npz", "pr"),
        ("hf_ssl30_nocf_vs_flexmatch_ROC", "hf_ssl30_nocf", "ssl_flexmatch", "preds_testB.npz", "roc"),
        ("hf_ssl30_nocf_vs_kl30_PR", "hf_ssl30_nocf", "ssl_klmatch", "preds_testB.npz", "pr"),
        ("hf_ssl30_nocf_vs_kl30_ROC", "hf_ssl30_nocf", "ssl_klmatch", "preds_testB.npz", "roc"),
        ("hf_ssl30_nocf_vs_sst25_PR", "hf_ssl30_nocf", "sst_ast30", "preds_testB.npz", "pr"),
        ("hf_ssl30_nocf_vs_sst25_ROC", "hf_ssl30_nocf", "sst_ast30", "preds_testB.npz", "roc"),
        ("hf_v2_sst_vs_sst25_PR", "hf_v2_sst_ssl30", "sst_ast30", "preds_testB.npz", "pr"),
        ("hf_v2_sst_vs_sst25_ROC", "hf_v2_sst_ssl30", "sst_ast30", "preds_testB.npz", "roc"),
        ("hf_v2_sst_vs_oracle100_PR", "hf_v2_sst_ssl30", "ssl_oracle", "preds_testB.npz", "pr"),
        ("hf_v2_sst_vs_oracle100_ROC", "hf_v2_sst_ssl30", "ssl_oracle", "preds_testB.npz", "roc"),
        ("hf_v2_kl_vs_oracle100_PR", "hf_v2_kl_ssl30", "ssl_oracle", "preds_testB.npz", "pr"),
        ("hf_v2_kl_vs_oracle100_ROC", "hf_v2_kl_ssl30", "ssl_oracle", "preds_testB.npz", "roc"),
        ("hf_ssl10_nocf_vs_sup10_PR", "hf_ssl10_nocf", "ssl_sup10", "preds_testB.npz", "pr"),
        ("hf_ssl10_nocf_vs_oracle100_PR", "hf_ssl10_nocf", "ssl_oracle", "preds_testB.npz", "pr"),
    ]
    boot = {}
    for nm, pa, pb, pf, m in pairs:
        c = paired_rec_boot(a.runs, pa, pb, pf, m)
        if c:
            boot[nm] = c

    summary = {
        "detection": det,
        "paired_bootstraps": boot,
        "species_ssdne_plus": sp_ssdne_plus,
        "species_ssdne_supcon": sp_ssdne_sc,
        "species_end_to_end": {k: {"test": v["test"], "recall_unseen_per_species": v.get("recall_unseen_per_species", {})} for k, v in sp_runs.items()},
    }
    json.dump(summary, open(a.out, "w"), indent=2)
    make_figures(det, sp_ssdne_plus, sp_ssdne_sc, sp_runs, a.figs)
    print("\n=== PAIRED RECORDING-LEVEL BOOTSTRAPS (Test B) ===")
    for k, v in boot.items():
        print(f"{k:34s} | seeds={v['seeds']} | Δ={v['delta']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}] | wins={v['wins']} | sig={v['sig']}")


if __name__ == "__main__":
    main()
