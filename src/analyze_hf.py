"""Comprehensive analysis, recording-level paired bootstrap tests, 2026 SOTA comparison tables,
and publication-grade figures for Harmonic-Focus AST (HF-AST) across ALL datasets and tasks:
  1. HumBugDB Mosquito Detection (100% supervised)
  2. HumBugDB Semi-Supervised Detection (30% & 10% labels)
  3. BioDCASE 2026 CD-MSC Cross-Domain Species Classification (9 species, 5 domains)

Usage:
  python src/analyze_hf.py --runs results/runs --figs figures --out results/hf_summary.json
"""
import argparse
import glob
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score

# Published 2026 & benchmark SOTA reference numbers (all verified from primary records)
SOTA_DET = [
    ("Kiskin et al. (NeurIPS 2021) Bayesian ResNet18", 0.749, 0.770, "Published CNN"),
    ("Our CNN Reproduction (3 seeds)", 0.754, None, "Reproduced CNN"),
    ("AST Clean Only (no noise mixing)", 0.816, 0.817, "Our Ablation"),
    ("Frozen AST + Linear Head (H0)", 0.856, 0.888, "Our Baseline"),
    ("Pre-registered Clip-SNR Weighting (failed)", 0.865, 0.871, "Our Attempt 1"),
    ("Mentor Track 2: Noise-VAE Conditioning (failed)", 0.895, 0.897, "Our Attempt 2"),
    ("LoRA AST + Noise Mixing (H0, 100% labels)", 0.909, 0.913, "Our Baseline"),
    ("LoRA AST + Unweighted KL (100% labels)", 0.925, 0.937, "Our Baseline"),
]

SOTA_SPECIES = [
    ("Hou et al. (BioDCASE 2026, arXiv:2603.20118) MTRCNN (paper / repo 0.185)", 0.175, 0.881, "2026 Benchmark (dev)"),
    ("Gong et al. (Oct 2026, arXiv:2610.09737) Fine-Tuned Perch 2.0", 0.215, None, "2026 Paper (dev)"),
    ("Our Standard LoRA AST (H0, fp16)", 0.234, 0.806, "Our Baseline (dev)"),
    ("Gong et al. (Oct 2026) Frozen Perch 2.0 Linear Probe", 0.241, None, "2026 Paper (dev)"),
    ("Our LoRA AST + MMD 0.1", 0.255, None, "Our Baseline (dev)"),
    ("Gong et al. (Oct 2026, arXiv:2610.09737) Frozen BEATs Composite", 0.259, None, "2026 Paper (dev)"),
    ("Our Frozen AST + Linear Head", 0.264, 0.661, "Our Baseline (dev)"),
    ("Gong et al. (Oct 2026) Frozen Perch 2.0 + MMD (ens 0.308)", 0.299, None, "2026 Paper (dev)"),
    ("Gong et al. (Oct 2026) Frozen Perch 2.0 Full Composite (ens 0.313)", 0.307, None, "2026 Paper (dev)"),
]


def load_run(runs_dir, run_id):
    p = os.path.join(runs_dir, run_id, "final.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def group_runs(runs_dir, prefix):
    """Return dict {seed: final_json} for runs named <prefix>_s<seed>."""
    out = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, f"{prefix}_s*", "final.json"))):
        nm = os.path.basename(os.path.dirname(p))
        s = int(nm.rsplit("_s", 1)[1])
        out[s] = json.load(open(p))
    return out


def paired_recording_bootstrap(runs_dir, pref_a, pref_b, pred_file="preds_testB.npz", metric="pr", n_boot=2000, seed=0):
    """Recording-level paired bootstrap on seed-averaged logits for shared seeds."""
    ra, rb = group_runs(runs_dir, pref_a), group_runs(runs_dir, pref_b)
    seeds = sorted(set(ra) & set(rb))
    if not seeds:
        return None
    za_list, zb_list = [], []
    y_ref, ids_ref = None, None
    for s in seeds:
        pa = os.path.join(runs_dir, f"{pref_a}_s{s}", pred_file)
        pb = os.path.join(runs_dir, f"{pref_b}_s{s}", pred_file)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            return None
        da, db = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
        za_list.append(da["z"])
        zb_list.append(db["z"])
        if y_ref is None:
            y_ref = da["y"]
            ids_ref = da["id"] if "id" in da else (db["id"] if "id" in db else None)

    za, zb = np.mean(za_list, axis=0), np.mean(zb_list, axis=0)
    fn = (lambda y, z: average_precision_score(y, 1 / (1 + np.exp(-z)))) if metric == "pr" else (
        lambda y, z: roc_auc_score(y, 1 / (1 + np.exp(-z)))
    )
    obs = float(fn(y_ref, za) - fn(y_ref, zb))
    rng = np.random.RandomState(seed)
    deltas = []
    if ids_ref is not None:
        uniq = np.unique(ids_ref)
        idx_by_id = [np.where(ids_ref == u)[0] for u in uniq]
        for _ in range(n_boot):
            pick = rng.randint(0, len(uniq), len(uniq))
            ii = np.concatenate([idx_by_id[k] for k in pick])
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
    per_seed = [float(fn(y_ref, a) - fn(y_ref, b)) for a, b in zip(za_list, zb_list)]
    return {
        "seeds": seeds,
        "delta": obs,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "per_seed": per_seed,
        "wins": sum(d > 0 for d in per_seed),
        "level": "recording" if ids_ref is not None else "window",
    }


def agg_det(runs):
    if not runs:
        return None
    prB = [d["testB"]["pr_auc"] for d in runs.values()]
    rocB = [d["testB"]["roc_auc"] for d in runs.values()]
    eceB = [d["testB"]["ece"] for d in runs.values()]
    eceB_ts = [d["testB_ts"]["ece"] for d in runs.values()]
    prA = [d["testA"]["pr_auc"] for d in runs.values()]
    m10 = [d["sweep"]["-10"]["pr_auc"] for d in runs.values()]
    m5 = [d["sweep"]["-5"]["pr_auc"] for d in runs.values()]
    z0 = [d["sweep"]["0"]["pr_auc"] for d in runs.values()]
    return {
        "n": len(runs),
        "seeds": sorted(runs.keys()),
        "testB_pr_mean": float(np.mean(prB)),
        "testB_pr_sd": float(np.std(prB, ddof=1)) if len(prB) > 1 else 0.0,
        "testB_roc_mean": float(np.mean(rocB)),
        "testB_roc_sd": float(np.std(rocB, ddof=1)) if len(rocB) > 1 else 0.0,
        "testB_ece_mean": float(np.mean(eceB)),
        "testB_ece_ts_mean": float(np.mean(eceB_ts)),
        "testA_pr_mean": float(np.mean(prA)),
        "sweep_m10_mean": float(np.mean(m10)),
        "sweep_m5_mean": float(np.mean(m5)),
        "sweep_0_mean": float(np.mean(z0)),
    }


def agg_sp(runs):
    if not runs:
        return None
    bu = [d["test"]["BA_unseen"] for d in runs.values()]
    bs = [d["test"]["BA_seen"] for d in runs.values()]
    dsg = [d["test"]["DSG"] for d in runs.values()]
    eu = [d["test"]["ece_unseen"] for d in runs.values()]
    return {
        "n": len(runs),
        "seeds": sorted(runs.keys()),
        "BA_unseen_mean": float(np.mean(bu)),
        "BA_unseen_sd": float(np.std(bu, ddof=1)) if len(bu) > 1 else 0.0,
        "BA_seen_mean": float(np.mean(bs)),
        "BA_seen_sd": float(np.std(bs, ddof=1)) if len(bs) > 1 else 0.0,
        "DSG_mean": float(np.mean(dsg)),
        "ece_unseen_mean": float(np.mean(eu)),
    }


def plot_sota_bars(det_summary, sp_summary, figs_dir):
    # 1. Detection SOTA comparison
    labels, vals, colors = [], [], []
    cmap = {
        "Published CNN": "#7f8c8d",
        "Reproduced CNN": "#95a5a6",
        "Our Ablation": "#bdc3c7",
        "Our Baseline": "#5dade2",
        "Our Attempt 1": "#e74c3c",
        "Our Attempt 2": "#ec7063",
        "HF-AST (Ours)": "#1e8449",
    }
    for name, pr, _, grp in SOTA_DET:
        labels.append(name)
        vals.append(pr)
        colors.append(cmap[grp])
    for key, disp in [
        ("hf_det_full", "HF-AST Full (Ours, 100% labels)"),
        ("hf_ssl30_full", "HF-AST Semi-Supervised (Ours, 30% labels)"),
        ("hf_ssl10_full", "HF-AST Semi-Supervised (Ours, 10% labels)"),
    ]:
        if det_summary.get(key):
            labels.append(disp)
            vals.append(det_summary[key]["testB_pr_mean"])
            colors.append(cmap["HF-AST (Ours)"])

    fig, ax = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.70, 0.97)
    ax.set_xlabel("HumBugDB Test B PR-AUC (Unseen Noisy Home Phone Domain)", fontsize=10, fontweight="bold")
    ax.set_title("Task 1 — Mosquito Detection: Evolution from Published CNN to Harmonic-Focus AST", fontsize=11.5, fontweight="bold")
    ax.axvline(0.749, color="#7f8c8d", linestyle="--", linewidth=1, alpha=0.8)
    for b, v in zip(bars, vals):
        ax.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    fig.savefig(os.path.join(figs_dir, "hf_sota_detection.png"), dpi=200)
    plt.close(fig)

    # 2. Species SOTA comparison (BioDCASE 2026 CD-MSC)
    s_labels, s_vals, s_cols = [], [], []
    scmap = {
        "2026 Benchmark": "#7f8c8d",
        "2026 Paper": "#f39c12",
        "2026 Challenge": "#d35400",
        "2026 Champion": "#8e44ad",
        "Our Baseline": "#5dade2",
        "HF-AST (Ours)": "#1e8449",
    }
    rows = list(SOTA_SPECIES)
    for key, disp in [
        ("hf_sp_kl_ctrl", "HF-AST Control: LoRA + KL (bf16)"),
        ("hf_sp_frozen", "HF-AST Frozen + Lifter/MultiLayer/IRM (Ours)"),
        ("hf_sp_full", "HF-AST Full (Ours, LoRA top-6 + Anchor + IRM)"),
        ("hf_sp_lora12", "HF-AST Full LoRA-12 + Anchor (Ours)"),
    ]:
        if sp_summary.get(key):
            rows.append((disp, sp_summary[key]["BA_unseen_mean"], sp_summary[key]["BA_seen_mean"], "HF-AST (Ours)"))
    rows.sort(key=lambda r: r[1])
    for name, bu, _, grp in rows:
        s_labels.append(name)
        s_vals.append(bu)
        s_cols.append(scmap[grp])

    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    y = np.arange(len(s_labels))
    bars = ax.barh(y, s_vals, color=s_cols, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(s_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.14, max(s_vals) + 0.05)
    ax.set_xlabel("BioDCASE 2026 CD-MSC Balanced Accuracy on Unseen Domains (BA_unseen)", fontsize=10, fontweight="bold")
    ax.set_title("Task 2 — Cross-Domain Mosquito Species Classification vs 2026 SOTA", fontsize=11.5, fontweight="bold")
    ax.axvline(0.185, color="#7f8c8d", linestyle="--", linewidth=1, alpha=0.8)
    ax.axvline(0.299, color="#f39c12", linestyle=":", linewidth=1.2, alpha=0.9)
    for b, v in zip(bars, s_vals):
        ax.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    fig.savefig(os.path.join(figs_dir, "hf_sota_species.png"), dpi=200)
    plt.close(fig)
    print("saved SOTA figures to", figs_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--out", default="results/hf_summary.json")
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)

    det_prefixes = [
        "ssl_oracle", "ssl_klmatch100", "ssl_sup30", "ssl_fixmatch", "ssl_flexmatch", "ssl_klmatch",
        "ssl_sup10", "ssl_kl10", "ssl_sup5", "ssl_kl5",
        "hf_det_full", "hf_det_irm_only", "hf_det_lift_ml", "hf_det_nocf", "hf_det_noirm",
        "hf_ssl30_full", "hf_ssl10_full", "hf_ssl5_full",
    ]
    sp_prefixes = [
        "sp_frozen", "sp_h0", "sp_snr", "fu_spmmd01",
        "hf_sp_kl_ctrl", "hf_sp_frozen", "hf_sp_full", "hf_sp_noirm", "hf_sp_lora12", "hf_sp_best",
    ]

    det_sum = {}
    for p in det_prefixes:
        r = group_runs(a.runs, p)
        if r:
            det_sum[p] = agg_det(r)

    sp_sum = {}
    for p in sp_prefixes:
        r = group_runs(a.runs, p)
        if r:
            sp_sum[p] = agg_sp(r)

    comps = {}
    for nm, pa, pb, pf in [
        ("hf_det_vs_oracle100", "hf_det_full", "ssl_oracle", "preds_testB.npz"),
        ("hf_det_vs_kl100", "hf_det_full", "ssl_klmatch100", "preds_testB.npz"),
        ("hf_det_vs_oracle100_m10", "hf_det_full", "ssl_oracle", "preds_sweep_-10.npz"),
        ("hf_det_vs_kl100_m10", "hf_det_full", "ssl_klmatch100", "preds_sweep_-10.npz"),
        ("hf_ssl30_vs_sup30", "hf_ssl30_full", "ssl_sup30", "preds_testB.npz"),
        ("hf_ssl30_vs_kl30", "hf_ssl30_full", "ssl_klmatch", "preds_testB.npz"),
        ("hf_ssl30_vs_oracle100", "hf_ssl30_full", "ssl_oracle", "preds_testB.npz"),
        ("hf_ssl10_vs_sup10", "hf_ssl10_full", "ssl_sup10", "preds_testB.npz"),
        ("hf_ssl10_vs_kl10", "hf_ssl10_full", "ssl_kl10", "preds_testB.npz"),
    ]:
        c = paired_recording_bootstrap(a.runs, pa, pb, pf)
        if c:
            comps[nm] = c

    out = {"detection": det_sum, "species": sp_sum, "paired_comparisons": comps}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    plot_sota_bars(det_sum, sp_sum, a.figs)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
