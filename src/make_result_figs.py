"""Turn pilot results into tables (results/summary.md) and figures 08-10."""
import glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.environ.get("MOSQ_ROOT", ".")
L = []
ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"

# CNN baseline
cnn = {}
for f in glob.glob(f"{ROOT}/results/cnn/*.json"):
    d = json.load(open(f)); cnn.setdefault(d["variant"], []).append(d)
L.append("## Detection (HumBugDB official split)\n\n| Model | n seeds | Test A ROC-AUC | Test A PR-AUC | Test B ROC-AUC | Test B PR-AUC |\n|---|---|---|---|---|---|")
L.append("| Published Bayesian CNN, best per test set (Kiskin et al. 2021) | 1 | 0.985 | 0.981 | 0.770 | 0.749 |")
names = {"band": "Log-mel CNN, from scratch (our reproduction of HumBugDB Feature B)"}
for k, v in cnn.items():
    if k not in names: continue
    L.append(f"| {names[k]} | {len(v)} | {ms([x['testA']['roc_auc'] for x in v])} | {ms([x['testA']['pr_auc'] for x in v])} | "
             f"{ms([x['testB']['roc_auc'] for x in v])} | {ms([x['testB']['pr_auc'] for x in v])} |")

p = f"{ROOT}/results/probe_results.json"
if os.path.exists(p):
    d = json.load(open(p))
    for tag, nm in (("clean", "Frozen AST + linear probe (band-limited train audio)"), ("native", "Frozen AST + linear probe, training audio NOT band-limited")):
        k = f"linear_probe_train_{tag}"
        if k in d:
            r = d[k]; L.append(f"| {nm} | 1 | {r['testA']['roc_auc']:.3f} | {r['testA']['pr_auc']:.3f} | {r['testB']['roc_auc']:.3f} | {r['testB']['pr_auc']:.3f} |")
    arms = {"clean": "Frozen AST + MLP head, clean view only", "h0": "Frozen AST + MLP, H0: noise mixing as augmentation",
            "fixed": "Frozen AST + MLP, H0 + consistency (fixed weight)", "snr": "Frozen AST + MLP, H0 + SNR-weighted consistency (ours)"}
    for a, nm in arms.items():
        rs = d.get(f"mlp_{a}")
        if rs:
            L.append(f"| {nm} | {len(rs)} | {ms([r['testA']['roc_auc'] for r in rs])} | {ms([r['testA']['pr_auc'] for r in rs])} | "
                     f"{ms([r['testB']['roc_auc'] for r in rs])} | {ms([r['testB']['pr_auc'] for r in rs])} |")
    # SNR sweep figure
    if d.get("mlp_snr") and "sweep_pr" in d["mlp_snr"][0]:
        keys = [k for k in d["mlp_snr"][0]["sweep_pr"] if k != "clean"]
        keys = sorted(keys, key=float) + ["clean"]
        xs = [float(k) if k != "clean" else 25 for k in keys]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for a, c in (("clean", "#7f8c8d"), ("h0", "#2980b9"), ("fixed", "#e67e22"), ("snr", "#c0392b")):
            rs = d.get(f"mlp_{a}");
            if not rs: continue
            m = np.array([[r["sweep_pr"][k] for k in keys] for r in rs])
            ax.errorbar(xs, m.mean(0), yerr=m.std(0), marker="o", capsize=3, label=arms[a].split(", ", 1)[-1] if ", " in arms[a] else a, color=c)
        ax.set_xticks(xs); ax.set_xticklabels([k if k != "clean" else "clean" for k in keys])
        ax.set_xlabel("in-band SNR of added held-out background (dB)"); ax.set_ylabel("PR-AUC (Test A subset, 400 windows)")
        ax.set_title("Robustness to added background (5 seeds, mean ± sd)"); ax.legend(fontsize=7.5)
        plt.tight_layout(); plt.savefig(f"{ROOT}/figures/08_snr_sweep.png", dpi=150); plt.close()
        L.append("\n### PR-AUC on Test A windows re-mixed with held-out background at fixed in-band SNR (5 seeds)\n")
        L.append("| Arm | " + " | ".join(f"{k} dB" if k != "clean" else "clean" for k in keys) + " |")
        L.append("|---|" + "---|" * len(keys))
        for a in ("clean", "h0", "fixed", "snr"):
            rs = d.get(f"mlp_{a}")
            if rs: L.append(f"| {a} | " + " | ".join(ms([r['sweep_pr'][k] for r in rs]) for k in keys) + " |")

p = f"{ROOT}/results/cdmsc_probe_results.json"
if os.path.exists(p):
    d = json.load(open(p))
    L.append("\n## Species (BioDCASE 2026 CD-MSC development test split)\n\n| Model | n seeds | BA_seen | BA_unseen | DSG |\n|---|---|---|---|---|")
    L.append("| Official MTRCNN baseline (10 seeds, released outputs) | 10 | 0.879 ± 0.010 | 0.185 ± 0.014 | 0.694 ± 0.019 |")
    names = {"linear": "Frozen AST + linear probe", "mlp": "Frozen AST + MLP", "mmd": "Frozen AST + MLP + MMD (Gong et al. recipe)",
             "h0": "Frozen AST + MLP, H0 noise mixing (ESC-50)", "snr": "Frozen AST + MLP, SNR-weighted consistency (ours)",
             "snr_mmd": "Frozen AST + MLP, SNR-weighted consistency + MMD"}
    for a, nm in names.items():
        rs = d.get(a)
        if rs: L.append(f"| {nm} | {len(rs)} | {ms([r['BA_seen'] for r in rs])} | {ms([r['BA_unseen'] for r in rs])} | {ms([r['DSG'] for r in rs])} |")
    sp = ["Ae. aegypti", "Ae. albopictus", "Cx. quinquefasciatus", "An. gambiae", "An. arabiensis", "An. dirus", "Cx. pipiens", "An. minimus", "An. stephensi"]
    fig, ax = plt.subplots(figsize=(10, 3.8)); w = 0.14
    arms_ = [a for a in names if a in d]
    for i, a in enumerate(arms_):
        m = np.array([[r["recall_unseen_per_species"].get(str(k), np.nan) for k in range(9)] for r in d[a]])
        ax.bar(np.arange(9) + (i - len(arms_) / 2) * w, np.nanmean(m, 0), w, label=names[a], yerr=np.nanstd(m, 0), capsize=1.5)
    ax.set_xticks(range(9)); ax.set_xticklabels(sp, rotation=20, fontsize=8); ax.axhline(1 / 9, color="k", ls=":", lw=1)
    ax.set_ylabel("recall on unseen domain"); ax.set_title("Per-species recall on each species' unseen domain (5 seeds); dotted = chance")
    ax.legend(fontsize=6.5, ncol=2); plt.tight_layout(); plt.savefig(f"{ROOT}/figures/09_cdmsc_unseen_recall.png", dpi=150); plt.close()

open(f"{ROOT}/results/summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
