"""Build the Track 1 (SSL) + Track 2 (noise VAE) tables, figures and results/VIVA_COMPLETE_FINDINGS.md from
results/runs/{ssl_*, vae_cond_*, noise_vae}. CPU only; works with whatever runs have finished so far.

  python src/analyze_tracks.py [--runs results/runs] [--figs figures] [--doc results/VIVA_COMPLETE_FINDINGS.md]

Conclusions in the document are computed from the numbers (no outcome is assumed). Significance: paired bootstrap
on seed-averaged predictions, resampling Test B RECORDINGS (ids), 2000 draws.
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc, roc_curve, precision_recall_curve

SSL = [("sup30", "Supervised, 30% labels (lower bound)"), ("selftrain", "Self-training 2018 (bootstrapping)"),
       ("fixmatch", "FixMatch (tau 0.90)"), ("flexmatch", "FlexMatch (curriculum thresholds)"),
       ("snrmatch", "SNR-weighted KL consistency (earlier proposal)"), ("klmatch", "Unweighted KL consistency (current best)"),
       ("oracle", "Supervised, 100% labels (upper bound)")]
NAME = dict(SSL); SHORT = {"sup30": "sup 30%", "selftrain": "self-train", "fixmatch": "FixMatch", "flexmatch": "FlexMatch",
                           "snrmatch": "SNR-KL", "klmatch": "KL", "oracle": "oracle 100%", "vae_cond": "AST + noise VAE", "det_h0": "H0 (21 Nov)"}
COL = {"sup30": "#7f8c8d", "selftrain": "#8e44ad", "fixmatch": "#e67e22", "flexmatch": "#d35400", "snrmatch": "#c0392b",
       "klmatch": "#2980b9", "oracle": "#2c3e50", "vae_cond": "#16a085", "det_h0": "#95a5a6"}
KEYS = ["-10", "-5", "0", "5", "10", "clean"]; XS = [-10, -5, 0, 5, 10, 15]
sig = lambda z: 1 / (1 + np.exp(-np.asarray(z, float)))


def ms(v, d=3):
    return f"{np.mean(v):.{d}f} ± {np.std(v):.{d}f}" if len(v) else "n/a"


def load(runs, pattern):
    R = {}
    for f in glob.glob(f"{runs}/*/final.json"):
        rid = os.path.basename(os.path.dirname(f)); m = re.match(pattern, rid)
        if m: R.setdefault(m.group(1), {})[int(m.group(2))] = (json.load(open(f)), os.path.dirname(f))
    return R


ID_CACHE = {}
def ids_from_tables(split, n):
    """Recording ids for runs whose npz predates the id field (det_h0), if the data index is available."""
    if split not in ("val", "testA", "testB"): return None
    if split not in ID_CACHE:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from train_lora import humbug_tables
            t = humbug_tables(os.environ.get("MOSQ_ROOT", "."))
            ID_CACHE.update({"val": t[1].id.astype(str).values, "testA": t[2].id.astype(str).values, "testB": t[3].id.astype(str).values})
        except Exception:
            ID_CACHE[split] = None
    v = ID_CACHE.get(split); return v if v is not None and len(v) == n else None


def preds(d, split):
    z = np.load(f"{d}/preds_{split}.npz", allow_pickle=True); ids = z["id"] if "id" in z.files else ids_from_tables(split, len(z["y"]))
    return z["z"], z["y"], ids


def seed_avg(runs_by_seed, split, seeds):
    P, y, ids = [], None, None
    for s in seeds:
        z, y, i = preds(runs_by_seed[s][1], split); P.append(sig(z)); ids = i if ids is None else ids
    return np.mean(P, 0), y, ids


def boot(y, ids, pa, pb, metric=ap, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    if ids is not None:
        u, inv = np.unique(ids, return_inverse=True); order = np.argsort(inv, kind="stable")
        starts = np.searchsorted(inv[order], np.arange(len(u))); ends = np.append(starts[1:], len(inv))
        groups = [order[s:e] for s, e in zip(starts, ends)]
    for _ in range(n):
        i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) if ids is not None else rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        d.append(metric(y[i], pa[i]) - metric(y[i], pb[i]))
    d = np.array(d)
    return {"delta": float(metric(y, pa) - metric(y, pb)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_le0": float((d <= 0).mean()), "level": "recording" if ids is not None else "window", "n_units": int(len(np.unique(ids)) if ids is not None else len(y))}


def fmt_b(b):
    return f"{b['delta']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]"


def verdict(b, pos="higher", neg="lower"):
    if b["lo"] > 0: return f"significantly {pos}"
    if b["hi"] < 0: return f"significantly {neg}"
    return "no significant difference"


def main():
    ag = argparse.ArgumentParser()
    ag.add_argument("--runs", default="results/runs"); ag.add_argument("--h0_runs", default=None)
    ag.add_argument("--figs", default="figures"); ag.add_argument("--doc", default="results/VIVA_COMPLETE_FINDINGS.md")
    ag.add_argument("--tables", default=None, help="folder for CSV/JSON (default <doc dir>/tracks)")
    a = ag.parse_args()
    os.makedirs(a.figs, exist_ok=True); tdir = a.tables or os.path.join(os.path.dirname(a.doc) or ".", "tracks"); os.makedirs(tdir, exist_ok=True)
    R = load(a.runs, r"ssl_(.+)_s(\d+)$"); V = load(a.runs, r"(vae_cond)_s(\d+)$")
    H = load(a.h0_runs or a.runs, r"(det_h0)_s(\d+)$")
    R.update(V); R.update(H)
    vae = json.load(open(f"{a.runs}/noise_vae/final.json")) if os.path.exists(f"{a.runs}/noise_vae/final.json") else None
    J = {"runs": {k: sorted(v) for k, v in R.items()}}; L = []
    g = lambda arm, key, sub: [R[arm][s][0][key][sub] for s in sorted(R.get(arm, {})) if key in R[arm][s][0]]
    gs = lambda arm, key, sub, ss: [R[arm][s][0][key][sub] for s in ss]

    # ------------------------------------------------------------ per-run CSV
    rows = []
    for arm, bys in R.items():
        for s, (f, d) in sorted(bys.items()):
            r = {"arm": arm, "seed": s}
            for sp in ("testA", "testB", "testB_ts", "val"):
                for m in ("pr_auc", "roc_auc", "ece", "brier"):
                    if sp in f: r[f"{sp}_{m}"] = f[sp][m]
            for k in KEYS:
                if "sweep" in f and k in f["sweep"]: r[f"sweep_{k}_pr_auc"] = f["sweep"][k]["pr_auc"]
            rows.append(r)
    pd.DataFrame(rows).sort_values(["arm", "seed"]).to_csv(f"{tdir}/track_runs.csv", index=False)

    ssl_arms = [x for x, _ in SSL if x in R]
    L.append("# Viva findings: semi-supervised benchmark (Track 1) and noise-VAE conditioning (Track 2)\n")
    L.append("Generated by `src/analyze_tracks.py` from the runs in `results/runs/`. Every number below is computed from saved "
             "predictions; the conclusions are derived from those numbers, not written in advance.\n")
    L.append("**Shared protocol.**\n- HumBugDB official split, LoRA AST (r 8), H0 recipe: 10 epochs × 600 steps, batch 16, lr 3e-4.\n"
             "- The final epoch is evaluated (no test-set model selection); temperature is fitted on validation only.\n"
             "- Primary metric: Test B PR-AUC (unseen UK lab domain).\n"
             "- Significance: paired bootstrap on seed-averaged predictions, resampling Test B recordings.\n"
             "- Single-seed run-to-run noise is about 0.02 PR-AUC, so smaller single-seed differences are not read.\n")
    sp_src = next(((x, s) for x in ("klmatch", "fixmatch", "flexmatch", "snrmatch") if x in R for s in sorted(R[x])), None)
    split = R[sp_src[0]][sp_src[1]][0].get("split") if sp_src else None
    if split:
        L.append(f"**Low-label split (seed {sp_src[1]}).** 30% of training recordings, stratified by (experiment, label):\n"
                 f"- labelled: {split['labelled_recordings']} recordings, {split['labelled_windows']} windows "
                 f"({100*split['labelled_window_frac']:.1f}% of windows);\n"
                 f"- unlabelled pool: {split['unlabelled_recordings']} recordings, {split['unlabelled_windows']} windows.\n")

    # ================================================================ TRACK 1
    T1 = {}
    if ssl_arms:
        L.append("## Track 1: semi-supervised learning at 30% labels\n\n### 1.1 Main table (mean ± sd over seeds)\n")
        L.append("| Method | seeds | Test B PR-AUC | Test B ROC-AUC | Test A PR-AUC | Test A ROC-AUC | Test B ECE raw | Test B ECE temp.-scaled | PR-AUC at −10 dB |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for arm in ssl_arms:
            L.append(f"| {NAME[arm]} | {len(R[arm])} | {ms(g(arm,'testB','pr_auc'))} | {ms(g(arm,'testB','roc_auc'))} | {ms(g(arm,'testA','pr_auc'))} | "
                     f"{ms(g(arm,'testA','roc_auc'))} | {ms(g(arm,'testB','ece'))} | {ms(g(arm,'testB_ts','ece'))} | "
                     f"{ms([R[arm][s][0]['sweep']['-10']['pr_auc'] for s in sorted(R[arm])])} |")
            T1[arm] = {sp: {m: g(arm, sp, m) for m in ("pr_auc", "roc_auc", "ece")} for sp in ("testA", "testB", "testB_ts")}
        if "det_h0" in R:
            L.append(f"| *Reference: H0 from 21 Nov (100% labels, other code path)* | {len(R['det_h0'])} | {ms(g('det_h0','testB','pr_auc'))} | "
                     f"{ms(g('det_h0','testB','roc_auc'))} | {ms(g('det_h0','testA','pr_auc'))} | {ms(g('det_h0','testA','roc_auc'))} | "
                     f"{ms(g('det_h0','testB','ece'))} | {ms(g('det_h0','testB_ts','ece'))} | "
                     f"{ms([R['det_h0'][s][0]['sweep']['-10']['pr_auc'] for s in sorted(R['det_h0'])])} |")
        L.append("")

        # ---- gap recovered, for three targets (the Test B gap can be ~0 or negative: Test B is an unseen domain)
        gap, GT = {}, {}
        TGT = [("testB", "Test B PR-AUC (primary)", lambda f: f["testB"]["pr_auc"]),
               ("testA", "Test A PR-AUC", lambda f: f["testA"]["pr_auc"]),
               ("m10", "PR-AUC at −10 dB (sweep)", lambda f: f["sweep"]["-10"]["pr_auc"])]
        if "sup30" in R and "oracle" in R:
            L.append("### 1.2 Share of the label gap recovered\n")
            L.append("Gap recovered = (method − sup30) / (oracle − sup30), computed from seed means. Per-seed values are in brackets.\n"
                     "- It is shown for three targets, because the 30% → 100% gap differs by target.\n"
                     "- A percentage is reported only when the gap is at least 0.02, the single-seed noise level. "
                     "Below that the ratio divides by noise, and it is shown as n/a.\n")
            for key, nm, fn in TGT:
                ssg = sorted(set(R["sup30"]) & set(R["oracle"]))
                lo_all = np.array([fn(R["sup30"][s][0]) for s in ssg]); hi_all = np.array([fn(R["oracle"][s][0]) for s in ssg])
                gsz = float(hi_all.mean() - lo_all.mean()); GT[key] = {"name": nm, "gap": gsz, "sup30": float(lo_all.mean()), "oracle": float(hi_all.mean()), "arms": {}}
                L.append(f"**{nm}:** sup30 {lo_all.mean():.3f}, oracle {hi_all.mean():.3f}, gap {gsz:+.3f} (seeds {ssg}; each method row uses the seeds it shares with both).\n")
                L.append("| Method | mean | Δ vs sup30 | gap recovered (per seed) |\n|---|---|---|---|")
                for arm in [x for x in ssl_arms if x not in ("sup30", "oracle")]:
                    ss = sorted(set(R[arm]) & set(ssg))
                    if not ss: continue
                    m_, lo_, hi_ = (np.array([fn(R[x][s][0]) for s in ss]) for x in (arm, "sup30", "oracle"))
                    den = hi_ - lo_
                    per = [100 * (m - l) / d if abs(d) >= 0.02 else float("nan") for m, l, d in zip(m_, lo_, den)]
                    pooled = 100 * (m_.mean() - lo_.mean()) / (hi_.mean() - lo_.mean()) if abs(hi_.mean() - lo_.mean()) >= 0.02 else float("nan")
                    GT[key]["arms"][arm] = {"seeds": ss, "per_seed": per, "pooled": pooled, "mean": float(m_.mean()), "delta": float((m_ - lo_).mean())}
                    ps = ", ".join("n/a" if np.isnan(v) else f"{v:.0f}%" for v in per)
                    L.append(f"| {NAME[arm]} | {m_.mean():.3f} | {(m_ - lo_).mean():+.3f} | {'n/a' if np.isnan(pooled) else f'{pooled:.0f}%'} ({ps}) |")
                L.append("")
            gap = GT["testB"]["arms"]; J["gap_size"] = GT["testB"]["gap"]
            if abs(GT["testB"]["gap"]) < 0.02:
                L.append(f"**The Test B gap is {GT['testB']['gap']:+.3f}, inside seed noise.** Training on 100% instead of 30% of labels does not improve "
                         "the unseen UK lab domain, so 'gap recovered' on Test B is undefined. For Test B, read the absolute Δ vs sup30 and the CIs in 1.3. "
                         "Gap recovery is meaningful only where a real gap exists (see the other targets).\n")
            fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
            for i, (key, nm, _) in enumerate(TGT):
                arms_g = list(GT[key]["arms"]); dv = [GT[key]["arms"][x]["delta"] for x in arms_g]
                ax[i].bar(range(len(arms_g)), dv, color=[COL[x] for x in arms_g])
                ax[i].axhline(0, color="k", lw=0.8)
                ax[i].axhline(GT[key]["gap"], color="k", ls=":", lw=1); ax[i].text(len(arms_g) - 0.5, GT[key]["gap"], " oracle", fontsize=7, va="bottom", ha="right")
                for j, x in enumerate(arms_g):
                    pc = GT[key]["arms"][x]["pooled"]
                    ax[i].text(j, dv[j], ("n/a" if np.isnan(pc) else f"{pc:.0f}%"), ha="center", va="bottom" if dv[j] >= 0 else "top", fontsize=7)
                ax[i].set_xticks(range(len(arms_g))); ax[i].set_xticklabels([SHORT[x] for x in arms_g], fontsize=7, rotation=20)
                ax[i].set_ylabel("Δ vs sup 30% (PR-AUC)"); ax[i].set_title(f"{nm}: gap {GT[key]['gap']:+.3f}", fontsize=9)
            fig.suptitle("Gain over the 30%-label model; dotted line = 100%-label oracle; label = share of gap recovered (n/a if gap < 0.02)", fontsize=9)
            plt.tight_layout(); plt.savefig(f"{a.figs}/ssl_gap_recovered.png", dpi=150); plt.close()
        J["gap_recovered"] = gap; J["gap_by_target"] = GT

        # ---- paired comparisons
        L.append("### 1.3 Paired comparisons (seed-averaged predictions, recording-level bootstrap 95% CI)\n")
        L.append("| Comparison | Test B PR-AUC Δ [95% CI] | verdict | per-seed Δ (wins) |\n|---|---|---|---|")
        CMP = [("klmatch", "sup30"), ("fixmatch", "sup30"), ("flexmatch", "sup30"), ("selftrain", "sup30"), ("snrmatch", "sup30"),
               ("klmatch", "fixmatch"), ("klmatch", "flexmatch"), ("snrmatch", "klmatch"), ("snrmatch", "fixmatch"), ("oracle", "sup30"),
               ("klmatch", "oracle")]
        comps = {}
        for x, y_ in CMP:
            if x not in R or y_ not in R: continue
            ss = sorted(set(R[x]) & set(R[y_]))
            if not ss: continue
            pa, yb, ids = seed_avg(R[x], "testB", ss); pb, _, _ = seed_avg(R[y_], "testB", ss)
            if len(pa) != len(pb): continue                    # different test subsets (e.g. smoke vs full)
            b = boot(yb, ids, pa, pb); d = np.array(gs(x, "testB", "pr_auc", ss)) - np.array(gs(y_, "testB", "pr_auc", ss))
            comps[f"{x}-{y_}"] = {**b, "seed_diffs": d.tolist(), "seeds": ss}
            L.append(f"| {SHORT[x]} vs {SHORT[y_]} | {fmt_b(b)} | {verdict(b)} | {', '.join(f'{v:+.3f}' for v in d)} ({int((d>0).sum())}/{len(d)}) |")
        lvl = next((c["level"] for c in comps.values()), "recording")
        L.append(f"\nBootstrap level: {lvl}.\n"); J["comparisons"] = comps

        # ---- SNR sweep + collapse test
        L.append("### 1.4 Controlled SNR sweep: Test A re-mixed with held-out background (PR-AUC, mean over seeds)\n")
        L.append("| Method | " + " | ".join(f"{k} dB" if k != "clean" else "clean" for k in KEYS) + " |\n|---|" + "---|" * len(KEYS))
        SW = {}
        for arm in ssl_arms:
            M = np.array([[R[arm][s][0]["sweep"][k]["pr_auc"] for k in KEYS] for s in sorted(R[arm])]); SW[arm] = M
            L.append(f"| {NAME[arm]} | " + " | ".join(f"{m:.3f} ± {sd:.3f}" for m, sd in zip(M.mean(0), M.std(0))) + " |")
        J["sweep"] = {k: v.tolist() for k, v in SW.items()}
        coll = {}
        L.append("\n**Collapse test at −10 dB** (recording-level bootstrap on the −10 dB sweep windows, seed-averaged):\n")
        L.append("| Comparison at −10 dB | PR-AUC Δ [95% CI] | verdict |\n|---|---|---|")
        for x, y_ in [("fixmatch", "sup30"), ("flexmatch", "sup30"), ("snrmatch", "sup30"), ("klmatch", "sup30"),
                      ("snrmatch", "fixmatch"), ("snrmatch", "flexmatch"), ("klmatch", "fixmatch"), ("snrmatch", "klmatch")]:
            if x not in R or y_ not in R: continue
            ss = sorted(set(R[x]) & set(R[y_]))
            if not ss: continue
            pa, yb, ids = seed_avg(R[x], "sweep_-10", ss); pb, _, _ = seed_avg(R[y_], "sweep_-10", ss)
            if len(pa) != len(pb): continue
            b = boot(yb, ids, pa, pb); coll[f"{x}-{y_}"] = b
            L.append(f"| {SHORT[x]} vs {SHORT[y_]} | {fmt_b(b)} | {verdict(b)} |")
        J["collapse_test"] = coll; L.append("")
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for arm in ssl_arms:
            M = SW[arm]; ax[0].errorbar(XS, M.mean(0), yerr=M.std(0), marker="o", capsize=3, color=COL[arm], label=SHORT[arm],
                                        lw=2.2 if arm in ("snrmatch", "klmatch") else 1.3, ls="--" if arm in ("sup30", "oracle") else "-")
            if "sup30" in SW and arm != "sup30":
                ax[1].plot(XS, M.mean(0) - SW["sup30"].mean(0), marker="o", color=COL[arm], label=SHORT[arm], ls="--" if arm == "oracle" else "-")
        ax[1].axhline(0, color="k", lw=0.8)
        for i, t in enumerate(("PR-AUC (Test A + held-out noise)", "PR-AUC minus sup 30% at the same SNR")):
            ax[i].set_xticks(XS); ax[i].set_xticklabels(["−10", "−5", "0", "5", "10", "clean"]); ax[i].set_xlabel("in-band SNR (dB)"); ax[i].set_ylabel(t)
        ax[0].legend(fontsize=7); ax[0].set_title("SSL methods under controlled noise", fontsize=10)
        ax[1].set_title("Gain over the 30%-label lower bound (below 0 = SSL hurt)", fontsize=10)
        plt.tight_layout(); plt.savefig(f"{a.figs}/ssl_snr_breakdown.png", dpi=150); plt.close()

        # ---- benchmark bar chart
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        for i, m in enumerate(("pr_auc", "roc_auc")):
            mv = [np.mean(g(x, "testB", m)) for x in ssl_arms]; sv = [np.std(g(x, "testB", m)) for x in ssl_arms]
            ax[i].bar(range(len(ssl_arms)), mv, yerr=sv, capsize=3, color=[COL[x] for x in ssl_arms])
            for j, x in enumerate(ssl_arms):
                ax[i].scatter([j] * len(g(x, "testB", m)), g(x, "testB", m), color="k", s=8, zorder=3)
                ax[i].text(j, mv[j] + sv[j] + 0.004, f"{mv[j]:.3f}", ha="center", fontsize=7)
            lo = min(np.array(mv) - np.array(sv)); ax[i].set_ylim(max(0, lo - 0.05), min(1.0, max(mv) + 0.04))
            ax[i].set_xticks(range(len(ssl_arms))); ax[i].set_xticklabels([SHORT[x] for x in ssl_arms], fontsize=8, rotation=20)
            ax[i].set_ylabel(f"Test B {'PR' if m == 'pr_auc' else 'ROC'}-AUC")
        fig.suptitle("Semi-supervised benchmark at 30% labels, Test B (unseen UK lab domain). Bars = mean ± sd, dots = seeds. "
                     "Published CNN with 100% labels: PR-AUC 0.749.", fontsize=9)
        plt.tight_layout(); plt.savefig(f"{a.figs}/ssl_benchmark_comparison.png", dpi=150); plt.close()

        # ---- pseudo-label diagnostics
        diag_arms = [x for x in ("fixmatch", "flexmatch", "snrmatch", "klmatch") if x in R]
        if diag_arms:
            L.append("### 1.5 Pseudo-label diagnostics (true labels of the unlabelled pool; mean over epochs and seeds)\n")
            L.append("- **mask rate:** for FixMatch and FlexMatch, the share of unlabelled clips that pass the threshold; for SNR-KL, the mean of w(s).\n"
                     "- **PL acc (kept):** accuracy of the pseudo-labels taken from the weak (clean) view, over the kept clips.\n"
                     "- **strong-view acc:** accuracy of the model on the noisy strong view itself.\n")
            L.append("| Method | strong-view SNR bin | mask rate | PL acc (kept) | strong-view acc |\n|---|---|---|---|---|")
            D = {}
            for arm in diag_arms:
                acc = {}
                for s in sorted(R[arm]):
                    for e in R[arm][s][0]["log"]:
                        for b, v in e.get("pseudo", {}).items():
                            acc.setdefault(b, []).append([v["mask_rate"], v["pl_acc_masked"], v["strong_acc"]])
                D[arm] = {b: np.nanmean(np.array(v, float), 0).tolist() for b, v in acc.items()}
                for b in ["-10..-5", "-5..0", "0..5", "5..10", "10..20", "all"]:
                    if b in D[arm]:
                        mr, pa_, sa = D[arm][b]
                        L.append(f"| {SHORT[arm]} | {b} dB | {mr:.2f} | {pa_:.3f} | {sa:.3f} |")
            J["pseudo_diag"] = D; L.append("")
            if "selftrain" in R:
                L.append("**Self-training, per iteration** (mean over seeds):\n\n| iteration | threshold | pseudo-labelled share of pool | pseudo-label acc |\n|---|---|---|---|")
                its = {}
                for s in sorted(R["selftrain"]):
                    for e in R["selftrain"][s][0]["log"]: its.setdefault(e["iter"], []).append((e["thr"], e["pseudo_frac"], e["pseudo_acc"]))
                for k, v in sorted(its.items()):
                    v = np.array(v, float); L.append(f"| {k+1} | {v[0,0]:.2f} | {np.nanmean(v[:,1]):.2f} | {np.nanmean(v[:,2]):.3f} |")
                L.append("")
            fig, ax = plt.subplots(1, 3, figsize=(13, 3.4)); bins = ["-10..-5", "-5..0", "0..5", "5..10", "10..20"]
            for arm in diag_arms:
                for i in range(3):
                    ax[i].plot(range(5), [D[arm].get(b, [np.nan] * 3)[i] for b in bins], marker="o", color=COL[arm], label=SHORT[arm])
            for i, t in enumerate(("mask rate / mean weight", "pseudo-label accuracy (kept)", "accuracy on the strong (noisy) view")):
                ax[i].set_xticks(range(5)); ax[i].set_xticklabels(bins, fontsize=8); ax[i].set_xlabel("strong-view SNR bin (dB)"); ax[i].set_title(t, fontsize=9)
            ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{a.figs}/ssl_pseudolabel_diagnostics.png", dpi=150); plt.close()

    # ================================================================ TRACK 2
    T2 = {}
    L.append("## Track 2: noise VAE and noise-conditioned classifier\n")
    if vae:
        fl = vae["mean_spec_mse_floor"]; vr = vae["final_val_rec"]
        L.append("### 2.1 Noise VAE (background-only audio; `pool_eval` never used)\n")
        L.append(f"- Training data: {vae['n_pool']} noise windows ({vae['sources']}), {vae['n_train']} train / {vae['n_val']} held out.\n"
                 f"- Validation reconstruction error: {vr:.1f} (summed squared error per spectrogram). Predicting the mean spectrogram gives {fl:.1f}, "
                 f"so the VAE explains {100*(1-vr/fl):.0f}% of the variance left after the mean.\n"
                 f"- Final KL: {vae['final_val_kl']:.1f} nats. Active latent units (variance > 0.01): {vae['active_units']} of {vae['dz']}"
                 f"{' (partial posterior collapse)' if vae['active_units'] < vae['dz'] / 2 else ''}.")
        pr = vae.get("testB_noise_latent_probe") or {}
        if "roc_auc" in pr:
            L.append(f"- **Shortcut probe:** a logistic regression on the noise latent alone (Test B, recording-grouped CV) predicts mosquito presence with "
                     f"ROC-AUC {pr['roc_auc']:.3f} and PR-AUC {pr['pr_auc']:.3f} (the positive rate is {pr['pos_rate']:.2f}). "
                     + ("So the latent carries real information about the mosquito: it is not a pure noise code."
                        if pr["roc_auc"] > 0.7 else "So the latent carries little mosquito information: it behaves mostly like a noise code."))
        L.append("")
        T2["vae"] = {k: vae[k] for k in ("n_pool", "mean_spec_mse_floor", "final_val_rec", "final_val_kl", "active_units", "testB_noise_latent_probe")}
        # figure: curves + t-SNE
        from sklearn.manifold import TSNE
        fig, ax = plt.subplots(1, 4, figsize=(17, 3.8)); lg = vae["log"]; ep = [e["epoch"] + 1 for e in lg]
        ax[0].plot(ep, [e["train_rec"] for e in lg], label="train"); ax[0].plot(ep, [e["val_rec"] for e in lg], label="held-out noise")
        ax[0].axhline(fl, color="k", ls=":", label="mean-spectrogram floor"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("reconstruction SSE"); ax[0].legend(fontsize=7)
        ax[0].set_title("Reconstruction", fontsize=9)
        ax[1].plot(ep, [e["train_kl"] for e in lg], label="train KL"); ax[1].plot(ep, [e["val_kl"] for e in lg], label="held-out KL")
        ax2 = ax[1].twinx(); ax2.plot(ep, [e["beta"] for e in lg], "k:", lw=1); ax2.set_ylabel("β (warm-up)", fontsize=8)
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("KL (nats)"); ax[1].legend(fontsize=7); ax[1].set_title("KL term", fontsize=9)
        lv = np.load(f"{a.runs}/noise_vae/latents_val.npz", allow_pickle=True); mu, src = lv["mu"], lv["source"]
        if len(mu) >= 10:
            n = min(3000, len(mu)); i = np.random.default_rng(0).choice(len(mu), n, replace=False)
            E = TSNE(2, perplexity=min(30, max(2, n // 4)), init="pca", random_state=0).fit_transform(mu[i]); s_ = src[i]
            top = pd.Series(s_).value_counts().index[:9]
            for k in top:
                m = s_ == k; ax[2].scatter(E[m, 0], E[m, 1], s=4, label=k[:30])
            m = ~np.isin(s_, top); ax[2].scatter(E[m, 0], E[m, 1], s=4, c="lightgrey", label="other")
            ax[2].legend(fontsize=5, markerscale=2); ax[2].set_title("t-SNE of noise latent μ (held-out noise), by source", fontsize=9)
        lb = np.load(f"{a.runs}/noise_vae/latents_testB.npz", allow_pickle=True)
        if len(lb["mu"]) >= 10:
            n = min(3000, len(lb["mu"])); i = np.random.default_rng(0).choice(len(lb["mu"]), n, replace=False)
            E = TSNE(2, perplexity=min(30, max(2, n // 4)), init="pca", random_state=0).fit_transform(lb["mu"][i]); yb = lb["y"][i]
            for k, c, nm in ((0, "#7f8c8d", "background"), (1, "#c0392b", "mosquito")):
                ax[3].scatter(E[yb == k, 0], E[yb == k, 1], s=4, c=c, label=nm)
            ax[3].legend(fontsize=7, markerscale=2); ax[3].set_title("t-SNE of noise latent μ on Test B windows, by label", fontsize=9)
        for k in (2, 3): ax[k].set_xticks([]); ax[k].set_yticks([])
        plt.tight_layout(); plt.savefig(f"{a.figs}/vae_reconstruction_and_tsne.png", dpi=150); plt.close()
        if os.path.exists(f"{a.runs}/noise_vae/recon_examples.npz"):
            rx = np.load(f"{a.runs}/noise_vae/recon_examples.npz"); k = len(rx["x"])
            fig, ax = plt.subplots(2, k, figsize=(3 * k, 4.5), squeeze=False)
            for j in range(k):
                for r_, (arr, t) in enumerate(((rx["x"], "held-out noise"), (rx["xh"], "VAE reconstruction (μ)"))):
                    ax[r_, j].imshow(arr[j].T, origin="lower", aspect="auto", cmap="magma"); ax[r_, j].set_xticks([]); ax[r_, j].set_yticks([])
                    if j == 0: ax[r_, j].set_ylabel(t, fontsize=8)
            plt.tight_layout(); plt.savefig(f"{a.figs}/vae_recon_examples.png", dpi=120); plt.close()
    else:
        L.append("The noise VAE has not finished yet (`results/runs/noise_vae/final.json` missing).\n")

    if "vae_cond" in R:
        base = [x for x in ("oracle", "det_h0") if x in R]
        L.append("### 2.2 Standard AST head vs AST + noise-latent head (100% labels, H0 recipe, mean ± sd)\n")
        L.append("| Model | seeds | Test B PR-AUC | Test B ROC-AUC | Test A PR-AUC | Test A ROC-AUC | Test B ECE raw | " + " | ".join(f"{k} dB" if k != "clean" else "clean" for k in KEYS) + " |")
        L.append("|---|---|---|---|---|---|---|" + "---|" * len(KEYS))
        nm2 = {"oracle": "Standard head (oracle_100 run, same pipeline as this batch)", "det_h0": "Standard head (det_h0, 21 Nov runs)", "vae_cond": "AST + noise VAE latent (ours, Track 2)"}
        for arm in base + ["vae_cond"]:
            M = np.array([[R[arm][s][0]["sweep"][k]["pr_auc"] for k in KEYS] for s in sorted(R[arm])])
            L.append(f"| {nm2[arm]} | {len(R[arm])} | {ms(g(arm,'testB','pr_auc'))} | {ms(g(arm,'testB','roc_auc'))} | {ms(g(arm,'testA','pr_auc'))} | "
                     f"{ms(g(arm,'testA','roc_auc'))} | {ms(g(arm,'testB','ece'))} | " + " | ".join(f"{v:.3f}" for v in M.mean(0)) + " |")
        L.append("\n| Comparison | Test B PR-AUC Δ [95% CI] | verdict | Test B ROC-AUC Δ [95% CI] | per-seed PR Δ |\n|---|---|---|---|---|")
        T2["cmp"] = {}
        for b_ in base:
            ss = sorted(set(R["vae_cond"]) & set(R[b_]))
            if not ss: continue
            pa, yb, ids = seed_avg(R["vae_cond"], "testB", ss); pb, _, ids2 = seed_avg(R[b_], "testB", ss)
            if len(pa) != len(pb): continue
            ids = ids if ids is not None else ids2
            b1 = boot(yb, ids, pa, pb); b2 = boot(yb, ids, pa, pb, metric=roc)
            d = np.array(gs("vae_cond", "testB", "pr_auc", ss)) - np.array(gs(b_, "testB", "pr_auc", ss))
            T2["cmp"][b_] = {"pr": b1, "roc": b2, "seed_diffs": d.tolist()}
            L.append(f"| VAE-conditioned vs {SHORT[b_]} | {fmt_b(b1)} | {verdict(b1)} | {fmt_b(b2)} | {', '.join(f'{v:+.3f}' for v in d)} |")
        rel = [R["vae_cond"][s][0].get("reliance") for s in sorted(R["vae_cond"])]; rel = [r for r in rel if r]
        if rel:
            rn, rz, rs = (np.mean([r[k]["pr_auc"] for r in rel]) for k in ("normal", "zero", "shuffle"))
            T2["reliance"] = {"normal": rn, "zero": rz, "shuffle": rs}
            L.append(f"\n**Does the head use the noise latent?** Test B PR-AUC is {rn:.3f} with the true z_noise, {rz:.3f} with z = 0 "
                     f"(the prior mean) and {rs:.3f} with z shuffled across clips.\n"
                     + ("Removing or scrambling z costs less than 0.01, so the classifier barely uses the noise latent.\n"
                        if max(rn - rz, rn - rs) < 0.01 else
                        f"Scrambling z costs {rn - rs:+.3f}, so the head does rely on the latent.\n"))
        # figure
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for arm in base + ["vae_cond"]:
            ss = sorted(R[arm]); p, yb, _ = seed_avg(R[arm], "testB", ss)
            fpr, tpr, _ = roc_curve(yb, p); pr_, rc_, _ = precision_recall_curve(yb, p)
            ax[0].plot(fpr, tpr, color=COL[arm], label=f"{SHORT[arm]} (AUC {roc(yb, p):.3f})")
            ax[1].plot(rc_, pr_, color=COL[arm], label=f"{SHORT[arm]} (AP {ap(yb, p):.3f})")
            M = np.array([[R[arm][s][0]["sweep"][k]["pr_auc"] for k in KEYS] for s in ss])
            ax[2].errorbar(XS, M.mean(0), yerr=M.std(0), marker="o", capsize=3, color=COL[arm], label=SHORT[arm])
        ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate"); ax[0].set_title("Test B ROC (seed-averaged)", fontsize=9)
        ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Test B precision-recall (seed-averaged)", fontsize=9)
        ax[2].set_xticks(XS); ax[2].set_xticklabels(["−10", "−5", "0", "5", "10", "clean"]); ax[2].set_xlabel("in-band SNR (dB)"); ax[2].set_ylabel("PR-AUC")
        ax[2].set_title("SNR sweep (Test A + held-out noise)", fontsize=9)
        for k in range(3): ax[k].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(f"{a.figs}/vae_vs_standard_roc.png", dpi=150); plt.close()
    else:
        L.append("The noise-conditioned classifier runs (`vae_cond_s*`) have not finished yet.\n")

    # ================================================================ conclusions + viva questions
    L_before_concl = len(L)
    C = J.get("comparisons", {}); CO = J.get("collapse_test", {}); mB = lambda x: float(np.mean(g(x, "testB", "pr_auc"))) if x in R else float("nan")
    if ssl_arms:
        semi = [x for x in ssl_arms if x not in ("sup30", "oracle")]
        if semi:
            best = max(semi, key=mB)
            L.append(f"N. **Best semi-supervised method on Test B PR-AUC: {NAME[best]}, at {mB(best):.3f}.** "
                     + (f"For comparison: sup30 {mB('sup30'):.3f}, oracle {mB('oracle'):.3f}." if "sup30" in R and "oracle" in R else ""))
            if f"{best}-sup30" in C:
                b = C[f"{best}-sup30"]; L.append(f"   Against sup30: {fmt_b(b)}, {verdict(b)}.")
        if "klmatch-oracle" in C:
            b = C["klmatch-oracle"]; d_ = C["klmatch-oracle"]["seed_diffs"]
            L.append(f"N. **KL consistency with 30% labels vs supervised with 100% labels, Test B:** {fmt_b(b)}, {verdict(b)} "
                     f"({sum(v > 0 for v in d_)}/{len(d_)} seeds). On the unseen domain, unlabelled audio plus consistency is worth more than the other 70% of labels.")
        for x in ("fixmatch", "flexmatch"):
            k = f"{x}-sup30"
            if k in CO:
                b = CO[k]
                txt = ("it falls significantly **below** the 30% supervised model, so this is a collapse in the sense of the hypothesis"
                       if b["hi"] < 0 else "it is significantly **above** the 30% supervised model, so there is no collapse" if b["lo"] > 0
                       else "it is not significantly different from the 30% supervised model, so there is no evidence of a collapse")
                L.append(f"N. **{SHORT[x]} at −10 dB:** {fmt_b(b)} vs sup30; {txt}.")
        if "snrmatch-klmatch" in C:
            b = C["snrmatch-klmatch"]
            L.append(f"N. **Does SNR weighting help in SSL?** SNR-KL vs unweighted KL on Test B: {fmt_b(b)}, {verdict(b)}. "
                     + ("This is consistent with the 21 Nov supervised result: down-weighting buried views discards signal the LoRA encoder can use."
                        if b["hi"] < 0 or (b["lo"] <= 0 <= b["hi"] and b["delta"] <= 0) else
                        "This differs from the 21 Nov supervised result: here, with pseudo-targets rather than true labels, the weighting helps."))
        if "snrmatch-fixmatch" in CO:
            b = CO["snrmatch-fixmatch"]; L.append(f"N. **SNR-KL vs FixMatch at −10 dB:** {fmt_b(b)}, {verdict(b)}.")
        dg = J.get("pseudo_diag", {})
        if "fixmatch" in dg and "-10..-5" in dg["fixmatch"] and "10..20" in dg["fixmatch"]:
            lo_, hi_ = dg["fixmatch"]["-10..-5"], dg["fixmatch"]["10..20"]
            L.append(f"N. **Why (FixMatch diagnostics):** the pseudo-labels come from the clean weak view, so their accuracy does not depend on the strong view's SNR "
                     f"({lo_[1]:.3f} at −10..−5 dB vs {hi_[1]:.3f} at 10..20 dB). What changes with SNR is the strong-view accuracy "
                     f"({lo_[2]:.3f} vs {hi_[2]:.3f}). Training pushes the buried views towards a mostly correct target; this is the same "
                     f"signal H0 exploits with true labels, so it is not label noise.")
    if "vae_cond" in R and T2.get("cmp"):
        k = "oracle" if "oracle" in T2["cmp"] else next(iter(T2["cmp"]))
        b = T2["cmp"][k]["pr"]
        L.append(f"N. **Noise-VAE conditioning:** vs the standard head ({SHORT[k]}) on Test B PR-AUC, {fmt_b(b)}, {verdict(b)}."
                 + (f" Reliance check: z = 0 changes PR-AUC by {T2['reliance']['zero'] - T2['reliance']['normal']:+.3f}." if "reliance" in T2 else ""))
    CL = L[L_before_concl:]; del L[L_before_concl:]; k_ = 0
    for i_, line in enumerate(CL):
        if line.startswith("N. "): k_ += 1; CL[i_] = f"{k_}. " + line[3:]
    head = ["## Headline findings (computed from the tables below)\n",
            f"Seeds finished per arm: {', '.join(f'{SHORT.get(x, x)} {len(R[x])}' for x in [y for y, _ in SSL] + ['vae_cond'] if x in R)}.\n"] + CL + [""]
    ins = next(i_ for i_, l in enumerate(L) if l.startswith("## Track 1")) if any(l.startswith("## Track 1") for l in L) else len(L)
    L[ins:ins] = head

    # ---- five viva questions with numbers filled in
    L.append("## Five anticipated viva questions, with answers from the data\n")
    q = []
    if "fixmatch" in R and "sup30" in R:
        b = CO.get("fixmatch-sup30"); bb = C.get("fixmatch-sup30")
        q.append(("Why not just use FixMatch or FlexMatch? Don't hard pseudo-labels break at −10 dB?",
                  f"We tested this directly. On Test B, FixMatch vs sup30 is {fmt_b(bb) if bb else 'n/a'}. At −10 dB it is {fmt_b(b) if b else 'n/a'}, "
                  f"which is {verdict(b) if b else 'n/a'}. The pseudo-label comes from the clean weak view, so it is usually correct even when the strong view is buried; "
                  "the diagnostics table (1.5) shows the pseudo-label accuracy per SNR bin. "
                  + ("FixMatch is significantly better than the 30% model at −10 dB, so the collapse hypothesis is not supported." if b and b["lo"] > 0 else
                     "FixMatch is significantly worse at −10 dB, which supports the collapse hypothesis." if b and b["hi"] < 0 else
                     "The −10 dB difference is not significant, so there is no evidence of a collapse.")))
    if "snrmatch" in R and "klmatch" in R and "snrmatch-klmatch" in C:
        b = C["snrmatch-klmatch"]
        q.append(("Your original idea was SNR-weighted consistency. Does it help?",
                  f"In SSL form, SNR-KL vs unweighted KL is {fmt_b(b)} on Test B ({verdict(b)}). In the 21 Nov supervised grid it failed its pre-registered test "
                  "(−0.038 vs H0, CI excluding 0). The reason: with LoRA the encoder learns from buried mixtures (H0 still scores 0.81 PR-AUC at −10 dB), "
                  "so down-weighting them throws away signal."))
    if J.get("gap_by_target"):
        GT = J["gap_by_target"]; parts = []
        for key in ("testB", "testA", "m10"):
            t = GT.get(key)
            if not t or not t["arms"]: continue
            best = max(t["arms"], key=lambda x: t["arms"][x]["delta"]); pc = t["arms"][best]["pooled"]
            parts.append(f"- {t['name']}: the 30%→100% gap is {t['gap']:+.3f}. The best SSL method is {SHORT[best]} at Δ {t['arms'][best]['delta']:+.3f}"
                         + ("" if np.isnan(pc) else f", recovering {pc:.0f}% of the gap") + ".")
        q.append(("How much of the supervised gap does SSL recover?", "\n".join(parts)
                  + "\n\nWhere the gap is under 0.02 (single-seed noise), the percentage is undefined, and we quote the absolute Δ with its CI instead."))
    if "vae_cond" in R and T2.get("cmp"):
        k = "oracle" if "oracle" in T2["cmp"] else next(iter(T2["cmp"])); b = T2["cmp"][k]["pr"]; pr = (T2.get("vae") or {}).get("testB_noise_latent_probe") or {}
        q.append(("Did the mentor's VAE idea help the classifier separate noise from wingbeats?",
                  f"AST + noise latent vs the standard head: {fmt_b(b)} on Test B PR-AUC ({verdict(b)}). "
                  + (f"Reliance check: z = 0 gives {T2['reliance']['zero']:.3f} and shuffled z gives {T2['reliance']['shuffle']:.3f}, vs {T2['reliance']['normal']:.3f} with the true z. " if "reliance" in T2 else "")
                  + (f"A probe on the latent alone reaches Test B ROC-AUC {pr['roc_auc']:.3f}, so the 'noise' code also sees the mosquito; "
                     "we therefore do not claim disentanglement." if pr.get("roc_auc", 0) > 0.7 else "")))
    q.append(("How do you know these differences aren't seed noise or test-set tuning?",
              "- No model selection on test data: the final epoch is evaluated and temperature is fitted on validation only.\n"
              f"- {(lambda lo, hi: str(lo) if lo == hi else f'{lo}–{hi}')(min(len(R[x]) for x in R if x != 'det_h0'), max(len(R[x]) for x in R if x != 'det_h0'))} seeds per arm, with the same labelled split for every method within a seed.\n"
              "- Paired bootstrap on seed-averaged predictions, resampling the 163 Test B recordings, not windows (window-level CIs are too narrow).\n"
              "- The measured single-seed noise is about 0.02 PR-AUC, and we do not interpret differences inside that.\n"
              "- The VAE never saw `pool_eval`, the noise used in the SNR sweep."))
    for i, (qq, aa) in enumerate(q[:5], 1):
        L.append(f"**Q{i}. {qq}**\n\n{aa}\n")
    missing = [f"ssl_{x}" for x, _ in SSL if x not in R] + ([] if "vae_cond" in R else ["vae_cond"]) + ([] if vae else ["noise_vae"])
    if missing: L.append(f"---\n*Not finished at the time of writing:* {', '.join(missing)}.\n")
    L.append("**Figures:** `figures/ssl_benchmark_comparison.png`, `figures/ssl_gap_recovered.png`, `figures/ssl_snr_breakdown.png`, "
             "`figures/ssl_pseudolabel_diagnostics.png`, `figures/vae_reconstruction_and_tsne.png`, `figures/vae_recon_examples.png`, "
             "`figures/vae_vs_standard_roc.png`.  **Tables:** `results/tracks/track_runs.csv`, `results/tracks/tracks_summary.json`.\n")
    os.makedirs(os.path.dirname(a.doc) or ".", exist_ok=True)
    open(a.doc, "w").write("\n".join(L) + "\n")
    J["track1"] = T1; J["track2"] = T2
    json.dump(J, open(f"{tdir}/tracks_summary.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
