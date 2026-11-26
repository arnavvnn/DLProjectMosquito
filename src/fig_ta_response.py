import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("results/ta_response_results.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
b = d["D1_info_vs_snr"]["bins"]
ax[0].plot(range(len(b)), [x["auc"] for x in b], "o-", color="#c0392b", label="noisy view, by SNR bin")
ax[0].axhline(d["D1_info_vs_snr"]["clean_view_auc"], color="#2c3e50", ls="--", label="same windows, clean view")
ax[0].set_xticks(range(len(b))); ax[0].set_xticklabels([x["bin"].replace(" dB", "") for x in b], fontsize=8)
ax[0].set_xlabel("in-band SNR of the mixed training view (dB)"); ax[0].set_ylabel("ROC-AUC (out-of-fold probe)")
ax[0].set_title("(a) How much 'mosquito' survives the mixing", fontsize=9.5); ax[0].legend(fontsize=7.5); ax[0].set_ylim(0.75, 1)
arms = [("clean", "clean only"), ("h0", "H0 augment"), ("fixed", "H0 + KL"), ("snr", "H0 + w(s)·KL\n(old)"),
        ("mean_sup", "uniform\ndown-weight"), ("shuffled_sup", "shuffled\nw(s)"), ("snr_sup", "w(s) on\nnoisy CE (new)"),
        ("snr_both", "w(s) on\nCE + KL")]
m = [np.mean([r["testB"]["pr_auc"] for r in d[a]]) for a, _ in arms]; sd = [np.std([r["testB"]["pr_auc"] for r in d[a]]) for a, _ in arms]
col = ["#95a5a6", "#2980b9", "#e67e22", "#e67e22", "#7f8c8d", "#7f8c8d", "#c0392b", "#c0392b"]
ax[1].bar(range(len(arms)), m, yerr=sd, color=col, capsize=3)
ax[1].set_xticks(range(len(arms))); ax[1].set_xticklabels([n for _, n in arms], fontsize=7)
ax[1].set_ylim(0.80, 0.885); ax[1].set_ylabel("Test B PR-AUC (5 seeds)")
ax[1].set_title("(b) Test B PR-AUC by loss (frozen AST + MLP head, identical data and seeds)", fontsize=9.5)
for i, v in enumerate(m): ax[1].text(i, v + sd[i] + 0.0015, f"{v:.3f}", ha="center", fontsize=7)
ax[1].set_ylim(0.80, 0.89)
plt.tight_layout(); plt.savefig("figures/10_ta_response.png", dpi=150)
