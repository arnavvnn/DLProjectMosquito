"""One real training step, mid-training (s0 = 5 dB), on actual HumBugDB windows, for the TA explanation."""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from probe_experiments import head, L, ROOT
from ta_response_experiments import train_arm
tr = L("train_clean_s0.npz"); nz = L("train_noisy_s1.npz")
y = tr["label"].astype(float); s = nz["snr"]
h = train_arm("h0", tr["mean"], nz["mean"], y, s, seed=0, epochs=15)   # a model halfway through training
with torch.no_grad():
    z1 = h(torch.tensor(tr["mean"], dtype=torch.float32)).squeeze(-1).numpy()
    z2 = h(torch.tensor(nz["mean"], dtype=torch.float32)).squeeze(-1).numpy()
p1, p2 = 1 / (1 + np.exp(-z1)), 1 / (1 + np.exp(-z2))
rng = np.random.default_rng(3)
def pick(cond):
    i = np.where(cond)[0]; return int(rng.choice(i))
idx = [pick((y == 1) & (s > 14) & (p1 > .9)), pick((y == 1) & (s > 1) & (s < 4) & (p1 > .9)),
       pick((y == 1) & (s < -8) & (p1 > .9) & (p2 < .5)), pick((y == 0) & (s > 4) & (s < 7) & (p1 < .1))]
s0, a = 5.0, 0.4
rows = []
for i in idx:
    w = 1 / (1 + np.exp(-a * (s[i] - s0)))
    ce1 = -(y[i] * np.log(p1[i]) + (1 - y[i]) * np.log(1 - p1[i]))
    ce2 = -(y[i] * np.log(p2[i]) + (1 - y[i]) * np.log(1 - p2[i]))
    kl = p1[i] * np.log(p1[i] / p2[i]) + (1 - p1[i]) * np.log((1 - p1[i]) / (1 - p2[i]))
    g = lambda lam_sup, lam_c: (lam_sup + lam_c) * p2[i] - (lam_sup * y[i] + lam_c * p1[i])  # d loss / d z2
    rows.append(dict(experiment=str(tr["experiment"][i]), file=str(tr["id"][i]), offset_s=float(tr["offset"][i]),
                     label="mosquito" if y[i] else "background", snr_db=round(float(s[i]), 1),
                     p_clean=round(float(p1[i]), 3), p_noisy=round(float(p2[i]), 3), w=round(float(w), 3),
                     ce_clean=round(float(ce1), 3), ce_noisy=round(float(ce2), 3), kl=round(float(kl), 3),
                     grad_z2={"h0": round(float(g(1, 0)), 3), "fixed": round(float(g(1, 1)), 3), "snr_kl": round(float(g(1, w)), 3),
                              "snr_sup (new)": round(float(g(w, 0)), 3)}))
print(json.dumps(rows, indent=1)); json.dump(rows, open(f"{ROOT}/results/walkthrough_step.json", "w"), indent=1)
# paired seed differences
d = json.load(open(f"{ROOT}/results/ta_response_results.json"))
for a_, b_ in [("snr_sup", "h0"), ("snr_sup", "mean_sup"), ("snr_sup", "shuffled_sup"), ("mean_sup", "h0"), ("fixed", "h0"), ("snr", "h0")]:
    for m in ("pr_auc", "roc_auc"):
        dif = np.array([x["testB"][m] - y_["testB"][m] for x, y_ in zip(d[a_], d[b_])])
        print(f"{a_} - {b_} TestB {m}: mean {dif.mean():+.4f} sd {dif.std():.4f} positive {int((dif>0).sum())}/5")
print("mean w over training noisy views at s0=5:", float(np.mean(1/(1+np.exp(-0.4*(s-5))))))
