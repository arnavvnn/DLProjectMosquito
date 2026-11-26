"""EDA for the BioDCASE 2026 Cross-Domain Mosquito Species Classification dev set."""
import json, os
import numpy as np, pandas as pd, soundfile as sf, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("MOSQ_ROOT", "."); D = f"{ROOT}/data/cdmsc/Development_data"
meta = json.load(open(f"{D}/metadata/split_summary.json"))
names = [s["species"] for s in meta["species_summary"]]
short = [{"Aedes": "Ae.", "Anopheles": "An.", "Culex": "Cx."}[n.split()[0]] + " " + n.split()[1] for n in names]
unseen = {k: int(meta["unseen_domain_by_species"][n].lstrip("D")) for k, n in enumerate(names)}

rows = []
for split in ["Training", "Validation", "Test"]:
    for l in open(f"{D}/metadata/{split}_ids.txt"):
        l = l.strip()
        if l: rows.append((l, split))
df = pd.DataFrame(rows, columns=["id", "split"])
p = df.id.str.extract(r"S_(\d+)_D_(\d+)_"); df["sp"] = p[0].astype(int) - 1; df["dom"] = p[1].astype(int)
df["path"] = D + "/raw_audio/" + df.id + ".wav"
df["partition"] = np.where((df.split == "Test") & (df.dom == df.sp.map(unseen)), "unseen", np.where(df.split == "Test", "seen", ""))

info_cache = f"{ROOT}/data/cdmsc_info.parquet"
if os.path.exists(info_cache):
    df = pd.read_parquet(info_cache)
else:
    def inf(pth):
        i = sf.info(pth); return i.frames / i.samplerate, i.samplerate
    with ThreadPoolExecutor(8) as ex: r = list(ex.map(inf, df.path, chunksize=500))
    df["dur"] = [a for a, _ in r]; df["sr"] = [b for _, b in r]
    df.to_parquet(info_cache)

out = {"n_clips": len(df), "hours": float(df.dur.sum() / 3600), "sample_rates": df.sr.value_counts().to_dict(),
       "split_counts": df.split.value_counts().to_dict(),
       "test_partition_counts": df[df.split == "Test"].partition.value_counts().to_dict()}
cnt = pd.crosstab(df.sp.map(dict(enumerate(short))), df.dom); cnt.to_csv(f"{ROOT}/results/cdmsc_species_domain_counts.csv")
unseen_test = df[df.partition == "unseen"].groupby("sp").size().rename(index=dict(enumerate(short)))
out["unseen_test_clips_per_species"] = unseen_test.to_dict()
out["duration_by_domain_s"] = df.groupby("dom").dur.describe()[["mean", "50%", "min", "max"]].round(2).to_dict("index")
# training composition: which (species, domain) cells exist in training?
trc = pd.crosstab(df[df.split == "Training"].sp.map(dict(enumerate(short))), df[df.split == "Training"].dom)
trc.to_csv(f"{ROOT}/results/cdmsc_training_cells.csv")
out["training_share_D5"] = float((df[df.split == "Training"].dom == 5).mean())

# Figures: heat map of counts (log), duration by domain, mean spectrum by domain
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})
im = ax[0].imshow(np.log10(cnt.values + 1), cmap="viridis", aspect="auto")
ax[0].set_xticks(range(cnt.shape[1])); ax[0].set_xticklabels([f"D{d}" for d in cnt.columns])
ax[0].set_yticks(range(cnt.shape[0])); ax[0].set_yticklabels(cnt.index, fontsize=8)
for i in range(cnt.shape[0]):
    for j in range(cnt.shape[1]):
        v = cnt.values[i, j]
        if v: ax[0].text(j, i, f"{v:,}", ha="center", va="center", fontsize=6.5, color="w" if np.log10(v + 1) < 3.5 else "k")
for k, n in enumerate(short):
    if n in cnt.index:
        i = list(cnt.index).index(n); j = list(cnt.columns).index(unseen[k])
        ax[0].add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2))
ax[0].set_title("Clips per species x domain (red = unseen test domain)", fontsize=9)
for d in sorted(df.dom.unique()):
    ax[1].hist(df[df.dom == d].dur.clip(upper=6), bins=60, histtype="step", density=True, label=f"D{d}")
ax[1].set_xlabel("clip duration (s, clipped at 6)"); ax[1].legend(); ax[1].set_title("Clip duration by domain", fontsize=9)
rng = np.random.RandomState(0)
f = librosa.fft_frequencies(sr=8000, n_fft=512)
spec = {}
for d in sorted(df.dom.unique()):
    g = df[df.dom == d].sample(min(200, (df.dom == d).sum()), random_state=0)
    S = []
    for pth in g.path:
        y, sr = sf.read(pth, dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        if sr != 8000: y = librosa.resample(y, orig_sr=sr, target_sr=8000)
        if len(y) < 512: y = np.pad(y, (0, 512 - len(y)))
        S.append(10 * np.log10(np.abs(librosa.stft(y, n_fft=512, hop_length=128)) ** 2 + 1e-12).mean(1))
    s = np.mean(S, 0); spec[d] = s
    ax[2].plot(f, s - s.max(), label=f"D{d}")
ax[2].axvspan(250, 3000, color="0.92"); ax[2].set_xlabel("Hz"); ax[2].set_ylabel("dB (rel. max)")
ax[2].legend(); ax[2].set_title("Mean spectrum by domain (device / recording colour)", fontsize=9)
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/06_cdmsc_overview.png", dpi=150); plt.close()

# Domain decodability from spectra alone (all species pooled) vs species decodability within D5
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
g = df.sample(frac=1, random_state=1).groupby("dom").head(150)
X = []
for pth in g.path:
    y, sr = sf.read(pth, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != 8000: y = librosa.resample(y, orig_sr=sr, target_sr=8000)
    if len(y) < 512: y = np.pad(y, (0, 512 - len(y)))
    X.append(10 * np.log10(np.abs(librosa.stft(y, n_fft=512, hop_length=128)) ** 2 + 1e-12).mean(1)[::2])
X = np.array(X); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
out["domain_decodability_from_mean_spectrum"] = {"acc": float(cross_val_score(LogisticRegression(max_iter=3000), X, g.dom, cv=5).mean()),
                                                 "chance": 1 / g.dom.nunique()}
json.dump(out, open(f"{ROOT}/results/eda_cdmsc.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print(cnt)
