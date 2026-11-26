"""Metadata EDA for HumBugDB v0.0.1 (no audio needed).

Outputs tables to results/ and figures to figures/.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("MOSQ_ROOT", ".")
df = pd.read_csv(f"{ROOT}/data/raw/neurips_2021_zenodo_0_0_1.csv")
df["mic_type"] = df["mic_type"].str.lower()
df["label"] = (df["sound_type"] == "mosquito").astype(int)
df["experiment"] = df["country"] + " / " + df["location_type"] + " / " + df["mic_type"]

# Official MED split (HumBugDB main.ipynb)
testA = (df.country == "Tanzania") & (df.location_type == "field")
testB = (df.country == "UK") & (df.location_type == "culture")
df["split"] = np.where(testA, "Test A", np.where(testB, "Test B", "Train"))

out = {}
# 1. Seconds by split x class x sample rate
t = df.groupby(["split", "sound_type", "sample_rate"])["length"].sum().unstack(fill_value=0).round(0)
t.to_csv(f"{ROOT}/results/humbug_split_seconds.csv")
print(t)

# 2. Experiments: seconds mosquito / non-mosquito, device, sample rate
exp = df.groupby(["split", "experiment"]).agg(
    mosquito_s=("length", lambda s: s[df.loc[s.index, "label"] == 1].sum()),
    other_s=("length", lambda s: s[df.loc[s.index, "label"] == 0].sum()),
    n_rows=("id", "count"),
    sample_rates=("sample_rate", lambda s: ",".join(map(str, sorted(s.unique())))),
    devices=("device_type", lambda s: ",".join(sorted(s.dropna().astype(str).unique()))),
).round(0)
exp.to_csv(f"{ROOT}/results/humbug_experiments.csv")
print(exp)

# 3. Number of 1.92 s windows per split/class (HumBugDB protocol: train stride 0.32 s, test non-overlapping)
W = 1.92
def n_win(length, stride):
    return np.where(length >= W, np.floor((length - W) / stride) + 1, 0)
df["win_train"] = n_win(df.length.values, 0.32)
df["win_test"] = n_win(df.length.values, W)
wins = df.groupby(["split", "label"]).agg(win_stride032=("win_train", "sum"), win_nonoverlap=("win_test", "sum"))
wins.to_csv(f"{ROOT}/results/humbug_windows.csv")
print(wins)

# 4. Species (seconds, recordings) and the Tanzania cup recording-day leakage table
sp = df[df.label == 1].groupby("species").agg(seconds=("length", "sum"), segments=("id", "count"),
                                              recordings=("name", "nunique"),
                                              sites=("experiment", "nunique")).sort_values("seconds", ascending=False).round(1)
sp.to_csv(f"{ROOT}/results/humbug_species.csv")
tz = df[(df.country == "Tanzania") & (df.location_type == "cup") & (df.label == 1)].copy()
tz["day"] = pd.to_datetime(tz.record_datetime, format="%d-%m-%y %H:%M", errors="coerce").dt.date
day = tz.groupby("species").agg(files=("name", "nunique"), seconds=("length", "sum"), days=("day", "nunique"),
                                max_day_share=("name", lambda s: tz.loc[s.index].groupby("day")["name"].nunique().max() / s.nunique()),
                                methods=("method", lambda s: ",".join(sorted(s.dropna().unique())))).sort_values("files", ascending=False)
day["max_day_share"] = (100 * day["max_day_share"]).round(0)
day.to_csv(f"{ROOT}/results/humbug_tanzania_day_leakage.csv")
print(day)
out["tanzania_recording_days"] = int(tz.day.nunique())
out["gender_counts"] = df[df.label == 1].gender.value_counts(dropna=False).to_dict()
json.dump(out, open(f"{ROOT}/results/humbug_meta_summary.json", "w"), indent=1, default=str)

# Figures
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
e = exp.reset_index()
e["name"] = e["split"] + ": " + e["experiment"]
e = e.sort_values(["split", "mosquito_s"])
y = np.arange(len(e))
ax[0].barh(y, e.mosquito_s / 3600, color="#c0392b", label="mosquito")
ax[0].barh(y, e.other_s / 3600, left=e.mosquito_s / 3600, color="#7f8c8d", label="background / other")
ax[0].set_yticks(y); ax[0].set_yticklabels(e["name"], fontsize=7.5); ax[0].set_xlabel("hours")
ax[0].legend(fontsize=8); ax[0].set_title("HumBugDB experiments and official detection split")
sr = df.groupby(["split", "sample_rate"])["length"].sum().unstack(fill_value=0) / 3600
sr.plot.bar(ax=ax[1], color=["#2980b9", "#e67e22"], rot=0)
ax[1].set_ylabel("hours"); ax[1].set_title("Sample rate by split: 44.1 kHz audio is almost all in training")
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/01_humbug_experiments.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.5))
s = sp.head(18)[::-1]
ax.barh(s.index, s.seconds / 60, color="#16a085")
for i, (v, r) in enumerate(zip(s.seconds / 60, s.recordings)):
    ax.text(v, i, f" {r} rec", va="center", fontsize=7)
ax.set_xlabel("minutes of labelled mosquito audio"); ax.set_title("HumBugDB: top 18 species (long tail; labels = recordings)")
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/02_humbug_species.png", dpi=150); plt.close()
print("done")
