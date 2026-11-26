"""Audio EDA for HumBugDB (band-limited 0-4 kHz view, as used by the model).

1. Mean log-power spectrum per experiment and class (device / channel colour).
2. Wingbeat fundamental frequency per species (Tanzania cup, female, single).
3. Estimated in-band SNR per experiment.
4. Example spectrograms of the two training views (clean vs perturbed).
5. Domain decodability: can a linear model tell the recording experiment from
   background-only spectra? (how much "site" information leaks into features)
"""
import json, os, sys
import numpy as np, pandas as pd, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import audio_utils as au

ROOT = os.environ.get("MOSQ_ROOT", "."); rng = np.random.RandomState(0)
win = pd.read_parquet(f"{ROOT}/data/humbug_windows.parquet"); win = win[win.exists]
win["exp_split"] = win.split + ": " + win.experiment
SR = 8000; NFFT = 1024
f = librosa.fft_frequencies(sr=SR, n_fft=NFFT)


def spec_db(row):
    y = au.load_bandlimited(row.path, offset=row.offset, duration=au.WIN_S, out_sr=SR)
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=256)) ** 2
    return S.mean(1)


res = {}
# 1. mean spectra per experiment x class (60 windows each)
spectra = {}
for (e, l), g in win.groupby(["exp_split", "label"]):
    g = g.sample(min(60, len(g)), random_state=0)
    spectra[(e, l)] = np.mean([10 * np.log10(spec_db(r) + 1e-12) for r in g.itertuples()], 0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for (e, l), s in spectra.items():
    ax[l].plot(f, s - s[(f > 250) & (f < 3000)].mean(), label=e, lw=1.2)
for l, t in enumerate(["background / non-mosquito", "mosquito"]):
    ax[l].set_title(f"Mean spectrum, {t} (normalised in band)"); ax[l].set_xlabel("Hz"); ax[l].axvspan(250, 3000, color="0.92")
ax[0].set_ylabel("dB"); ax[1].legend(fontsize=6.5, loc="lower left")
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/03_humbug_mean_spectra.png", dpi=150); plt.close()

# 2. wingbeat f0 per species (Tanzania cup, mosquito windows): peak of the harmonic-summed spectrum in 250-900 Hz
tz = win[(win.experiment == "Tanzania/cup/telinga") & (win.label == 1) & (win.species != "")]
top = tz.species.value_counts().head(8).index
f0 = {}
for sp in top:
    g = tz[tz.species == sp].sample(min(120, (tz.species == sp).sum()), random_state=0)
    vals = []
    for r in g.itertuples():
        p = spec_db(r); cand = f[(f >= 250) & (f <= 900)]
        hs = [sum(np.interp(k * c, f, p) for k in (1, 2, 3)) for c in cand]   # harmonic sum
        vals.append(cand[int(np.argmax(hs))])
    f0[sp] = vals
res["f0_median_hz"] = {k: float(np.median(v)) for k, v in f0.items()}
fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot([f0[s] for s in top], showfliers=False)
ax.set_xticks(range(1, len(top) + 1)); ax.set_xticklabels(top, rotation=25, fontsize=8)
ax.set_ylabel("estimated wingbeat f0 (Hz)"); ax.set_title("Wingbeat fundamental frequency by species (Tanzania cup recordings)")
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/04_humbug_f0_species.png", dpi=150); plt.close()

# 3. in-band SNR per experiment: median in-band energy of mosquito windows vs background windows
band = (f >= 250) & (f <= 3000)
snr = {}
for e in win.exp_split.unique():
    if (e, 1) in spectra and (e, 0) in spectra:
        g1 = win[(win.exp_split == e) & (win.label == 1)].sample(min(80, ((win.exp_split == e) & (win.label == 1)).sum()), random_state=1)
        g0 = win[(win.exp_split == e) & (win.label == 0)].sample(min(80, ((win.exp_split == e) & (win.label == 0)).sum()), random_state=1)
        e1 = np.median([spec_db(r)[band].mean() for r in g1.itertuples()])
        e0 = np.median([spec_db(r)[band].mean() for r in g0.itertuples()])
        snr[e] = float(10 * np.log10(max(e1 - e0, 1e-12) / e0))
res["inband_snr_db_by_experiment"] = snr

# 4. example views
r = tz.sample(1, random_state=3).iloc[0]
bgp = win[win.bg_pool == "pool_train"]
x = au.fix_length(au.load_bandlimited(r.path, offset=r.offset, duration=au.WIN_S), int(au.WIN_S * 16000))
b = au.fix_length(au.load_bandlimited(bgp.iloc[5].path, offset=bgp.iloc[5].offset, duration=au.WIN_S), len(x))
b2 = au.fix_length(au.load_bandlimited(bgp.iloc[50].path, offset=bgp.iloc[50].offset, duration=au.WIN_S), len(x))
views = {"view 1: clean (band-limited)": x, "noise mixed at +10 dB in-band SNR": au.mix_at_inband_snr(x, b, 10),
         "noise mixed at -5 dB in-band SNR": au.mix_at_inband_snr(x, b, -5),
         "+ out-of-band replacement + channel colour": au.channel_colour(au.out_of_band_replace(au.mix_at_inband_snr(x, b, 5), b2, rng=rng), rng=rng)}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for a_, (t, v) in zip(ax, views.items()):
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=v, sr=16000, n_mels=128, fmax=4000, hop_length=160))
    a_.imshow(M, origin="lower", aspect="auto", extent=[0, au.WIN_S, 0, 4000], cmap="magma", vmin=M.max() - 70)
    a_.set_title(t, fontsize=8.5); a_.set_xlabel("s")
ax[0].set_ylabel("Hz")
plt.suptitle(f"Training views for one {r.species} window", fontsize=10)
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/05_training_views.png", dpi=150); plt.close()

# 5. domain decodability from background-only spectra (train experiments)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
bgw = win[(win.split == "train") & (win.label == 0)]
bgw = bgw.sample(frac=1, random_state=0).groupby("experiment").head(150)
X = np.array([10 * np.log10(spec_db(r) + 1e-12)[f < 4000][::4] for r in bgw.itertuples()])
acc = cross_val_score(LogisticRegression(max_iter=3000), (X - X.mean(0)) / X.std(0), bgw.experiment, cv=5).mean()
res["experiment_decodability_from_background_spectra"] = {"accuracy": float(acc), "n_classes": int(bgw.experiment.nunique()),
                                                          "chance": float(1 / bgw.experiment.nunique())}
json.dump(res, open(f"{ROOT}/results/eda_humbug_audio.json", "w"), indent=1)
print(json.dumps(res, indent=1))
