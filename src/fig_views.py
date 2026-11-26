import os, sys, numpy as np, pandas as pd, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import audio_utils as au
from eda_hnr import hfr
ROOT = os.environ.get("MOSQ_ROOT", "."); rng = np.random.RandomState(0)
win = pd.read_parquet(f"{ROOT}/data/humbug_windows.parquet"); win = win[win.exists]
c = win[(win.experiment == "Tanzania/cup/telinga") & (win.label == 1) & (win.species == "an arabiensis")].sample(40, random_state=0)
r = c.iloc[int(np.argmax([hfr(x) for x in c.itertuples()]))]
bgp = win[win.bg_pool == "pool_train"].sample(2, random_state=7)
L = int(au.WIN_S * 16000)
x = au.fix_length(au.load_bandlimited(r.path, offset=r.offset, duration=au.WIN_S), L)
b, b2 = [au.fix_length(au.load_bandlimited(q.path, offset=q.offset, duration=au.WIN_S), L) for q in bgp.itertuples()]
views = {"view 1: clean (band-limited to 0-4 kHz)": x, "background mixed at +10 dB in-band SNR": au.mix_at_inband_snr(x, b, 10),
         "background mixed at -5 dB in-band SNR": au.mix_at_inband_snr(x, b, -5),
         "+5 dB, out-of-band replaced, channel coloured": au.channel_colour(au.out_of_band_replace(au.mix_at_inband_snr(x, b, 5), b2, rng=rng), rng=rng)}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for a_, (t, v) in zip(ax, views.items()):
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=v, sr=16000, n_mels=128, fmax=4000, hop_length=160))
    a_.imshow(M, origin="lower", aspect="auto", extent=[0, au.WIN_S, 0, 4000], cmap="magma", vmin=M.max() - 60)
    a_.set_title(t, fontsize=8.5); a_.set_xlabel("s")
ax[0].set_ylabel("Hz (mel-spaced bins)")
plt.suptitle("Two training views of one An. arabiensis window: the wingbeat harmonics (horizontal lines) must drive the prediction", fontsize=10)
plt.tight_layout(); plt.savefig(f"{ROOT}/figures/05_training_views.png", dpi=150); plt.close(); print("ok")
