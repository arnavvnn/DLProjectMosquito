"""Within-window harmonic-to-floor ratio (HFR) for mosquito windows, per experiment.

Recording gain differs between mosquito and background files, so comparing their
energies does not estimate SNR. Instead, inside each mosquito window: find f0 by a
harmonic sum over 250-900 Hz, take the mean power at harmonics k*f0 (k = 1..4, +/-1 bin)
and divide by the median power in the 250-3000 Hz band. Gain-invariant proxy for how
far the flight tone stands above the noise floor.
"""
import json, os, sys
import numpy as np, pandas as pd, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import audio_utils as au

ROOT = os.environ.get("MOSQ_ROOT", ".")
win = pd.read_parquet(f"{ROOT}/data/humbug_windows.parquet"); win = win[win.exists & (win.label == 1)]
win["exp_split"] = win.split + ": " + win.experiment
SR, NFFT = 8000, 2048
f = librosa.fft_frequencies(sr=SR, n_fft=NFFT); df_ = f[1] - f[0]
band = (f >= 250) & (f <= 3000)


def hfr(r):
    y = au.load_bandlimited(r.path, offset=r.offset, duration=au.WIN_S, out_sr=SR)
    p = (np.abs(librosa.stft(y, n_fft=NFFT, hop_length=512)) ** 2).mean(1)
    cand = f[(f >= 250) & (f <= 900)]
    hs = [sum(np.interp(k * c, f, p) for k in (1, 2, 3)) for c in cand]
    f0 = cand[int(np.argmax(hs))]
    harm = []
    for k in (1, 2, 3, 4):
        i = int(round(k * f0 / df_))
        if i + 1 < len(p): harm.append(p[i - 1:i + 2].max())
    return 10 * np.log10(np.mean(harm) / (np.median(p[band]) + 1e-12))


def _main():
  res = {}
  for e, g in win.groupby("exp_split"):
      g = g.sample(min(150, len(g)), random_state=0)
      v = [hfr(r) for r in g.itertuples()]
      res[e] = {"median_db": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)), "n": len(v), "values": v}
  order = sorted(res, key=lambda k: res[k]["median_db"])
  fig, ax = plt.subplots(figsize=(9, 4))
  ax.boxplot([res[k]["values"] for k in order], showfliers=False, vert=False)
  ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels(order, fontsize=8)
  ax.set_xlabel("harmonic-to-floor ratio of mosquito windows (dB)")
  ax.set_title("How far the wingbeat stands above the noise floor, by experiment")
  plt.tight_layout(); plt.savefig(f"{ROOT}/figures/07_humbug_hfr.png", dpi=150); plt.close()
  out = {k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}
  d = json.load(open(f"{ROOT}/results/eda_humbug_audio.json")); d.pop("inband_snr_db_by_experiment", None)
  d["harmonic_to_floor_db_by_experiment"] = out
  json.dump(d, open(f"{ROOT}/results/eda_humbug_audio.json", "w"), indent=1)
  print(json.dumps(out, indent=1))


if __name__ == "__main__":
    _main()
