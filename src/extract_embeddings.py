"""Extract frozen AST embeddings for HumBugDB windows under different views.

Views:
  clean      band-limited to 8 kHz (0-4 kHz content), resampled to 16 kHz
  native     no band-limiting (keeps up to 8 kHz): shortcut ablation only
  noisy      clean + real training background at a random in-band SNR in [-10, 20] dB,
             then out-of-band replacement (p=0.5) and channel colouring (p=0.5)
  sweep@S    clean + held-out background at fixed in-band SNR S (robustness curves)

Embedding = mean of AST patch tokens (768-d) and CLS token (768-d), stored separately.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(__file__))
from ast_short import load_ast_short
import audio_utils as au

ROOT = os.environ.get("MOSQ_ROOT", ".")
N = int(au.WIN_S * au.SR_MODEL)
torch.set_num_threads(2)


def window_audio(row, native=False):
    if native:
        y = au.load_native(row.path)
        s = int(row.offset * au.SR_MODEL)
        return au.fix_length(y[s:s + N], N)
    y = au.load_bandlimited(row.path, offset=row.offset, duration=au.WIN_S)
    return au.fix_length(y, N)


class BgPool:
    def __init__(self, win, pool, seed):
        self.w = win[win.bg_pool == pool].reset_index(drop=True)
        self.rng = np.random.RandomState(seed)

    def draw(self):
        r = self.w.iloc[self.rng.randint(len(self.w))]
        return window_audio(r)


def embed(fe, model, wavs):
    inp = fe(wavs, sampling_rate=au.SR_MODEL, return_tensors="pt")
    with torch.inference_mode():
        h = model(**inp).last_hidden_state
    return h[:, 2:].mean(1).numpy(), h[:, 0].numpy()


def run_chunk(windows, view, out, seed=0, bs=16, snr=None):
    fe, model = load_ast_short(192)
    win_all = pd.read_parquet(f"{ROOT}/data/humbug_windows.parquet")
    rng = np.random.RandomState(seed)
    pool = BgPool(win_all, "pool_eval" if view.startswith("sweep") else "pool_train", seed + 1)
    M, C, S = [], [], []
    batch, snrs = [], []
    t0 = time.time()
    for i, r in enumerate(windows.itertuples()):
        x = window_audio(r, native=(view == "native"))
        s = np.nan
        if view == "noisy":
            s = rng.uniform(-10, 20)
            b = pool.draw()
            x = au.mix_at_inband_snr(x, b, s)
            if rng.rand() < 0.5:
                x = au.out_of_band_replace(x, pool.draw(), rng=rng)
            if rng.rand() < 0.5:
                x = au.channel_colour(x, rng=rng)
        elif view.startswith("sweep"):
            s = float(snr)
            x = au.mix_at_inband_snr(x, pool.draw(), s)
        batch.append(x); snrs.append(s)
        if len(batch) == bs or i == len(windows) - 1:
            m, c = embed(fe, model, batch)
            M.append(m); C.append(c); S += snrs
            batch, snrs = [], []
            if len(S) % (bs * 25) == 0:
                el = time.time() - t0
                print(f"{view} {len(S)}/{len(windows)} {el/len(S):.3f}s/clip", flush=True)
    np.savez_compressed(out, mean=np.concatenate(M), cls=np.concatenate(C), snr=np.array(S),
                        label=windows.label.values, experiment=windows.experiment.values,
                        id=windows.id.values, offset=windows.offset.values)
    print("saved", out, time.time() - t0)


def _job(args):
    w, view, out, seed, snr = args
    run_chunk(w, view, out, seed=seed, snr=snr)
    return out


def run(windows, view, out, seed=0, snr=None, chunk=600):
    """Process in chunks, each in a fresh process (the per-clip pipeline leaks memory)."""
    import multiprocessing as mp
    if os.path.exists(out):
        print("exists", out); return
    parts = []
    jobs = [(windows.iloc[i:i + chunk].reset_index(drop=True), view, f"{out}.part{i // chunk}.npz", seed * 1000 + i // chunk, snr)
            for i in range(0, len(windows), chunk)]
    ctx = mp.get_context("spawn")
    for j in jobs:
        if os.path.exists(j[2]): continue
        pr = ctx.Process(target=_job, args=(j,)); pr.start(); pr.join()
        if pr.exitcode != 0: raise RuntimeError(f"chunk failed: {j[2]}")
        print("chunk done", j[2], flush=True)
    zs = [np.load(j[2], allow_pickle=True) for j in jobs]
    np.savez_compressed(out, **{k: np.concatenate([z[k] for z in zs]) for k in zs[0].files})
    for j in jobs: os.remove(j[2])
    print("saved", out, len(windows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)      # train | testA | testB | sweepA
    ap.add_argument("--view", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snr", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from humbug_index import sample_train
    win = pd.read_parquet(f"{ROOT}/data/humbug_windows.parquet")
    if a.set == "train":
        w = sample_train(win, 450, seed=0)
    elif a.set == "sweepA":
        t = win[win.split == "testA"].sample(frac=1.0, random_state=0)
        w = t.groupby("label").head(200).reset_index(drop=True)
    else:
        w = win[win.split == a.set].reset_index(drop=True)
    if a.limit:
        w = w.head(a.limit)
    os.makedirs(f"{ROOT}/data/emb", exist_ok=True)
    tag = a.view if a.snr is None else f"{a.view}{int(a.snr)}"
    run(w, a.view, f"{ROOT}/data/emb/{a.set}_{tag}_s{a.seed}.npz", seed=a.seed, snr=a.snr)
