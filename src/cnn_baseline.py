"""From-scratch log-mel CNN baseline for HumBugDB mosquito event detection.

Reproduces the HumBugDB "Feature B" input: 8 kHz audio, 128 mel bands, n_fft 2048,
hop 512 (64 ms), 30 frames = 1.92 s windows, per-window normalisation. Model: a small
4-block CNN (the published model is a Bayesian CNN with MC dropout; we keep dropout at
test time with 10 samples to mirror that). Official split; non-overlapping windows.
Two variants: --native keeps the original sample rate before the mel transform
(so 44.1 kHz training audio is NOT band-limited) to measure the sample-rate shortcut.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, soundfile as sf, librosa, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.environ.get("MOSQ_ROOT", ".")
torch.set_num_threads(2)


def feats(rows, native=False):
    X = []
    cache = {}
    for r in rows.itertuples():
        if r.path not in cache:
            cache.clear()
            y, sr = sf.read(r.path, dtype="float32")
            if y.ndim > 1: y = y.mean(1)
            if not native and sr != 8000:
                y = librosa.resample(y, orig_sr=sr, target_sr=8000, res_type="soxr_hq"); sr = 8000
            cache[r.path] = (y, sr)
        y, sr = cache[r.path]
        s = int(r.offset * sr); seg = y[s:s + int(1.92 * sr)]
        if native and sr != 8000:   # keep >4 kHz energy: compute mel at native rate, 128 bands to sr/2
            m = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=128, n_fft=int(2048 * sr / 8000), hop_length=int(512 * sr / 8000))
        else:
            m = librosa.feature.melspectrogram(y=seg, sr=8000, n_mels=128, n_fft=2048, hop_length=512)
        m = librosa.power_to_db(m)[:, :30]
        if m.shape[1] < 30: m = np.pad(m, ((0, 0), (0, 30 - m.shape[1])), mode="edge")
        X.append(((m - m.mean()) / (m.std() + 1e-6)).astype(np.float32))
    return np.stack(X)


class CNN(nn.Module):
    def __init__(self, p=0.2):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(p))
        self.f = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 64))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(64 * 8 * 1, 1))
    def forward(self, x): return self.h(self.f(x.unsqueeze(1)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--native", action="store_true")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    win = pd.read_parquet(f"{ROOT}/data/humbug_windows.parquet"); win = win[win.exists]
    tag = "native" if a.native else "band"
    cache = f"{ROOT}/data/emb/cnnfeat_{tag}.npz"
    tr = win[win.split == "train"].sort_values(["path", "offset"])
    teA = win[win.split == "testA"].sort_values(["path", "offset"]); teB = win[win.split == "testB"].sort_values(["path", "offset"])
    if os.path.exists(cache):
        z = np.load(cache); Xtr, Xa, Xb = z["tr"], z["a"], z["b"]
    else:
        t = time.time(); Xtr = feats(tr, a.native); Xa = feats(teA, False); Xb = feats(teB, False)
        np.savez(cache, tr=Xtr, a=Xa, b=Xb); print("features", time.time() - t, flush=True)
    ytr = tr.label.values.astype(np.float32)
    # class-balanced sampling weights
    w = np.where(ytr == 1, 0.5 / ytr.mean(), 0.5 / (1 - ytr.mean()))
    m = CNN(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(ytr), replacement=True)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), 128, sampler=sampler)
    for ep in range(a.epochs):
        m.train(); L = []
        for x, y in dl:
            loss = nn.functional.binary_cross_entropy_with_logits(m(x).squeeze(-1), y)
            opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
        print(ep, np.mean(L), flush=True)
    res = {"variant": tag, "seed": a.seed}
    m.eval()    # MC dropout, 10 samples (mirrors the Bayesian CNN evaluation); BatchNorm stays in eval
    for mod in m.modules():
        if isinstance(mod, nn.Dropout): mod.train()
    for k, X, y in (("testA", Xa, teA.label.values), ("testB", Xb, teB.label.values)):
        with torch.no_grad():
            p = np.mean([torch.sigmoid(torch.cat([m(torch.from_numpy(X[i:i + 512])) for i in range(0, len(X), 512)])).squeeze(-1).numpy()
                         for _ in range(10)], 0)
        res[k] = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    print(json.dumps(res))
    os.makedirs(f"{ROOT}/results/cnn", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/cnn/{tag}_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
