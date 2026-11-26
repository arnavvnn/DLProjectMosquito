"""Build the 1.92 s window index for HumBugDB mosquito event detection (MED).

Official split (HumBugDB main.ipynb): Test A = Tanzania field (bednet, phone),
Test B = UK culture (noisy home cage), Train = everything else.
Training windows are non-overlapping here (the paper used a 0.32 s stride;
non-overlapping windows are enough for frozen-embedding probes and keep CPU cost low).
Training background files are split by file into a pool for view-2 mixing
(pool_train) and a held-out pool for test-time SNR sweeps (pool_eval).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.environ.get("MOSQ_ROOT", ".")
AUDIO = f"{ROOT}/data/humbug_audio"
W = 1.92


def build(seed=0):
    df = pd.read_csv(f"{ROOT}/data/raw/neurips_2021_zenodo_0_0_1.csv")
    df["mic_type"] = df["mic_type"].str.lower()
    df["label"] = (df["sound_type"] == "mosquito").astype(int)
    df["experiment"] = df["country"] + "/" + df["location_type"] + "/" + df["mic_type"]
    testA = (df.country == "Tanzania") & (df.location_type == "field")
    testB = (df.country == "UK") & (df.location_type == "culture")
    df["split"] = np.where(testA, "testA", np.where(testB, "testB", "train"))
    df["path"] = AUDIO + "/" + df["id"].astype(str) + ".wav"
    df["exists"] = df.path.map(os.path.exists)

    rng = np.random.RandomState(seed)
    bg_files = df[(df.split == "train") & (df.label == 0)].id.unique()
    rng.shuffle(bg_files)
    eval_bg = set(bg_files[: len(bg_files) // 5])
    df["bg_pool"] = np.where((df.split == "train") & (df.label == 0),
                             np.where(df.id.isin(eval_bg), "pool_eval", "pool_train"), "")

    rows = []
    for r in df.itertuples():
        n = int(np.floor(r.length / W))
        for k in range(n):
            rows.append((r.id, r.path, k * W, r.label, r.split, r.experiment, r.sample_rate,
                         r.species if isinstance(r.species, str) else "", r.bg_pool, r.exists))
    win = pd.DataFrame(rows, columns=["id", "path", "offset", "label", "split", "experiment",
                                      "sample_rate", "species", "bg_pool", "exists"])
    win.to_parquet(f"{ROOT}/data/humbug_windows.parquet")
    return df, win


def sample_train(win, n_per_cell=450, seed=0):
    """Balanced training subsample: up to n_per_cell windows per (experiment, label),
    excluding the held-out evaluation background files."""
    tr = win[(win.split == "train") & (win.bg_pool != "pool_eval")]
    tr = tr.sample(frac=1.0, random_state=seed)
    return tr.groupby(["experiment", "label"]).head(n_per_cell).reset_index(drop=True)


if __name__ == "__main__":
    df, win = build()
    print(win.groupby(["split", "label"]).size())
    s = sample_train(win)
    print(s.groupby(["experiment", "label"]).size(), len(s))
