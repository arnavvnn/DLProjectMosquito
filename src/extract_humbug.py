"""Extract a HumBugDB zip part, storing 44.1 kHz files at 16 kHz int16 (keeps 0-8 kHz,
which is all the pipeline uses) to save disk. Original sample rates stay in the metadata."""
import sys, zipfile, io, os
import numpy as np, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
OUT = os.path.join(os.environ.get("MOSQ_ROOT", "."), "data/humbug_audio")

def conv(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr > 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="soxr_hq"); sr = 16000
    sf.write(path, y, sr, subtype="PCM_16")
    return sr

if __name__ == "__main__":
    z = zipfile.ZipFile(sys.argv[1])
    names = [n for n in z.namelist() if n.endswith(".wav")]
    for n in names:
        with z.open(n) as f, open(os.path.join(OUT, os.path.basename(n)), "wb") as g: g.write(f.read())
    paths = [os.path.join(OUT, os.path.basename(n)) for n in names]
    with ProcessPoolExecutor(2) as ex: srs = list(ex.map(conv, paths, chunksize=8))
    print(sys.argv[1], len(paths), "files; rates", {s: srs.count(s) for s in set(srs)})
