"""Download and prepare all datasets (run once on Colab / Kaggle / a laptop).

  python src/download_data.py --root /content/mosquito

HumBugDB v0.0.1 (Zenodo 4904800, CC BY 4.0, 4.1 GB) -> data/humbug_audio (44.1 kHz files
stored at 16 kHz to save disk; the pipeline only uses 0-4 kHz).
BioDCASE 2026 CD-MSC development set (Zenodo 20478577, CC BY 4.0, 3.8 GB) -> data/cdmsc.
ESC-50 (CC BY-NC) -> data/esc50 (background pool for the species task; insects class removed).
Every archive is checked against its Zenodo md5 before extraction.
"""
import argparse, hashlib, os, subprocess, sys, zipfile
import urllib.request

HB = [("humbugdb_neurips_2021_%d.zip" % i, m) for i, m in
      [(1, "888d315776833ab3ed3065a2cac3c15e"), (2, "93012a495d9cbcc4a549459c8acaf6a4"),
       (3, "84931b88c31189e3864094e3b3aa9bea"), (4, "5312bb0c33b3e2b85126ae6eb205f4b6")]]
HB_CSV = ("neurips_2021_zenodo_0_0_1.csv", "b93f185c437fd07eb29185e3539c7fc0")
CD = ("Development_data.zip", "dbf35b9066e82cdee5461fca138f4986")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def get(url, dst, want):
    if not (os.path.exists(dst) and md5(dst) == want):
        print("downloading", url, flush=True)
        subprocess.run(["curl", "-sS", "-L", "-C", "-", "--retry", "5", "-o", dst, url], check=True)
    assert md5(dst) == want, f"md5 mismatch for {dst}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True)
    ap.add_argument("--keep_zips", action="store_true")
    ap.add_argument("--humbug_only", action="store_true", help="skip CD-MSC & ESC-50 (fast setup for HumBugDB SSL runs)")
    a = ap.parse_args()
    raw = os.path.join(a.root, "data/raw"); os.makedirs(raw, exist_ok=True)
    os.environ["MOSQ_ROOT"] = a.root
    get(f"https://zenodo.org/api/records/4904800/files/{HB_CSV[0]}/content", f"{raw}/{HB_CSV[0]}", HB_CSV[1])
    audio = os.path.join(a.root, "data/humbug_audio"); os.makedirs(audio, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for name, m in HB:
        dst = f"{raw}/{name}"
        get(f"https://zenodo.org/api/records/4904800/files/{name}/content", dst, m)
        subprocess.run([sys.executable, os.path.join(here, "extract_humbug.py"), dst], check=True)
        if not a.keep_zips: os.remove(dst)
    if not a.humbug_only:
        dst = f"{raw}/{CD[0]}"
        get(f"https://zenodo.org/api/records/20478577/files/{CD[0]}/content", dst, CD[1])
        with zipfile.ZipFile(dst) as z:
            z.extractall(os.path.join(a.root, "data/cdmsc"), [n for n in z.namelist() if not n.startswith("__MACOSX")])
        if not a.keep_zips: os.remove(dst)
        esc = os.path.join(a.root, "data/esc50/repo")
        if not os.path.exists(esc):
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/karolpiczak/ESC-50", esc], check=True)
        import pandas as pd
        m = pd.read_csv(f"{esc}/meta/esc50.csv"); m = m[m.category != "insects"]
        pd.DataFrame({"path": esc + "/audio/" + m.filename, "label": 0, "category": m.category, "fold": m.fold}) \
            .to_parquet(os.path.join(a.root, "data/esc50_bg.parquet"))
    subprocess.run([sys.executable, os.path.join(here, "humbug_index.py")], check=True)
    print("all datasets ready under", a.root)


if __name__ == "__main__":
    main()
