"""Self-contained Colab runner for the second half of the 2025-2026 Audio SSL experiments.
Downloads HumBugDB only (~4 GB, fast), runs the 5 runs in hpc/ssl26_colab.tsv,
saves results to Drive (if mounted) and prints a live summary table.

Usage in Colab:
  !python src/run_colab_ssl26.py --root /content/mosquito
"""
import argparse, json, os, shlex, shutil, subprocess, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/mosquito")
    ap.add_argument("--tsv", default="hpc/ssl26_colab.tsv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--drive_backup", default="/content/drive/MyDrive/DLProjectMosquito_ssl26")
    a = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(a.root, exist_ok=True)
    os.environ["MOSQ_ROOT"] = a.root

    # 1. Ensure HumBugDB is downloaded & indexed
    pq = os.path.join(a.root, "data/humbug_windows.parquet")
    if not os.path.exists(pq):
        print("=== Downloading HumBugDB only (~4 GB) ===", flush=True)
        subprocess.run([sys.executable, os.path.join(repo, "src/download_data.py"), "--root", a.root, "--humbug_only"], check=True)
    else:
        print("=== HumBugDB already ready at", pq, "===", flush=True)

    # 2. Run every experiment in hpc/ssl26_colab.tsv
    runs_dir = os.path.join(a.root, "results/runs")
    os.makedirs(runs_dir, exist_ok=True)
    tsv_path = os.path.join(repo, a.tsv)
    summary = []

    with open(tsv_path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    for line in lines:
        run_id, cmd_str = line.split("\t", 1)
        out_dir = os.path.join(runs_dir, run_id)
        fin = os.path.join(out_dir, "final.json")
        if not os.path.exists(fin):
            parts = shlex.split(cmd_str)
            script = os.path.join(repo, parts[0])
            cmd = [
                sys.executable, script, *parts[1:],
                "--epochs", "10", "--steps_per_epoch", "600", "--bs", "16",
                "--workers", str(a.workers), "--root", a.root, "--out", out_dir,
            ]
            print(f"\n=== START {run_id} ===", flush=True)
            subprocess.run(cmd, check=True)
        else:
            print(f"=== ALREADY DONE {run_id} ===", flush=True)

        if os.path.exists(fin):
            d = json.load(open(fin))
            tb = d["testB"]
            sw = d.get("sweep", {})
            row = {
                "run": run_id,
                "testB_pr": round(tb["pr_auc"], 4),
                "testB_roc": round(tb["roc_auc"], 4),
                "testB_ece": round(tb["ece"], 4),
                "testA_pr": round(d["testA"]["pr_auc"], 4),
                "m10_pr": round(sw.get("-10", {}).get("pr_auc", float("nan")), 4),
                "z0_pr": round(sw.get("0", {}).get("pr_auc", float("nan")), 4),
            }
            summary.append(row)
            print("RESULT:", json.dumps(row), flush=True)
            # Backup to Drive if mounted
            if os.path.isdir("/content/drive/MyDrive"):
                dst = os.path.join(a.drive_backup, run_id)
                os.makedirs(dst, exist_ok=True)
                for fn in os.listdir(out_dir):
                    if fn.endswith((".json", ".npz", ".pt")):
                        shutil.copy2(os.path.join(out_dir, fn), os.path.join(dst, fn))

    print("\n=== COLAB HALF COMPLETE ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
