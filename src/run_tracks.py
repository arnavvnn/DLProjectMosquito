"""Run the whole Track 1 + Track 2 grid on ONE machine with a GPU (Linux or Windows), in priority order,
then build the figures and results/VIVA_COMPLETE_FINDINGS.md. Finished runs are skipped, so it can be re-launched
at any time; a failed run is logged and the queue moves on.

  python src/run_tracks.py                      # everything (seed 0 of every arm first, then seeds 1, 2)
  python src/run_tracks.py --seeds 0            # one seed only
  python src/run_tracks.py --smoke              # tiny end-to-end check (a few minutes), writes to results/smoke_tracks
  python src/run_tracks.py --dry_run            # print the queue

Estimated time on one RTX PRO 6000: noise VAE ~10-20 min; per seed ~3 h (sup30, oracle, vae_cond ~12 min each,
selftrain ~20 min, fixmatch / flexmatch / snrmatch / klmatch ~30-40 min each).
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ORDER = ["sup30", "oracle", "vae_cond", "klmatch", "fixmatch", "snrmatch", "flexmatch", "selftrain"]


def queue(seeds):
    Q = [("noise_vae", "noise_vae.py", [])]
    for s in seeds:
        for arm in ORDER:
            if arm == "vae_cond":
                Q.append((f"vae_cond_s{s}", "train_vae_classifier.py", ["--seed", str(s)]))
            else:
                Q.append((f"ssl_{arm}_s{s}", "train_ssl.py", ["--arm", arm, "--seed", str(s)]))
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--runs", default=None, help="output folder (default results/runs, or results/smoke_tracks with --smoke)")
    ap.add_argument("--only", default=None, help="comma-separated run ids or prefixes to run")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_analysis", action="store_true")
    a = ap.parse_args()
    runs = a.runs or os.path.join(ROOT, "results", "smoke_tracks" if a.smoke else "runs"); os.makedirs(runs, exist_ok=True)
    common = ["--workers", str(a.workers)]
    if a.smoke:
        common += ["--limit", "48", "--epochs", "1", "--steps_per_epoch", "3", "--bs", "4", "--sweep_n", "4",
                   "--st_epochs", "1", "--vae_epochs", "2"]
    else:
        common += ["--epochs", "10", "--steps_per_epoch", "600", "--bs", "16"]
    Q = queue([int(s) for s in a.seeds.split(",")])
    if a.only:
        keys = a.only.split(","); Q = [q for q in Q if any(q[0].startswith(k) for k in keys)]
    env = dict(os.environ, MOSQ_ROOT=os.environ.get("MOSQ_ROOT", ROOT), PYTHONUNBUFFERED="1")
    t_all = time.time(); status = []
    for rid, script, args in Q:
        out = os.path.join(runs, rid); cmd = [sys.executable, os.path.join(HERE, script), *args, *common, "--out", out]
        if script == "train_vae_classifier.py":                      # train_final.py does not know these flags
            cmd = strip(cmd, ["--st_epochs", "--vae_epochs"])
        if script == "train_ssl.py":
            cmd = strip(cmd, ["--vae_epochs"])
        if script == "noise_vae.py" and not a.smoke:
            cmd = strip(cmd, ["--epochs", "--steps_per_epoch", "--bs"])
        if os.path.exists(os.path.join(out, "final.json")) and (script != "train_vae_classifier.py" or '"reliance"' in open(os.path.join(out, "final.json")).read()):
            status.append((rid, "done (skipped)")); continue
        print(f"=== {time.strftime('%H:%M:%S')} START {rid}: {' '.join(cmd[1:])}", flush=True)
        if a.dry_run: status.append((rid, "dry run")); continue
        t0 = time.time()
        with open(out + ".log", "a") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        ok = os.path.exists(os.path.join(out, "final.json"))
        status.append((rid, f"{'OK' if ok else 'FAILED rc=%d' % rc} in {(time.time()-t0)/60:.1f} min"))
        print(f"=== {time.strftime('%H:%M:%S')} END {rid}: {status[-1][1]}" + ("" if ok else f"  (see {out}.log)"), flush=True)
    print("\n".join(f"{r}: {s}" for r, s in status)); print(f"total {(time.time()-t_all)/60:.1f} min")
    if not a.dry_run and not a.no_analysis:
        fig = os.path.join(ROOT, "figures" if not a.smoke else "results/smoke_tracks/figures")
        doc = os.path.join(ROOT, "results", "VIVA_COMPLETE_FINDINGS.md" if not a.smoke else "smoke_tracks/VIVA_COMPLETE_FINDINGS.md")
        subprocess.call([sys.executable, os.path.join(HERE, "analyze_tracks.py"), "--runs", runs, "--figs", fig, "--doc", doc,
                         "--h0_runs", os.path.join(ROOT, "results", "runs")], cwd=ROOT, env=env)


def strip(cmd, flags):
    out, skip = [], False
    for c in cmd:
        if skip: skip = False; continue
        if c in flags: skip = True; continue
        out.append(c)
    return out


if __name__ == "__main__":
    main()
