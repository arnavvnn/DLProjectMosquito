"""Track 1: semi-supervised benchmark at 30% labels (HumBugDB detection, LoRA AST, H0 recipe).

Every arm shares the supervised part of H0 (clean + noise-mixed view of each labelled window, BCE on
both, no weighting; 10 epochs x 600 steps, batch 16, LoRA r 8, lr 3e-4, OneCycle; final epoch is
evaluated; temperature fitted on validation only). Arms differ only in what they do with the
unlabelled 70%:

  sup30      lower bound: labelled 30% only
  oracle     upper bound: 100% labelled (same code path; should reproduce det_h0)
  selftrain  Interspeech 2018 bootstrapping (arXiv:1810.06635): start from the sup30 adapter of the same
             seed; 3 iterations of: predict clean unlabelled windows, keep |p - 0.5| * 2 > thr
             (0.9, 0.8, 0.7), hard pseudo-label, fine-tune 3 x 600 steps on labelled + pseudo-labelled
  fixmatch   Sohn et al. 2020: weak = clean view (gain/shift), strong = noise-mixed view;
             mask = max(p, 1-p) >= tau (0.90); BCE(strong, hard pseudo-label) * mask; no SNR gating
  flexmatch  Zhang et al. 2021: FixMatch with curriculum pseudo-labelling, per-class threshold
             T_c = M(beta_c) tau, M(x) = x / (2 - x), beta_c = sigma_c / max(max_c sigma, N_unused)
  snrmatch   w(s) KL(stopgrad p_weak || p_strong), w(s) = sigmoid(0.4 (s - s0(t))), s0: 10 -> 0 dB
  klmatch    same with w = 1 (our best supervised regulariser, used as SSL)

Labelled / unlabelled split: by recording id, stratified by (experiment, label), a function of the seed
(identical for every arm within a seed). Pseudo-label diagnostics are logged per epoch and per SNR bin
of the strong view, using the (hidden) true labels of the unlabelled pool.

Writes <out>/final.json and <out>/preds_*.npz (z, y, id) in the format of train_final.py.
Resumes from <out>/ckpt.pt after preemption.
"""
import argparse, copy, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_final import Views, EvalSet, weighted_ce, kl_consistency, det_report, fit_temperature, logits, SWEEP_SNRS
from train_lora import ASTClassifier, humbug_tables, worker_init

ARMS = ["sup30", "oracle", "selftrain", "fixmatch", "flexmatch", "snrmatch", "klmatch", "fixkl", "meanteacher",
        "hardkl", "routed", "featkl"]
SSL_ARMS = ("fixmatch", "flexmatch", "snrmatch", "klmatch", "fixkl", "meanteacher", "hardkl", "routed", "featkl")
# Built on the 27 Nov findings (clean-view targets stay correct at low SNR; down-weighting noisy views hurts;
# hard labels win at -10 dB, soft KL on the unseen domain):
# hardkl: KL with the SNR weighting REVERSED (noisiest views weighted most), weights renormalised to mean 1 per batch.
# routed: hard FixMatch-style loss on views below --route_snr dB, soft KL on the rest.
# featkl: KL plus cosine consistency between clean and noisy pooled AST embeddings (weight --lam_f).
# fixkl: FixMatch hard pseudo-label loss on confident clips + KL consistency on all clips.
# meanteacher: KL consistency with the clean-view target from an EMA teacher (student is evaluated).
# --frac 1.0 with an SSL arm: every training window is labelled AND also used (labels ignored) as the unlabelled pool.
BIN_EDGES = [-5, 0, 5, 10]                      # strong-view SNR bins: <-5, -5..0, 0..5, 5..10, >=10 dB
BIN_NAMES = ["-10..-5", "-5..0", "0..5", "5..10", "10..20"]


def split_labelled(trn, frac, seed):
    """Labelled subset by recording id, stratified by (experiment, label); depends only on the seed."""
    rec = trn.groupby("id").agg(experiment=("experiment", "first"), label=("label", "max")).reset_index()
    rng = np.random.RandomState(1000 + seed); keep = []
    for _, g in rec.groupby(["experiment", "label"], sort=True):
        ids = np.sort(g.id.values); rng.shuffle(ids)
        keep.extend(ids[: max(1, int(round(frac * len(ids))))])
    m = trn.id.isin(set(keep))
    return trn[m].copy(), trn[~m].copy()


class IdxViews(Views):
    """Views that also returns the row index (FlexMatch needs a per-sample memory)."""
    def __getitem__(self, i):
        return (*super().__getitem__(i), i)


def loader(ds, bs, n, workers):
    return DataLoader(ds, bs, sampler=RandomSampler(ds, replacement=True, num_samples=n), num_workers=workers,
                      worker_init_fn=worker_init, drop_last=True, persistent_workers=workers > 0)


def wait_for(path, minutes):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 >= minutes * 60:
            sys.exit(f"dependency missing: {path}")
        print("waiting for", path, flush=True); time.sleep(60)


class Diag:
    """Pseudo-label quality per strong-view SNR bin (uses the true labels of the 'unlabelled' pool)."""
    def __init__(self):
        self.k = np.zeros((5, 6))   # n, mask (or weight) sum, PL correct, PL correct & masked, strong view correct, masked count

    def add(self, s, y, pl, mask, zs):
        b = np.digitize(s, BIN_EDGES)
        ok = (pl == y).astype(float); sc = ((zs > 0).astype(int) == y).astype(float)
        for j in range(5):
            m = b == j
            if m.any():
                self.k[j] += [m.sum(), mask[m].sum(), ok[m].sum(), (ok[m] * (mask[m] > 0)).sum(), sc[m].sum(), (mask[m] > 0).sum()]

    def report(self):
        out = {}
        for j, nm in enumerate(BIN_NAMES):
            n, ms, c, cm, sc, nm_ = self.k[j]
            if n == 0: continue
            out[nm] = {"n": int(n), "mask_rate": ms / n, "pl_acc": c / n, "pl_acc_masked": (cm / nm_ if nm_ else float("nan")),
                       "strong_acc": sc / n}
        t = self.k.sum(0)
        if t[0]:
            out["all"] = {"n": int(t[0]), "mask_rate": t[1] / t[0], "pl_acc": t[2] / t[0],
                          "pl_acc_masked": (t[3] / t[5] if t[5] else float("nan")), "strong_acc": t[4] / t[0]}
        return out


def make_opt(params, lr, total):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    return opt, torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)


def sup_step_loss(model, x1, x2, y, dev):
    z, _, _ = model(torch.cat([x1, x2])); z = z.float()
    yy = torch.cat([y, y]); return weighted_ce(z, yy, torch.ones(len(yy), device=dev), 0.0, True, 1)


def final_eval(model, a, tests, teA, bg_eval, dev, out):
    Z = {k: logits(model, EvalSet(v), dev, a.workers) for k, v in tests.items()}
    T = fit_temperature(*Z["val"], True); out["temperature"] = T
    for k, (z, y) in Z.items():
        np.savez_compressed(f"{a.out}/preds_{k}.npz", z=z, y=y, id=tests[k].id.astype(str).values.astype("U"))
        out[k] = det_report(z, y); out[k + "_ts"] = det_report(z, y, T)
    sw = teA.sample(frac=1, random_state=0).groupby("label").head(a.sweep_n)   # identical to train_final.py
    out["sweep"] = {}
    for snr in SWEEP_SNRS + [None]:
        z, y = logits(model, EvalSet(sw, bg_eval, snr, seed=1), dev, a.workers)
        key = "clean" if snr is None else str(snr)
        out["sweep"][key] = det_report(z, y)
        np.savez_compressed(f"{a.out}/preds_sweep_{key}.npz", z=z, y=y, id=sw.id.astype(str).values.astype("U"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--frac", type=float, default=0.30, help="labelled fraction of training recordings")
    ap.add_argument("--mu", type=int, default=2, help="unlabelled clips per labelled clip in a step")
    ap.add_argument("--lam_u", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999, help="mean-teacher EMA decay")
    ap.add_argument("--route_snr", type=float, default=0.0, help="routed: views below this SNR get the hard loss")
    ap.add_argument("--lam_f", type=float, default=1.0, help="featkl: weight of the embedding cosine term")
    ap.add_argument("--tau", type=float, default=0.90, help="FixMatch threshold / FlexMatch base threshold")
    ap.add_argument("--a", type=float, default=0.4); ap.add_argument("--s0_start", type=float, default=10.0)
    ap.add_argument("--s0_end", type=float, default=0.0)
    ap.add_argument("--st_thr", default="0.9,0.8,0.7", help="self-training confidence thresholds, one per iteration")
    ap.add_argument("--st_epochs", type=int, default=3, help="self-training fine-tuning epochs (x steps_per_epoch) per iteration")
    ap.add_argument("--sup_dir", default=None, help="sup30 run of the same seed (default: <runs>/ssl_sup30_s<seed>)")
    ap.add_argument("--wait_dep_min", type=float, default=0, help="minutes to wait for the sup30 adapter (parallel workers)")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--steps_per_epoch", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora_r", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap items per split")
    ap.add_argument("--sweep_n", type=int, default=200)
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/final.json"):
        print("already finished:", a.out); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trn, val, teA, teB, bg = humbug_tables(a.root)
    win = pd.read_parquet(f"{a.root}/data/humbug_windows.parquet"); win = win[win.exists]
    bg_eval = win[win.bg_pool == "pool_eval"]
    tests = {"val": val, "testA": teA, "testB": teB}
    if a.limit:
        trn = trn.sample(min(len(trn), a.limit), random_state=0)
        tests = {k: v.groupby("label").head(max(2, a.limit // 8)) for k, v in tests.items()}
        a.sweep_n = min(a.sweep_n, max(2, a.limit // 8))
    if a.arm == "oracle" or a.frac >= 1.0:
        lab, unl = trn, (trn.copy() if a.arm in SSL_ARMS else trn.iloc[:0])
    else:
        lab, unl = split_labelled(trn, a.frac, a.seed)
    if a.arm == "sup30": unl = unl.iloc[:0]
    info = {"labelled_windows": len(lab), "labelled_recordings": int(lab.id.nunique()), "labelled_pos": int(lab.label.sum()),
            "unlabelled_windows": len(unl), "unlabelled_recordings": int(unl.id.nunique()),
            "train_windows": len(trn), "train_recordings": int(trn.id.nunique()),
            "labelled_window_frac": len(lab) / len(trn)}
    print("split:", json.dumps(info), flush=True)

    model = ASTClassifier(1, a.lora_r).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = lambda: {k: v for k, v in model.state_dict().items() if "lora" in k or k.startswith(("head", "genus"))}
    print(f"arm={a.arm} trainable params: {sum(p.numel() for p in params):,} device={dev}", flush=True)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    ac = lambda: torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=torch.float16)
    out = {"args": vars(a), "split": info}
    ck = f"{a.out}/ckpt.pt"

    def save_ck(**kw):
        torch.save({"model": trainable(), "rng": torch.get_rng_state(), "np_rng": np.random.get_state(), **kw}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    def val_check(res):
        zv, yv = logits(model, EvalSet(tests["val"]), dev, a.workers); res["val"] = det_report(zv, yv); model.train()

    # ------------------------------------------------------------------ self-training (bootstrapping)
    if a.arm == "selftrain":
        sup = a.sup_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)), f"ssl_sup30_s{a.seed}")
        wait_for(f"{sup}/adapter.pt", a.wait_dep_min)
        sd = json.load(open(f"{sup}/final.json"))["split"]
        if sd["labelled_windows"] != info["labelled_windows"]:
            sys.exit(f"split mismatch with {sup}: {sd['labelled_windows']} vs {info['labelled_windows']} labelled windows")
        model.load_state_dict(torch.load(f"{sup}/adapter.pt", map_location=dev), strict=False)
        thrs = [float(t) for t in a.st_thr.split(",")]
        it0, log = 0, []
        if os.path.exists(ck):
            c = torch.load(ck, map_location=dev, weights_only=False)
            model.load_state_dict(c["model"], strict=False); it0, log = c["iter"] + 1, c["log"]
            torch.set_rng_state(c["rng"].cpu()); np.random.set_state(c["np_rng"]); print(f"resumed at iteration {it0}", flush=True)
        for it in range(it0, len(thrs)):
            z, yt = logits(model, EvalSet(unl), dev, a.workers); model.train()
            p = 1 / (1 + np.exp(-z)); keep = np.abs(p - 0.5) * 2 > thrs[it]; pl = (p > 0.5).astype(int)
            ps = unl[keep].copy(); ps["label"] = pl[keep]
            res = {"iter": it, "thr": thrs[it], "pseudo_n": int(keep.sum()), "pseudo_frac": float(keep.mean()),
                   "pseudo_acc": float((pl[keep] == yt[keep]).mean()) if keep.any() else float("nan"),
                   "pseudo_pos_rate": float(pl[keep].mean()) if keep.any() else float("nan"),
                   "pool_acc_all": float((pl == yt).mean())}
            print("selftrain pseudo-labels:", json.dumps(res), flush=True)
            ds = Views(pd.concat([lab, ps], ignore_index=True), bg)
            n_steps = a.st_epochs * a.steps_per_epoch
            dl = loader(ds, a.bs, n_steps * a.bs, a.workers)
            opt, sched = make_opt(params, a.lr, n_steps); model.train(); agg = []; t0 = time.time()
            for x1, x2, y, s, d in dl:
                x1, x2, y = x1.to(dev), x2.to(dev), y.to(dev)
                with ac(): loss = sup_step_loss(model, x1, x2, y, dev)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step(); agg.append(loss.item())
            res.update(loss=float(np.nanmean(agg)), sec=time.time() - t0); val_check(res)
            print(json.dumps(res), flush=True); log.append(res); save_ck(iter=it, log=log)
        out["log"] = log
    # ------------------------------------------------------------------ joint training (supervised / FixMatch / FlexMatch / KL)
    else:
        use_u = a.arm in SSL_ARMS
        dl_l = loader(Views(lab, bg), a.bs, a.steps_per_epoch * a.bs, a.workers)
        dl_u = loader(IdxViews(unl, bg), a.bs * a.mu, a.steps_per_epoch * a.bs * a.mu, a.workers) if use_u else None
        total = a.epochs * a.steps_per_epoch
        opt, sched = make_opt(params, a.lr, total)
        mem = torch.full((max(len(unl), 1),), -1, dtype=torch.long, device=dev)     # FlexMatch: last confident class per sample
        ema, ema_pairs = None, []
        if a.arm == "meanteacher":
            ema = copy.deepcopy(model).eval()
            for p_ in ema.parameters(): p_.requires_grad_(False)
            en = dict(ema.named_parameters())
            ema_pairs = [(n, en[n], p_) for n, p_ in model.named_parameters() if p_.requires_grad]
        ep0, step, log = 0, 0, []
        if os.path.exists(ck):
            c = torch.load(ck, map_location=dev, weights_only=False)
            model.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
            scaler.load_state_dict(c["scaler"]); ep0, step, log = c["epoch"] + 1, c["step"], c["log"]; mem = c["mem"].to(dev)
            if ema is not None and "ema" in c:
                with torch.no_grad():
                    for n, pe, _ in ema_pairs: pe.copy_(c["ema"][n].to(dev))
            torch.set_rng_state(c["rng"].cpu()); np.random.set_state(c["np_rng"]); print(f"resumed from epoch {ep0}", flush=True)
        y_unl = torch.tensor(unl.label.values if len(unl) else [0], device=dev)
        for ep in range(ep0, a.epochs):
            model.train(); t0 = time.time(); agg, aggu = [], []; diag = Diag()
            it_u = iter(dl_u) if use_u else None
            for x1, x2, y, s, d in dl_l:
                frac = min(1.0, step / (0.5 * total)); s0 = a.s0_start + frac * (a.s0_end - a.s0_start)
                x1, x2, y = x1.to(dev), x2.to(dev), y.to(dev)
                with ac():
                    if not use_u:
                        loss = sup_step_loss(model, x1, x2, y, dev); lu = torch.zeros((), device=dev)
                    else:
                        u1, u2, _, su, _, idx = next(it_u)
                        u1, u2, su, idx = u1.to(dev), u2.to(dev), su.to(dev).float(), idx.to(dev)
                        with torch.no_grad():
                            ow = (ema if ema is not None else model)(u1); zw = ow[0].float(); ew = ow[2].float()   # clean view -> target
                        z, _, emb = model(torch.cat([x1, x2, u2])); z = z.float()
                        B = len(y); zl, zs = z[: 2 * B], z[2 * B:]
                        yy = torch.cat([y, y]); loss = weighted_ce(zl, yy, torch.ones(2 * B, device=dev), 0.0, True, 1)
                        pw = torch.sigmoid(zw.squeeze(-1)); conf = torch.maximum(pw, 1 - pw); pl = (pw > 0.5).float()
                        if a.arm in ("fixmatch", "flexmatch", "fixkl"):
                            if a.arm in ("fixmatch", "fixkl"):
                                mask = (conf >= a.tau).float()
                            else:
                                cnt = torch.stack([(mem == c_).sum() for c_ in (0, 1)]).float()
                                beta = cnt / torch.maximum(cnt.max(), (mem == -1).sum().float()).clamp_min(1.0)
                                thr = a.tau * beta / (2 - beta)
                                mask = (conf >= thr[pl.long()]).float()
                                sel = conf > a.tau
                                if sel.any(): mem[idx[sel]] = pl[sel].long()
                            with torch.autocast(device_type=dev.type, enabled=False):
                                lu = (F.binary_cross_entropy_with_logits(zs.squeeze(-1).float(), pl, reduction="none") * mask).mean()
                            if a.arm == "fixkl":
                                lu = lu + kl_consistency(zw, zs, True).mean()
                        elif a.arm == "routed":
                            hard = (su < a.route_snr).float()
                            mask = torch.where(hard > 0, (conf >= a.tau).float(), torch.ones_like(hard))
                            with torch.autocast(device_type=dev.type, enabled=False):
                                bce = F.binary_cross_entropy_with_logits(zs.squeeze(-1).float(), pl, reduction="none")
                            lu = (mask * torch.where(hard > 0, bce, kl_consistency(zw, zs, True))).mean()
                        else:
                            w = torch.sigmoid(a.a * (su - s0)); w = torch.where(torch.isinf(su), torch.ones_like(w), w)
                            if a.arm == "hardkl":
                                w = torch.sigmoid(-a.a * (su - s0)); w = torch.where(torch.isinf(su), torch.zeros_like(w), w)
                                w = w / w.mean().clamp_min(1e-6)
                            mask = w if a.arm in ("snrmatch", "hardkl") else torch.ones_like(w)
                            lu = (mask * kl_consistency(zw, zs, True)).mean()
                            if a.arm == "featkl":
                                es = emb[2 * B:].float()
                                lu = lu + a.lam_f * (1 - F.cosine_similarity(es, ew.detach(), dim=-1)).mean()
                        loss = loss + a.lam_u * lu
                        diag.add(su.cpu().numpy(), y_unl[idx].cpu().numpy(), pl.cpu().numpy().astype(int),
                                 mask.detach().float().cpu().numpy(), zs.detach().squeeze(-1).cpu().numpy())
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step(); step += 1; agg.append(loss.item()); aggu.append(float(lu))
                if ema is not None:
                    d_ = min(a.ema, (1 + step) / (10 + step))
                    with torch.no_grad():
                        for _, pe, pm in ema_pairs: pe.mul_(d_).add_(pm.detach(), alpha=1 - d_)
            res = {"epoch": ep, "loss": float(np.nanmean(agg)), "loss_u": float(np.nanmean(aggu)), "nan_steps": int(np.isnan(agg).sum()),
                   "sec": time.time() - t0, "s0": s0}
            if use_u: res["pseudo"] = diag.report()
            if a.arm == "flexmatch":
                res["flex_class_counts"] = [int((mem == c_).sum()) for c_ in (0, 1)]; res["flex_unused"] = int((mem == -1).sum())
            if ep == a.epochs - 1 or ep % 3 == 2: val_check(res)
            print(json.dumps(res), flush=True); log.append(res)
            save_ck(opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep, step=step, log=log, mem=mem.cpu(),
                    ema={n: pe.detach().cpu() for n, pe, _ in ema_pairs})
        out["log"] = log

    out = final_eval(model, a, tests, teA, bg_eval, dev, out)
    torch.save(trainable(), f"{a.out}/adapter.pt")
    json.dump(out, open(f"{a.out}/final.json", "w"), indent=1)
    if os.path.exists(ck): os.remove(ck)
    print("FINAL", json.dumps({k: out[k] for k in ("testA", "testB", "sweep")}), flush=True)


if __name__ == "__main__":
    main()
