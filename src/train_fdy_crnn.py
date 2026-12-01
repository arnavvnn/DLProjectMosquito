"""Frequency-Dynamic CRNN (FDY-CRNN) — Non-Transformer 3rd Backbone Family
(inspired by Hyeonuk Nam 2025, arXiv:2506.12785: Frequency Dynamic Convolutions for SED).

Designed as a clean, fast (~1.5M-param, ~5 min/run on GPU), scratch-trained non-Transformer
comparison backbone for HumBugDB Mosquito Detection (Supervised & Semi-Supervised SSL) with
identical data splits, evaluation metrics, temperature scaling, and multi-SNR sweeps to HF-AST.

Architecture:
  1. Frequency-Contrast residual filter (optional --lifter 1)
  2. 4-stage 2D CNN where stages 2..4 use Frequency-Dynamic Convolutions (K=4 basis kernels
     adaptively weighted per frequency bin!)
  3. 2-layer Bidirectional GRU across time frames
  4. Attention pooling over time -> binary logit

Supports:
  --task det   Supervised training (set --frac 1.0 for 100% or --frac 0.30 for 30% supervised)
  --task ssl   Semi-supervised training (--ssl_mode kl|sst) with clean-vs-noisy views
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_ast import raw_kaldi_fbank
from train_hf import HFViews, make_loader
from train_lora import humbug_tables
from train_final import EvalSet, kl_consistency, det_report, fit_temperature, SWEEP_SNRS
from train_ssl import split_labelled


class FDYConv2d(nn.Module):
    """Frequency-Dynamic 2D Convolution (Nam 2025): dynamically blends K basis 2D kernels
    separately for every frequency bin using time-pooled frequency attention."""

    def __init__(self, in_ch, out_ch, k_basis=4, kernel_size=3, padding=1):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.k_basis = k_basis
        self.attn = nn.Sequential(
            nn.Conv1d(in_ch, max(16, in_ch // 2), kernel_size=3, padding=1),
            nn.BatchNorm1d(max(16, in_ch // 2)),
            nn.GELU(),
            nn.Conv1d(max(16, in_ch // 2), k_basis, kernel_size=1),
        )
        self.basis = nn.Conv2d(in_ch, k_basis * out_ch, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        # x: (B, C, F, T)
        B, _, F_bins, T_frames = x.shape
        fp = x.mean(dim=-1)  # (B, C, F)
        b_out = self.basis(x).view(B, self.k_basis, self.out_ch, F_bins, T_frames)
        pi = F.softmax(self.attn(fp).float(), dim=1).to(b_out.dtype)  # (B, K, F)
        out = (b_out * pi.unsqueeze(2).unsqueeze(-1)).sum(dim=1)  # (B, out_ch, F, T)
        return F.gelu(self.bn(out))


class FDYCRNN(nn.Module):
    """Lightweight (~1.5M param) Frequency-Dynamic CRNN for mosquito detection."""

    def __init__(self, use_lifter=True, lifter_kernel=17, k_basis=4, drop=0.2):
        super().__init__()
        self.use_lifter = use_lifter
        self.lifter_kernel = lifter_kernel
        self.mean = -4.2677393
        self.std = 4.5689974
        if use_lifter:
            self.lifter_gamma = nn.Parameter(torch.tensor(0.25))

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),  # F: 128->64, T: 192->96
        )
        self.b2 = nn.Sequential(FDYConv2d(32, 64, k_basis=k_basis), nn.MaxPool2d((2, 2)), nn.Dropout2d(drop * 0.5))  # 32, 48
        self.b3 = nn.Sequential(FDYConv2d(64, 128, k_basis=k_basis), nn.MaxPool2d((2, 1)), nn.Dropout2d(drop * 0.5))  # 16, 48
        self.b4 = nn.Sequential(FDYConv2d(128, 128, k_basis=k_basis), nn.MaxPool2d((2, 1)), nn.Dropout2d(drop))  # 8, 48
        self.freq_pool = nn.Sequential(nn.Conv2d(128, 128, kernel_size=(8, 1), bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=drop)
        self.attn_pool = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(drop), nn.Linear(256, 1))

    def forward(self, wav):
        raw = raw_kaldi_fbank(wav, n_frames=192)
        feats = (raw - self.mean) / (2.0 * self.std)  # (B, T=192, F=128)
        if self.use_lifter:
            pad = self.lifter_kernel // 2
            sm = F.avg_pool1d(F.pad(feats, (pad, pad), mode="replicate"), kernel_size=self.lifter_kernel, stride=1)
            feats = feats + self.lifter_gamma.to(feats.dtype) * (feats - sm)
        x = feats.transpose(1, 2).unsqueeze(1)  # (B, 1, F=128, T=192)
        x = self.b4(self.b3(self.b2(self.stem(x))))  # (B, 128, 8, 48)
        x = self.freq_pool(x).squeeze(2).transpose(1, 2)  # (B, 48, 128)
        h, _ = self.gru(x.float())  # (B, 48, 256)
        w = F.softmax(self.attn_pool(h).squeeze(-1), dim=1)  # (B, 48)
        emb = (w.unsqueeze(-1) * h).sum(dim=1)  # (B, 256)
        z = self.head(emb).float()
        return z, emb


@torch.no_grad()
def eval_logits(model, ds, dev, workers, amp_dtype, bs=64):
    model.eval()
    Z, Y = [], []
    for x, y, _ in DataLoader(ds, bs, num_workers=workers):
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=amp_dtype):
            z, _ = model(x.to(dev))
        Z.append(z.float().cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Z)[:, 0], np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["det", "ssl"], required=True)
    ap.add_argument("--frac", type=float, default=0.30)
    ap.add_argument("--mu", type=int, default=2)
    ap.add_argument("--ssl_mode", choices=["kl", "sst"], default="kl")
    ap.add_argument("--lam_u", type=float, default=1.0)
    ap.add_argument("--lam_kl", type=float, default=1.0)
    ap.add_argument("--lifter", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps_per_epoch", type=int, default=400)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sweep_n", type=int, default=200)
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/final.json"):
        print("already finished:", a.out)
        return

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    trn, val, teA, teB, bg = humbug_tables(a.root)
    win = pd.read_parquet(f"{a.root}/data/humbug_windows.parquet")
    win = win[win.exists]
    bg_eval = win[win.bg_pool == "pool_eval"]
    tests = {"val": val, "testA": teA, "testB": teB}
    if a.limit:
        trn = trn.sample(min(len(trn), a.limit), random_state=0)
        tests = {k: v.groupby("label").head(max(2, a.limit // 8)) for k, v in tests.items()}
        a.sweep_n = min(a.sweep_n, max(2, a.limit // 8))

    split_info = None
    if a.frac < 1.0:
        lab, unl = split_labelled(trn, a.frac, a.seed)
        split_info = {
            "labelled_windows": len(lab),
            "labelled_recordings": int(lab.id.nunique()),
            "unlabelled_windows": len(unl),
            "unlabelled_recordings": int(unl.id.nunique()),
        }
    else:
        lab, unl = trn, trn.iloc[:0]

    dl_l = make_loader(HFViews(lab, bg, mix=True, return_parts=False), a.bs, a.steps_per_epoch * a.bs, a.workers)
    dl_u = (
        make_loader(HFViews(unl, bg, mix=True, return_parts=False), a.bs * a.mu, a.steps_per_epoch * a.bs * a.mu, a.workers)
        if a.task == "ssl" and len(unl) > 0
        else None
    )

    model = FDYCRNN(use_lifter=bool(a.lifter)).to(dev)
    print(f"FDY-CRNN task={a.task} frac={a.frac} ssl={a.ssl_mode} params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps_per_epoch, pct_start=0.08)

    sst_tau_g, sst_p_cls = 0.55, [0.55, 0.55]
    log = []
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        agg = []
        it_u = iter(dl_u) if dl_u is not None else None
        for x1, x2, _, _, y, _, _ in dl_l:
            x1, x2, y = x1.to(dev), x2.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=amp_dtype):
                z_all, _ = model(torch.cat([x1, x2], dim=0))
                z1, z2 = z_all.chunk(2)
                yy = torch.cat([y, y], dim=0).float()
                loss = F.binary_cross_entropy_with_logits(z_all.squeeze(-1), yy)
                if a.lam_kl > 0:
                    loss = loss + a.lam_kl * kl_consistency(z1, z2, True).mean()
                if it_u is not None:
                    u1, u2, _, _, _, _, _ = next(it_u)
                    u1, u2 = u1.to(dev), u2.to(dev)
                    with torch.no_grad():
                        zw, _ = model(u1)
                        pw = torch.sigmoid(zw.squeeze(-1))
                    zs, _ = model(u2)
                    if a.ssl_mode == "sst":
                        with torch.no_grad():
                            conf = torch.maximum(pw, 1.0 - pw)
                            pl = (pw >= 0.5).float()
                            sst_tau_g = 0.995 * sst_tau_g + 0.005 * float(conf.mean().item())
                            for ci in (0, 1):
                                cm = (pl == ci)
                                if cm.any():
                                    sst_p_cls[ci] = 0.995 * sst_p_cls[ci] + 0.005 * float(conf[cm].mean().item())
                            pm = max(sst_p_cls[0], sst_p_cls[1], 1e-6)
                            t0_c = float(np.clip(sst_tau_g * sst_p_cls[0] / pm, 0.50, 0.95))
                            t1_c = float(np.clip(sst_tau_g * sst_p_cls[1] / pm, 0.50, 0.95))
                            thr = torch.where(pl > 0.5, torch.full_like(pw, t1_c), torch.full_like(pw, t0_c))
                            mask_u = (conf >= thr).float()
                        with torch.autocast(device_type=dev.type, enabled=False):
                            lu = (F.binary_cross_entropy_with_logits(zs.float().squeeze(-1), pl, reduction="none") * mask_u).mean()
                    else:
                        lu = kl_consistency(zw, zs, True).mean()
                    loss = loss + a.lam_u * lu
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg.append(float(loss.detach()))
        res = {"epoch": ep, "loss": float(np.nanmean(agg)), "sec": time.time() - t0}
        if ep == a.epochs - 1 or ep % 5 == 4:
            zv, yv = eval_logits(model, EvalSet(tests["val"]), dev, a.workers, amp_dtype)
            res["val"] = det_report(zv, yv)
        print(json.dumps(res), flush=True)
        log.append(res)

    out = {"args": vars(a), "params": sum(p.numel() for p in model.parameters()), "log": log}
    if split_info is not None:
        out["split"] = split_info
    Z = {k: eval_logits(model, EvalSet(v), dev, a.workers, amp_dtype) for k, v in tests.items()}
    T = fit_temperature(*Z["val"], True)
    T = float(np.clip(T, 0.1, 20.0)) if np.isfinite(T) else 1.0
    out["temperature"] = T
    for k, (z, y) in Z.items():
        np.savez_compressed(f"{a.out}/preds_{k}.npz", z=z, y=y, id=tests[k].id.astype(str).values.astype("U"))
        out[k] = det_report(z, y)
        out[k + "_ts"] = det_report(z, y, T)
    sw = teA.sample(frac=1, random_state=0).groupby("label").head(a.sweep_n)
    out["sweep"] = {}
    for snr in SWEEP_SNRS + [None]:
        z, y = eval_logits(model, EvalSet(sw, bg_eval, snr, seed=1), dev, a.workers, amp_dtype)
        key = "clean" if snr is None else str(snr)
        out["sweep"][key] = det_report(z, y)
        np.savez_compressed(f"{a.out}/preds_sweep_{key}.npz", z=z, y=y, id=sw.id.astype(str).values.astype("U"))
    torch.save(model.state_dict(), f"{a.out}/model.pt")
    json.dump(out, open(f"{a.out}/final.json", "w"), indent=1)
    print("FINAL", json.dumps({k: out[k] for k in ("testA", "testB", "sweep")}), flush=True)


if __name__ == "__main__":
    main()
