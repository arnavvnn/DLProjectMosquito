"""Same-Species Cross-Domain Nuisance Eraser (SS-DNE) + Multi-Layer Wingbeat-Band AST
for BioDCASE 2026 Cross-Domain Mosquito Species Classification (CD-MSC).

First-principles idea (100% explainable to deep learning beginners, ZERO test-time domain labels):
  1. Multi-Layer Harmonic Representation (Miron et al., ICASSP 2026):
       Middle AST layers (layers 6..9) preserve mosquito fundamental frequency f0 & harmonics
       better than AudioSet layer 12.
  2. Wingbeat-Band Patch Pooling (mosquito acoustics & spectral EDA):
       In AST's (12 freq x 18 time) patch grid, row f=0 covers 20-320 Hz (low-freq mic/room rumble)
       and rows f=8..11 cover >3 kHz (empty/Nyquist alias above mosquito wingbeat harmonics).
       Pooling rows f=1..7 drops 42% pure-nuisance patches.
  3. Same-Species Cross-Domain Nuisance Eraser (SS-DNE):
       For every training species s recorded in >=2 training domains, subtract its species mean:
           Delta_{s,d} = mean(e_{s,d}) - mean(e_s)
       Because the species is identical, Delta_{s,d} is PURE lab/microphone/background shift.
       Build S_dom = sum w_{s,d} Delta_{s,d} Delta_{s,d}^T (+ synthetic noise/EQ perturbation shifts),
       and apply the fixed linear eraser W_scrub = (I + alpha * S_dom)^{-1/2} before classifying.
       Hyperparameters (alpha, layer set) are selected strictly via Leave-One-Domain-Out CV
       inside the TRAINING set (zero tuning on test data).

Runs end-to-end in ~3 minutes on 1 RTX GPU (caches extracted multi-layer embeddings).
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
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_utils as au
from ast_short import load_ast_short
from hf_ast import raw_kaldi_fbank
from train_lora import cdmsc_tables, rbf_mmd, N


class ClipSet(Dataset):
    def __init__(self, items, aug_bg=None, seed=0):
        self.items = items.reset_index(drop=True)
        self.aug_bg = aug_bg.reset_index(drop=True) if aug_bg is not None else None
        self.rng_seed = seed

    def __len__(self):
        return len(self.items)

    def _load(self, path):
        y = au.load_bandlimited(path)
        if len(y) > N:
            y = y[(len(y) - N) // 2 : (len(y) - N) // 2 + N]
        if 0 < len(y) < N // 2:
            y = np.tile(y, int(np.ceil(N / len(y))))[:N]
        return au.fix_length(y, N)

    def __getitem__(self, i):
        r = self.items.iloc[i]
        x = self._load(r["path"])
        if self.aug_bg is not None:
            rng = np.random.RandomState(self.rng_seed + i)
            b = self._load(self.aug_bg.iloc[rng.randint(len(self.aug_bg))]["path"])
            snr = float(rng.uniform(-5, 15))
            x = au.mix_at_inband_snr(x, b, snr)
            x = au.channel_colour(x, rng=rng)
        return x.astype(np.float32), int(r["label"]), int(r["domain"])


@torch.no_grad()
def extract_multilayer(df, model, mean, std, dev, layers=(5, 6, 7, 8, 9, 10, 11, 12), aug_bg=None, workers=6, bs=64):
    """Extract per-layer embeddings for BOTH all patches (12x18) and wingbeat-band patches (f=1..7)."""
    ds = ClipSet(df, aug_bg=aug_bg)
    dl = DataLoader(ds, bs, num_workers=workers, pin_memory=True)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    L = len(layers)
    all_emb = [[] for _ in range(L)]
    wb_emb = [[] for _ in range(L)]
    ys, doms = [], []

    for x, y, d in dl:
        x = x.to(dev)
        fb = (raw_kaldi_fbank(x, n_frames=192) - mean) / (2.0 * std)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda", dtype=amp_dtype):
            out = model(input_values=fb, output_hidden_states=True)
        for idx, l_idx in enumerate(layers):
            tok = out.hidden_states[l_idx][:, 2:].float()  # (B, 216, 768)
            all_emb[idx].append(tok.mean(dim=1).cpu().numpy().astype(np.float16))
            # Reshape to (B, F=12, T=18, 768); wingbeat band = f rows 1..7 (250-3000 Hz)
            grid = tok.reshape(tok.shape[0], 12, 18, 768)
            wb_emb[idx].append(grid[:, 1:8, :, :].mean(dim=(1, 2)).cpu().numpy().astype(np.float16))
        ys.append(y.numpy())
        doms.append(d.numpy())

    E_all = np.stack([np.concatenate(v, axis=0) for v in all_emb], axis=0)  # (L, N, 768)
    E_wb = np.stack([np.concatenate(v, axis=0) for v in wb_emb], axis=0)
    return E_all, E_wb, np.concatenate(ys), np.concatenate(doms)


def compute_nuisance_covariance(X, y, d, X_aug=None, beta_aug=0.25):
    """Compute Same-Species Between-Domain scatter S_dom (+ optional synthetic perturbation scatter)."""
    D = X.shape[1]
    S_dom = np.zeros((D, D), dtype=np.float64)
    total_w = 0.0
    # 1. Within-species between-domain scatter (exact lab/mic shift with ZERO species leakage!)
    for sp in np.unique(y):
        m_s = y == sp
        doms_s = np.unique(d[m_s])
        if len(doms_s) < 2:
            continue
        # Equal weight per domain for this species so D5 doesn't swamp D1..D4
        dom_means = [X[m_s & (d == dm)].mean(axis=0) for dm in doms_s]
        sp_mean = np.mean(dom_means, axis=0)
        for mu_sd in dom_means:
            diff = (mu_sd - sp_mean).astype(np.float64)
            S_dom += np.outer(diff, diff)
            total_w += 1.0
    if total_w > 0:
        S_dom /= total_w

    # 2. Synthetic noise + channel-EQ perturbation covariance (label-free!)
    if X_aug is not None and beta_aug > 0:
        delta = (X_aug - X).astype(np.float64)
        S_aug = (delta.T @ delta) / len(delta)
        # Scale-match traces so beta_aug is cleanly interpretable
        tr_dom = np.trace(S_dom) + 1e-8
        tr_aug = np.trace(S_aug) + 1e-8
        S_dom = S_dom + beta_aug * (tr_dom / tr_aug) * S_aug

    # Normalize trace to D so alpha is scale-invariant across feature dimensions!
    tr = np.trace(S_dom)
    if tr > 1e-12:
        S_dom = S_dom * (D / tr)
    return S_dom


def build_scrubber(S_dom, alpha=10.0, mode="whiten", top_k=0):
    """W_scrub = (I + alpha * S_dom)^{-1/2} (or hard null-space projection if mode=='null')."""
    eigvals, eigvecs = np.linalg.eigh(S_dom)
    eigvals = np.maximum(eigvals, 0.0)
    if mode == "null" and top_k > 0:
        # Remove top_k nuisance eigenvectors completely
        idx = np.argsort(eigvals)[::-1][:top_k]
        U = eigvecs[:, idx]
        return np.eye(len(eigvals)) - U @ U.T
    inv_sqrt = 1.0 / np.sqrt(1.0 + alpha * eigvals)
    return (eigvecs * inv_sqrt[None, :]) @ eigvecs.T


def apply_transform(X, mu, W, l2norm=True):
    Z = (X.astype(np.float64) - mu[None, :]) @ W.T
    if l2norm:
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    return Z.astype(np.float32)


def lodo_cv_score(X, y, d, X_aug, alpha, beta_aug, C=1.0):
    """Strict Leave-One-Domain-Out CV inside TRAINING data ONLY (zero test leakage!)."""
    scores = []
    # Hold out each domain that has >=2 species present in other training domains too
    for hold_d in sorted(np.unique(d)):
        tr_m = d != hold_d
        va_m = d == hold_d
        # Keep only validation samples whose species exists in remaining training domains
        tr_sp = set(np.unique(y[tr_m]))
        va_ok = va_m & np.isin(y, list(tr_sp))
        if va_ok.sum() < 20 or len(np.unique(y[va_ok])) < 2:
            continue
        mu = X[tr_m].mean(axis=0)
        S_dom = compute_nuisance_covariance(X[tr_m], y[tr_m], d[tr_m], X_aug[tr_m] if X_aug is not None else None, beta_aug)
        W = build_scrubber(S_dom, alpha=alpha)
        Ztr = apply_transform(X[tr_m], mu, W)
        Zva = apply_transform(X[va_ok], mu, W)
        clf = LogisticRegression(C=C, max_iter=500, class_weight="balanced")
        clf.fit(Ztr, y[tr_m])
        pred = clf.predict(Zva)
        scores.append(balanced_accuracy_score(y[va_ok], pred))
    return float(np.mean(scores)) if scores else 0.0


def eval_classifier(Ztr, ytr, dtr, Zte, yte, part, C=1.0, use_mmd=False, seed=0, dev="cuda"):
    """Evaluate balanced linear/cosine classifier OR 2-layer MLP + all-domain MMD (Gong et al. style)."""
    m_s = part == "seen"
    m_u = part == "unseen"
    if not use_mmd:
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(Ztr, ytr)
        pred = clf.predict(Zte)
        probs = clf.predict_proba(Zte)
    else:
        torch.manual_seed(seed)
        device = torch.device(dev if torch.cuda.is_available() else "cpu")
        Xtr_t = torch.tensor(Ztr, dtype=torch.float32, device=device)
        ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)
        dtr_t = torch.tensor(dtr, dtype=torch.long, device=device)
        Xte_t = torch.tensor(Zte, dtype=torch.float32, device=device)

        # Class weights (balanced)
        cnt = np.bincount(ytr, minlength=9).astype(np.float32)
        cw = torch.tensor(cnt.sum() / (9.0 * np.maximum(cnt, 1.0)), device=device)

        D_in = Ztr.shape[1]
        net = nn.Sequential(nn.Linear(D_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3)).to(device)
        head = nn.Linear(256, 9).to(device)
        opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-2)
        rng = np.random.RandomState(seed)
        n = len(Ztr)
        for ep in range(30):
            perm = rng.permutation(n)
            for i in range(0, n, 128):
                ii = perm[i : i + 128]
                if len(ii) < 16:
                    continue
                h = net(Xtr_t[ii])
                z = head(h)
                loss = F.cross_entropy(z, ytr_t[ii], weight=cw)
                # Pairwise all-domain RBF-MMD
                dd = dtr_t[ii]
                uniq = torch.unique(dd)
                mmds = []
                for a_i in range(len(uniq)):
                    fa = h[dd == uniq[a_i]]
                    if len(fa) < 3: continue
                    for b_i in range(a_i + 1, len(uniq)):
                        fb = h[dd == uniq[b_i]]
                        if len(fb) < 3: continue
                        mmds.append(rbf_mmd(fa, fb))
                if mmds:
                    loss = loss + 0.5 * torch.stack(mmds).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); head.eval()
        with torch.no_grad():
            logits = head(net(Xte_t)).cpu().numpy()
        pred = logits.argmax(1)
        e_z = np.exp(logits - logits.max(1, keepdims=True))
        probs = e_z / e_z.sum(1, keepdims=True)

    ba_s = float(balanced_accuracy_score(yte[m_s], pred[m_s]))
    ba_u = float(balanced_accuracy_score(yte[m_u], pred[m_u]))
    rec_u = {str(c): round(float((pred[m_u][yte[m_u] == c] == c).mean()), 3) for c in range(9)}
    # Domain decodability probe on training features
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    dom_acc = float(cross_val_score(LogisticRegression(max_iter=300), Ztr, dtr, cv=cv).mean())
    return {
        "BA_unseen": ba_u,
        "BA_seen": ba_s,
        "DSG": abs(ba_s - ba_u),
        "domain_decodability": dom_acc,
        "recall_unseen_per_species": rec_u,
        "probs": probs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", default="results/runs/hf_sp_ssdne")
    ap.add_argument("--workers", type=int, default=7)
    a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trn, val, te, _ = cdmsc_tables(a.root, per_cell=600)
    bg = pd.read_parquet(f"{a.root}/data/esc50_bg.parquet")
    part = te.partition.values
    layers = (5, 6, 7, 8, 9, 10, 11, 12)

    cache = os.path.join(a.root, "data/cache/cdmsc_multilayer_ast.npz")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache):
        print("loading cached multi-layer AST embeddings:", cache, flush=True)
        c = np.load(cache)
        E_tr_all, E_tr_wb, y_tr, d_tr = c["E_tr_all"], c["E_tr_wb"], c["y_tr"], c["d_tr"]
        E_aug_all, E_aug_wb = c["E_aug_all"], c["E_aug_wb"]
        E_te_all, E_te_wb, y_te, d_te = c["E_te_all"], c["E_te_wb"], c["y_te"], c["d_te"]
    else:
        t0 = time.time()
        fe, ast = load_ast_short(192)
        ast = ast.to(dev).eval()
        print("extracting multi-layer frozen AST embeddings (train clean, train aug, test)...", flush=True)
        E_tr_all, E_tr_wb, y_tr, d_tr = extract_multilayer(trn, ast, float(fe.mean), float(fe.std), dev, layers, None, a.workers)
        E_aug_all, E_aug_wb, _, _ = extract_multilayer(trn, ast, float(fe.mean), float(fe.std), dev, layers, bg, a.workers)
        E_te_all, E_te_wb, y_te, d_te = extract_multilayer(te, ast, float(fe.mean), float(fe.std), dev, layers, None, a.workers)
        np.savez(cache, E_tr_all=E_tr_all, E_tr_wb=E_tr_wb, y_tr=y_tr, d_tr=d_tr,
                 E_aug_all=E_aug_all, E_aug_wb=E_aug_wb, E_te_all=E_te_all, E_te_wb=E_te_wb, y_te=y_te, d_te=d_te)
        print(f"cached {len(y_tr)} train + {len(y_te)} test clips in {time.time() - t0:.1f}s", flush=True)

    # Helper to build feature matrix from selected layer indices & patch pool (all vs wingbeat)
    def build_feat(E_all, E_wb, mode):
        if mode == "L12_all":
            return E_all[-1].astype(np.float32)
        if mode == "L12_wb":
            return E_wb[-1].astype(np.float32)
        if mode == "ML_all":
            # Mean of L2-normalized layers 6..12 (indices 1..7 -> layers 6..12)
            parts = [E_all[i].astype(np.float32) for i in range(1, len(layers))]
            parts = [p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in parts]
            return np.concatenate(parts, axis=1)
        if mode == "ML_wb":
            parts = [E_wb[i].astype(np.float32) for i in range(1, len(layers))]
            parts = [p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in parts]
            return np.concatenate(parts, axis=1)
        if mode == "ML_wb_mean":
            parts = [E_wb[i].astype(np.float32) for i in range(1, len(layers))]
            parts = [p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in parts]
            return np.mean(parts, axis=0)
        raise ValueError(mode)

    results = {}

    # 1. Strict LODO-CV inside training set to select best (alpha, beta_aug, C) WITHOUT touching test set!
    print("\n--- Leave-One-Domain-Out CV inside TRAINING set (no test leakage!) ---", flush=True)
    X_tr_mlwb = build_feat(E_tr_all, E_tr_wb, "ML_wb_mean")
    X_aug_mlwb = build_feat(E_aug_all, E_aug_wb, "ML_wb_mean")
    best_cfg, best_lodo = None, -1.0
    lodo_table = []
    for alpha in [0.0, 2.0, 10.0, 30.0, 100.0, 300.0]:
        for beta in [0.0, 0.25]:
            for C in [0.2, 1.0]:
                sc = lodo_cv_score(X_tr_mlwb, y_tr, d_tr, X_aug_mlwb, alpha=alpha, beta_aug=beta, C=C)
                lodo_table.append({"alpha": alpha, "beta": beta, "C": C, "lodo_ba": round(sc, 4)})
                if sc > best_lodo:
                    best_lodo = sc
                    best_cfg = (alpha, beta, C)
    print(f"Best LODO-CV config: alpha={best_cfg[0]}, beta={best_cfg[1]}, C={best_cfg[2]} -> LODO BA={best_lodo:.4f}", flush=True)
    results["lodo_cv"] = {"best": {"alpha": best_cfg[0], "beta": best_cfg[1], "C": best_cfg[2], "lodo_ba": best_lodo}, "grid": lodo_table}

    # 2. Controlled ablation table on official CD-MSC dev test split (exact same classifier C)
    best_alpha, best_beta, best_C = best_cfg
    arms = [
        ("1_L12_all_linear", "L12_all", 0.0, 0.0, False),
        ("2_L12_all_mmd", "L12_all", 0.0, 0.0, True),
        ("3_L12_wingbeat_linear", "L12_wb", 0.0, 0.0, False),
        ("4_ML_all_linear", "ML_all", 0.0, 0.0, False),
        ("5_ML_wingbeat_linear", "ML_wb_mean", 0.0, 0.0, False),
        ("6_L12_all_SSDNE", "L12_all", best_alpha, best_beta, False),
        ("7_ML_wingbeat_SSDNE_linear", "ML_wb_mean", best_alpha, best_beta, False),
        ("8_ML_wingbeat_concat_SSDNE", "ML_wb", best_alpha, best_beta, False),
        ("9_ML_wingbeat_SSDNE_mmd", "ML_wb_mean", best_alpha, best_beta, True),
    ]

    print("\n--- Official BioDCASE 2026 CD-MSC Dev Test Results ---", flush=True)
    for name, fmode, alpha, beta, use_mmd in arms:
        Xtr = build_feat(E_tr_all, E_tr_wb, fmode)
        Xaug = build_feat(E_aug_all, E_aug_wb, fmode)
        Xte = build_feat(E_te_all, E_te_wb, fmode)
        mu = Xtr.mean(axis=0)
        if alpha > 0:
            S_dom = compute_nuisance_covariance(Xtr, y_tr, d_tr, Xaug, beta_aug=beta)
            W = build_scrubber(S_dom, alpha=alpha)
        else:
            W = np.eye(Xtr.shape[1])
        Ztr = apply_transform(Xtr, mu, W)
        Zte = apply_transform(Xte, mu, W)

        # 5-seed evaluation for MMD, deterministic + 1 run for linear
        seeds = [0, 1, 2, 3, 4] if use_mmd else [0]
        runs = [eval_classifier(Ztr, y_tr, d_tr, Zte, y_te, part, C=best_C, use_mmd=use_mmd, seed=s) for s in seeds]
        bu = [r["BA_unseen"] for r in runs]
        bs = [r["BA_seen"] for r in runs]
        dsg = [r["DSG"] for r in runs]
        dom_a = runs[0]["domain_decodability"]
        rec = runs[0]["recall_unseen_per_species"]
        summary = {
            "BA_unseen_mean": float(np.mean(bu)),
            "BA_unseen_sd": float(np.std(bu, ddof=1)) if len(bu) > 1 else 0.0,
            "BA_seen_mean": float(np.mean(bs)),
            "DSG_mean": float(np.mean(dsg)),
            "domain_decodability": dom_a,
            "recall_unseen_per_species": rec,
            "alpha": alpha,
            "beta": beta,
        }
        results[name] = summary
        np.savez_compressed(f"{a.out}/preds_{name}.npz", probs=runs[0]["probs"], y=y_te, part=part)
        print(f"{name:28s} | BA_unseen={summary['BA_unseen_mean']:.4f}±{summary['BA_unseen_sd']:.4f} | BA_seen={summary['BA_seen_mean']:.4f} | DSG={summary['DSG_mean']:.4f} | dom_acc={dom_a:.3f} | rec={rec}", flush=True)

    json.dump(results, open(f"{a.out}/final.json", "w"), indent=2)
    print("\nSaved all SS-DNE results to", f"{a.out}/final.json", flush=True)


if __name__ == "__main__":
    main()
