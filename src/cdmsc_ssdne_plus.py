"""5-seed controlled ablation of Same-Species Cross-Domain Nuisance Eraser (SS-DNE)
+ Multi-Layer Wingbeat-Band AST + All-Domain MMD/CORAL on cached CD-MSC embeddings.

Uses the cached `data/cache/cdmsc_multilayer_ast.npz` (zero re-extraction time, ~90s total!)
and hyperparameters strictly selected via training-only Leave-One-Domain-Out CV (alpha=300, beta=0.25).
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_lora import cdmsc_tables, rbf_mmd
from cdmsc_nuisance_eraser import compute_nuisance_covariance, build_scrubber, apply_transform


def coral_pair(fa, fb):
    fa = F.normalize(fa, dim=-1)
    fb = F.normalize(fb, dim=-1)
    ma, mb = fa.mean(0, keepdim=True), fb.mean(0, keepdim=True)
    ca = ((fa - ma).T @ (fa - ma)) / max(len(fa) - 1, 1)
    cb = ((fb - mb).T @ (fb - mb)) / max(len(fb) - 1, 1)
    return (ma - mb).pow(2).mean() + (ca - cb).pow(2).mean()


def train_head(Ztr, ytr, dtr, Zte, yte, part, use_mmd=True, use_coral=False, cosine=False, seed=0, dev="cuda"):
    torch.manual_seed(seed)
    device = torch.device(dev if torch.cuda.is_available() else "cpu")
    Xtr = torch.tensor(Ztr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)
    dtr_t = torch.tensor(dtr, dtype=torch.long, device=device)
    Xte = torch.tensor(Zte, dtype=torch.float32, device=device)

    cnt = np.bincount(ytr, minlength=9).astype(np.float32)
    cw = torch.tensor(cnt.sum() / (9.0 * np.maximum(cnt, 1.0)), device=device)

    net = nn.Sequential(nn.Linear(Ztr.shape[1], 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3)).to(device)
    head = nn.Linear(256, 9, bias=not cosine).to(device)
    scale = nn.Parameter(torch.tensor(16.0, device=device)) if cosine else None
    params = list(net.parameters()) + list(head.parameters()) + ([scale] if scale is not None else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    rng = np.random.RandomState(seed)
    n = len(Ztr)

    for ep in range(30):
        perm = rng.permutation(n)
        for i in range(0, n, 128):
            ii = perm[i : i + 128]
            if len(ii) < 16:
                continue
            h = net(Xtr[ii])
            if cosine:
                z = scale.clamp(1.0, 48.0) * (F.normalize(h, dim=-1) @ F.normalize(head.weight, dim=-1).T)
            else:
                z = head(h)
            loss = F.cross_entropy(z, ytr_t[ii], weight=cw)

            dd = dtr_t[ii]
            uniq = torch.unique(dd)
            if use_mmd or use_coral:
                mmds, corals = [], []
                for a_i in range(len(uniq)):
                    fa = h[dd == uniq[a_i]]
                    if len(fa) < 3:
                        continue
                    for b_i in range(a_i + 1, len(uniq)):
                        fb = h[dd == uniq[b_i]]
                        if len(fb) < 3:
                            continue
                        if use_mmd:
                            mmds.append(rbf_mmd(fa, fb))
                        if use_coral:
                            corals.append(coral_pair(fa, fb))
                if mmds:
                    loss = loss + 0.5 * torch.stack(mmds).mean()
                if corals:
                    loss = loss + 2.0 * torch.stack(corals).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    head.eval()
    with torch.no_grad():
        h = net(Xte)
        logits = (scale.clamp(1.0, 48.0) * (F.normalize(h, dim=-1) @ F.normalize(head.weight, dim=-1).T)) if cosine else head(h)
        logits = logits.cpu().numpy()
    pred = logits.argmax(1)
    m_s, m_u = part == "seen", part == "unseen"
    ba_s = float(balanced_accuracy_score(yte[m_s], pred[m_s]))
    ba_u = float(balanced_accuracy_score(yte[m_u], pred[m_u]))
    rec_u = {str(c): round(float((pred[m_u][yte[m_u] == c] == c).mean()), 3) for c in range(9)}
    e_z = np.exp(logits - logits.max(1, keepdims=True))
    probs = e_z / e_z.sum(1, keepdims=True)
    return {"BA_unseen": ba_u, "BA_seen": ba_s, "DSG": abs(ba_s - ba_u), "rec": rec_u, "probs": probs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", default="results/runs/hf_sp_ssdne_plus")
    a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)

    _, _, te, _ = cdmsc_tables(a.root, per_cell=600)
    part = te.partition.values
    c = np.load(os.path.join(a.root, "data/cache/cdmsc_multilayer_ast.npz"))
    E_tr_all, E_tr_wb, y_tr, d_tr = c["E_tr_all"], c["E_tr_wb"], c["y_tr"], c["d_tr"]
    E_aug_all, E_aug_wb = c["E_aug_all"], c["E_aug_wb"]
    E_te_all, E_te_wb, y_te = c["E_te_all"], c["E_te_wb"], c["y_te"]

    def feat(E_all, E_wb, mode):
        if mode == "L12_all":
            return E_all[-1].astype(np.float32)
        if mode == "L12_wb":
            return E_wb[-1].astype(np.float32)
        if mode == "ML_all":
            ps = [E_all[i].astype(np.float32) for i in range(1, E_all.shape[0])]
            return np.mean([p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in ps], axis=0)
        if mode == "ML_wb":
            ps = [E_wb[i].astype(np.float32) for i in range(1, E_wb.shape[0])]
            return np.mean([p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in ps], axis=0)
        raise ValueError(mode)

    # Full 5-seed controlled factorial ablation (using LODO-CV-selected alpha=300, beta=0.25)
    arms = [
        ("A_L12_all_mmd",              "L12_all", 0.0,   0.0,  True,  False, False),
        ("B_L12_wb_mmd",               "L12_wb",  0.0,   0.0,  True,  False, False),
        ("C_ML_all_mmd",               "ML_all",  0.0,   0.0,  True,  False, False),
        ("D_ML_wb_mmd",                "ML_wb",   0.0,   0.0,  True,  False, False),
        ("E_L12_all_SSDNE_mmd",        "L12_all", 300.0, 0.25, True,  False, False),
        ("F_ML_wb_SSDNE_noaug_mmd",    "ML_wb",   300.0, 0.0,  True,  False, False),
        ("G_ML_wb_SSDNE_mmd",          "ML_wb",   300.0, 0.25, True,  False, False),
        ("H_ML_wb_SSDNE_mmd_coral",    "ML_wb",   300.0, 0.25, True,  True,  False),
        ("I_ML_wb_SSDNE_mmd_cosine",   "ML_wb",   300.0, 0.25, True,  False, True),
        ("J_ML_wb_SSDNE_mmd_cor_cos",  "ML_wb",   300.0, 0.25, True,  True,  True),
    ]

    out = {}
    for name, fmode, alpha, beta, use_mmd, use_coral, cosine in arms:
        Xtr, Xaug, Xte = feat(E_tr_all, E_tr_wb, fmode), feat(E_aug_all, E_aug_wb, fmode), feat(E_te_all, E_te_wb, fmode)
        mu = Xtr.mean(axis=0)
        if alpha > 0:
            S_dom = compute_nuisance_covariance(Xtr, y_tr, d_tr, Xaug if beta > 0 else None, beta_aug=beta)
            W = build_scrubber(S_dom, alpha=alpha)
        else:
            W = np.eye(Xtr.shape[1])
        Ztr = apply_transform(Xtr, mu, W)
        Zte = apply_transform(Xte, mu, W)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        dom_acc = float(cross_val_score(LogisticRegression(max_iter=300), Ztr, d_tr, cv=cv).mean())

        runs = [train_head(Ztr, y_tr, d_tr, Zte, y_te, part, use_mmd, use_coral, cosine, seed=s) for s in range(5)]
        bu = [r["BA_unseen"] for r in runs]
        bs = [r["BA_seen"] for r in runs]
        dsg = [r["DSG"] for r in runs]
        # Seed-averaged probabilities (ensemble across 5 seeds)
        avg_p = np.mean([r["probs"] for r in runs], axis=0)
        m_u = part == "unseen"
        ens_ba = float(balanced_accuracy_score(y_te[m_u], avg_p[m_u].argmax(1)))
        out[name] = {
            "BA_unseen_mean": float(np.mean(bu)),
            "BA_unseen_sd": float(np.std(bu, ddof=1)),
            "BA_unseen_seeds": [round(x, 4) for x in bu],
            "BA_unseen_ens5": ens_ba,
            "BA_seen_mean": float(np.mean(bs)),
            "DSG_mean": float(np.mean(dsg)),
            "domain_decodability": dom_acc,
            "recall_unseen_s0": runs[0]["rec"],
        }
        np.savez_compressed(f"{a.out}/preds_{name}.npz", probs=avg_p, y=y_te, part=part)
        print(
            f"{name:28s} | BA_u={np.mean(bu):.4f}±{np.std(bu,ddof=1):.4f} (ens={ens_ba:.4f}) | "
            f"BA_s={np.mean(bs):.4f} | DSG={np.mean(dsg):.4f} | dom={dom_acc:.3f} | rec={runs[0]['rec']}",
            flush=True,
        )

    json.dump(out, open(f"{a.out}/final.json", "w"), indent=2)
    print("DONE ->", f"{a.out}/final.json", flush=True)


if __name__ == "__main__":
    main()
