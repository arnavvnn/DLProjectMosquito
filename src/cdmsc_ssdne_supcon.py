"""Quick 90-second 5-seed follow-up on cached CD-MSC multi-layer AST embeddings:
Tests whether adding Supervised Contrastive Loss (SupCon, cf. Shestakov_JKU BioDCASE 2026)
and/or pitch-focused middle layers (Layers 5..10 vs 6..12) further boosts SS-DNE + MMD (0.3052).
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_lora import cdmsc_tables, rbf_mmd
from cdmsc_nuisance_eraser import compute_nuisance_covariance, build_scrubber, apply_transform, lodo_cv_score


def supcon_loss(feat, y, tau=0.1):
    f = F.normalize(feat, dim=1)
    n = len(f)
    sim = (f @ f.T) / tau
    eye = torch.eye(n, dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    cnt = pos.sum(1)
    has = cnt > 0
    if not has.any():
        return torch.zeros((), device=f.device)
    return -(pos.float()[has] * logp[has]).sum(1).div(cnt[has].float()).mean()


def run_5seeds(Ztr, ytr, dtr, Zte, yte, part, lam_mmd=0.5, lam_sc=0.0, dev="cuda"):
    device = torch.device(dev if torch.cuda.is_available() else "cpu")
    Xtr = torch.tensor(Ztr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)
    dtr_t = torch.tensor(dtr, dtype=torch.long, device=device)
    Xte = torch.tensor(Zte, dtype=torch.float32, device=device)
    cnt = np.bincount(ytr, minlength=9).astype(np.float32)
    cw = torch.tensor(cnt.sum() / (9.0 * np.maximum(cnt, 1.0)), device=device)
    m_s, m_u = part == "seen", part == "unseen"

    bus, bss, dsgs, probs_all = [], [], [], []
    rec0 = None
    for seed in range(5):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Ztr.shape[1], 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3)).to(device)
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
                h = net(Xtr[ii])
                z = head(h)
                loss = F.cross_entropy(z, ytr_t[ii], weight=cw)
                if lam_mmd > 0:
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
                        loss = loss + lam_mmd * torch.stack(mmds).mean()
                if lam_sc > 0:
                    loss = loss + lam_sc * supcon_loss(h, ytr_t[ii], tau=0.15)
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); head.eval()
        with torch.no_grad():
            logits = head(net(Xte)).cpu().numpy()
        pred = logits.argmax(1)
        ba_s = float(balanced_accuracy_score(yte[m_s], pred[m_s]))
        ba_u = float(balanced_accuracy_score(yte[m_u], pred[m_u]))
        bus.append(ba_u); bss.append(ba_s); dsgs.append(abs(ba_s - ba_u))
        e_z = np.exp(logits - logits.max(1, keepdims=True))
        probs_all.append(e_z / e_z.sum(1, keepdims=True))
        if seed == 0:
            rec0 = {str(c): round(float((pred[m_u][yte[m_u] == c] == c).mean()), 3) for c in range(9)}
    avg_p = np.mean(probs_all, axis=0)
    ens_ba = float(balanced_accuracy_score(yte[m_u], avg_p[m_u].argmax(1)))
    return {
        "BA_unseen_mean": float(np.mean(bus)),
        "BA_unseen_sd": float(np.std(bus, ddof=1)),
        "BA_unseen_seeds": [round(x, 4) for x in bus],
        "BA_unseen_ens5": ens_ba,
        "BA_seen_mean": float(np.mean(bss)),
        "DSG_mean": float(np.mean(dsgs)),
        "recall_unseen_s0": rec0,
    }, avg_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--out", default="results/runs/hf_sp_ssdne_supcon")
    a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)
    _, _, te, _ = cdmsc_tables(a.root, per_cell=600)
    part = te.partition.values
    c = np.load(os.path.join(a.root, "data/cache/cdmsc_multilayer_ast.npz"))
    E_tr_wb, E_aug_wb, E_te_wb = c["E_tr_wb"], c["E_aug_wb"], c["E_te_wb"]
    y_tr, d_tr, y_te = c["y_tr"], c["d_tr"], c["y_te"]

    # layers in cache: idx 0=L5, 1=L6, 2=L7, 3=L8, 4=L9, 5=L10, 6=L11, 7=L12
    def pool_layers(E, idxs):
        ps = [E[i].astype(np.float32) for i in idxs]
        return np.mean([p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8) for p in ps], axis=0)

    configs = [
        ("L6_12_SSDNE_mmd05_sc02",  [1, 2, 3, 4, 5, 6, 7], 300.0, 0.25, 0.5, 0.2),
        ("L6_12_SSDNE_mmd05_sc05",  [1, 2, 3, 4, 5, 6, 7], 300.0, 0.25, 0.5, 0.5),
        ("L6_12_SSDNE_mmd10_sc02",  [1, 2, 3, 4, 5, 6, 7], 300.0, 0.25, 1.0, 0.2),
        ("L5_12_SSDNE_mmd05_sc00",  [0, 1, 2, 3, 4, 5, 6, 7], 300.0, 0.25, 0.5, 0.0),
        ("L5_12_SSDNE_mmd05_sc02",  [0, 1, 2, 3, 4, 5, 6, 7], 300.0, 0.25, 0.5, 0.2),
        ("L6_10_SSDNE_mmd05_sc00",  [1, 2, 3, 4, 5], 300.0, 0.25, 0.5, 0.0),
        ("L6_10_SSDNE_mmd05_sc02",  [1, 2, 3, 4, 5], 300.0, 0.25, 0.5, 0.2),
    ]
    out = {}
    for name, idxs, alpha, beta, lmmd, lsc in configs:
        Xtr, Xaug, Xte = pool_layers(E_tr_wb, idxs), pool_layers(E_aug_wb, idxs), pool_layers(E_te_wb, idxs)
        lodo = lodo_cv_score(Xtr, y_tr, d_tr, Xaug, alpha=alpha, beta_aug=beta, C=1.0)
        mu = Xtr.mean(axis=0)
        S_dom = compute_nuisance_covariance(Xtr, y_tr, d_tr, Xaug, beta_aug=beta)
        W = build_scrubber(S_dom, alpha=alpha)
        Ztr, Zte = apply_transform(Xtr, mu, W), apply_transform(Xte, mu, W)
        res, avg_p = run_5seeds(Ztr, y_tr, d_tr, Zte, y_te, part, lam_mmd=lmmd, lam_sc=lsc)
        res["lodo_ba"] = round(lodo, 4)
        out[name] = res
        np.savez_compressed(f"{a.out}/preds_{name}.npz", probs=avg_p, y=y_te, part=part)
        print(
            f"{name:26s} | LODO={lodo:.4f} | BA_u={res['BA_unseen_mean']:.4f}±{res['BA_unseen_sd']:.4f} "
            f"(ens={res['BA_unseen_ens5']:.4f}) | BA_s={res['BA_seen_mean']:.4f} | rec={res['recall_unseen_s0']}",
            flush=True,
        )
    json.dump(out, open(f"{a.out}/final.json", "w"), indent=2)
    print("DONE ->", f"{a.out}/final.json", flush=True)


if __name__ == "__main__":
    main()
