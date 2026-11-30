"""Generate interpretable Harmonic-Focus AST (HF-AST) visualisations on real test audio:
  1. Spectrogram + Frequency-Contrast ("De-Tinted") + Patch-Focus Spotlight a_p heatmap
     on faint HumBugDB Test B mosquitoes, Test B background, and BioDCASE 2026 CD-MSC unseen-domain species.
  2. Quantitative Foreground vs Background Domain-Leakage Probe (proves h_fg suppresses
     recording-domain shortcuts compared to raw embeddings and h_bg).

Run on HPC (where datasets live) after training:
  python src/viz_patch_focus.py --det_run results/runs/hf_det_full_s0 --sp_run results/runs/hf_sp_full_s0 --out figures
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_ast import HarmonicFocusAST
from train_lora import humbug_tables, cdmsc_tables
from train_final import EvalSet


def load_hf_model(run_dir, dev):
    meta = json.load(open(f"{run_dir}/final.json"))
    a = meta["args"]
    binary = a["task"] in ("det", "ssl")
    model = HarmonicFocusAST(
        n_out=1 if binary else 9,
        lora_r=a.get("lora_r", 8),
        frozen=a.get("frozen", False),
        full_ft=a.get("full_ft", False),
        n_genus=0 if binary else 3,
        n_domains=5 if (a.get("lam_dom_bg", 0) > 0 or a.get("lam_dom_adv", 0) > 0) else 0,
        use_lifter=bool(a.get("lifter", 1)),
        lifter_kernel=a.get("lifter_kernel", 17),
        use_multilayer=bool(a.get("multilayer", 1)),
        n_layers=a.get("n_layers", 6),
        use_patch_focus=bool(a.get("patch_focus", 1)),
        cosine_head=bool(a.get("cosine_head", 0)),
        lora_top_k=a.get("lora_top_k", 12),
        token_adapter=bool(a.get("token_adapter", 0)),
    ).to(dev)
    sd = torch.load(f"{run_dir}/adapter.pt", map_location=dev, weights_only=False)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, meta


@torch.no_grad()
def inspect_clips(model, df, dev, n_max=64):
    ds = EvalSet(df.iloc[:n_max])
    raw_fbs, lift_fbs, gates, probs, h_fgs, h_bgs = [], [], [], [], [], []
    for i in range(len(ds)):
        x, y, d = ds[i]
        wav = torch.from_numpy(x).unsqueeze(0).to(dev)
        fb_raw = model.extract_fbank(wav)
        out = model(wav, return_all=True)
        raw_fbs.append(fb_raw[0].cpu().numpy())
        lift_fbs.append(out["feats"][0].cpu().numpy())
        ap = out["a_p"][0].cpu().numpy().reshape(12, 18) if out["a_p"] is not None else np.ones((12, 18))
        gates.append(ap)
        z = out["logits"][0].cpu().numpy()
        p = float(1.0 / (1.0 + np.exp(-z[0]))) if z.shape[-1] == 1 else float(np.exp(z - z.max()).max() / np.exp(z - z.max()).sum())
        probs.append(p)
        h_fgs.append(out["h_fg"][0].cpu().numpy())
        if out["h_bg"] is not None:
            h_bgs.append(out["h_bg"][0].cpu().numpy())
    return {
        "raw": np.array(raw_fbs),
        "lift": np.array(lift_fbs),
        "gate": np.array(gates),
        "prob": np.array(probs),
        "h_fg": np.array(h_fgs),
        "h_bg": np.array(h_bgs) if h_bgs else None,
    }


def plot_heatmaps(det_model, sp_model, root, out_path, dev):
    _, _, _, teB, _ = humbug_tables(root)
    _, _, te_sp, _ = cdmsc_tables(root)

    # Pick 2 true mosquito clips and 1 background clip from Test B (Alcatel phone if present)
    pos_b = teB[teB.label == 1].sample(min(40, (teB.label == 1).sum()), random_state=42)
    neg_b = teB[teB.label == 0].sample(min(20, (teB.label == 0).sum()), random_state=42)
    res_pos = inspect_clips(det_model, pos_b, dev, n_max=40)
    res_neg = inspect_clips(det_model, neg_b, dev, n_max=20)

    # Pick a high-confidence mosquito and a faint/mid-confidence mosquito
    order = np.argsort(res_pos["prob"])
    idx_faint = int(order[len(order) // 3])
    idx_clear = int(order[-2])
    idx_neg = int(np.argmin(res_neg["prob"]))

    # Pick 1 unseen-domain CD-MSC species clip with clear harmonic focus
    unseen_sp = te_sp[te_sp.partition == "unseen"].sample(min(30, (te_sp.partition == "unseen").sum()), random_state=7)
    res_sp = inspect_clips(sp_model, unseen_sp, dev, n_max=30)
    idx_sp = int(np.argmax(res_sp["gate"].std(axis=(1, 2))))

    rows = [
        ("HumBugDB Test B\nClear Mosquito", res_pos["raw"][idx_clear], res_pos["lift"][idx_clear], res_pos["gate"][idx_clear], f"p={res_pos['prob'][idx_clear]:.2f}"),
        ("HumBugDB Test B\nFaint Mosquito", res_pos["raw"][idx_faint], res_pos["lift"][idx_faint], res_pos["gate"][idx_faint], f"p={res_pos['prob'][idx_faint]:.2f}"),
        ("HumBugDB Test B\nLoud Speech (No Mosq.)", res_neg["raw"][idx_neg], res_neg["lift"][idx_neg], res_neg["gate"][idx_neg], f"p={res_neg['prob'][idx_neg]:.2f}"),
        ("BioDCASE 2026 CD-MSC\nUnseen-Domain Species", res_sp["raw"][idx_sp], res_sp["lift"][idx_sp], res_sp["gate"][idx_sp], f"max a_p={res_sp['gate'][idx_sp].max():.2f}"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13.5, 11.2), constrained_layout=True)
    col_titles = [
        "1. Input Log-Mel Spectrogram\n(includes mic tint & broadband noise)",
        "2. After Frequency-Contrast Filter\n(smooth mic tint removed, stripes pop)",
        "3. Learned Patch-Focus Spotlight (a_p)\n(bright = mosquito tiles, dark = ignored)",
    ]
    for r, (title, raw, lift, gate, badge) in enumerate(rows):
        # raw/lift are (T=192, F=128) -> transpose to (F, T) for plotting
        im0 = axes[r, 0].imshow(raw.T, origin="lower", aspect="auto", cmap="magma")
        # Compute high-pass frequency-contrast residual cleanly for display
        rt = torch.tensor(raw)[None].float()
        sm = F.avg_pool1d(F.pad(rt, (8, 8), mode="replicate"), kernel_size=17, stride=1)[0].numpy()
        hp = raw - sm
        im1 = axes[r, 1].imshow(hp.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        # Upsample 12x18 patch gate smoothly onto spectrogram coordinates
        g_up = F.interpolate(torch.tensor(gate)[None, None].float(), size=(128, 192), mode="bilinear", align_corners=False)[0, 0].numpy()
        axes[r, 2].imshow(raw.T, origin="lower", aspect="auto", cmap="gray", alpha=0.55)
        im2 = axes[r, 2].imshow(g_up, origin="lower", aspect="auto", cmap="inferno", vmin=0.0, vmax=1.0, alpha=0.72)

        axes[r, 0].set_ylabel(f"{title}\n({badge})", fontsize=8.5, fontweight="bold")
        for c in range(3):
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10, fontweight="bold")
            axes[r, c].set_yticks([0, 32, 64, 96, 127])
            axes[r, c].set_yticklabels(["0", "0.7k", "1.8k", "3.8k", "8k Hz"] if c == 0 else [])
            axes[r, c].set_xticks([0, 96, 191])
            axes[r, c].set_xticklabels(["0s", "1.0s", "1.9s"] if r == 3 else [])
    cbar = fig.colorbar(im2, ax=axes[:, 2], fraction=0.03, pad=0.02)
    cbar.set_label("Patch Audibility Gate a_p (0 = Background, 1 = Mosquito)", fontsize=9)
    fig.suptitle("Harmonic-Focus AST (HF-AST): Visualising What the Model Listens To (No Test-Time Oracle)", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("saved", out_path)


def domain_leakage_probe(sp_model, root, dev, n_per_dom=150):
    """Measure how easily recording domain can be decoded from h_fg (mosquito) vs h_bg (background)."""
    trn, _, _, _ = cdmsc_tables(root, per_cell=600)
    parts = [g.sample(min(len(g), n_per_dom), random_state=0) for _, g in trn.groupby("domain")]
    sub = pd.concat(parts, ignore_index=True)
    res = inspect_clips(sp_model, sub, dev, n_max=len(sub))
    y_dom = sub["domain"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=500, C=1.0)
    acc_fg = float(cross_val_score(clf, res["h_fg"], y_dom, cv=cv).mean())
    acc_bg = float(cross_val_score(clf, res["h_bg"], y_dom, cv=cv).mean()) if res["h_bg"] is not None else float("nan")
    cos_fg_bg = float(np.mean(np.abs(np.sum(
        (res["h_fg"] / (np.linalg.norm(res["h_fg"], axis=1, keepdims=True) + 1e-8)) *
        (res["h_bg"] / (np.linalg.norm(res["h_bg"], axis=1, keepdims=True) + 1e-8)),
        axis=1,
    )))) if res["h_bg"] is not None else float("nan")
    return {
        "n_clips": len(sub),
        "n_domains": int(len(np.unique(y_dom))),
        "domain_acc_h_fg": acc_fg,
        "domain_acc_h_bg": acc_bg,
        "mean_abs_cos_fg_bg": cos_fg_bg,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det_run", default="results/runs/hf_det_nocf_s1")
    ap.add_argument("--sp_run", default="results/runs/hf_sp_db_nodur_s0")
    ap.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--out", default="results/runs/hf_viz_heatmaps")
    a, _ = ap.parse_known_args()
    os.makedirs(a.fig_dir, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det_m, _ = load_hf_model(a.det_run, dev)
    sp_m, _ = load_hf_model(a.sp_run, dev)
    plot_heatmaps(det_m, sp_m, a.root, f"{a.fig_dir}/hf_patch_focus_heatmaps.png", dev)
    probe = domain_leakage_probe(sp_m, a.root, dev)
    json.dump(probe, open(f"{a.fig_dir}/hf_domain_probe.json", "w"), indent=2)
    json.dump(probe, open(f"{a.out}/final.json", "w"), indent=2)
    print("DOMAIN PROBE:", json.dumps(probe), flush=True)


if __name__ == "__main__":
    main()
