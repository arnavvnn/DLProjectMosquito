"""Track 2b: noise-conditioned classifier. The H0 recipe of train_final.py (--weight none), with the head on
[LayerNorm(h_AST, 768), LayerNorm(z_noise, 64)] -> Dropout -> Linear, where z_noise = mu of the frozen noise-VAE
encoder applied to the same input view. Implemented by swapping train_final.ASTClassifier for a subclass, so the
training loop, evaluation, SNR sweep and output format are exactly those of the det_h0 runs.

After training, two reliance checks on Test B (no retraining): z replaced by the prior mean (0) and z shuffled
across the batch. If PR-AUC barely moves, the head ignores the noise latent.

  python src/train_vae_classifier.py --vae results/runs/noise_vae/vae.pt --seed 0 --out results/runs/vae_cond_s0 [train_final flags]
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_final, train_lora
from noise_vae import load_encoder


class CondHead(nn.Module):
    def __init__(self, dz, n_out):
        super().__init__()
        self.ln_h, self.ln_z, self.drop, self.lin = nn.LayerNorm(768), nn.LayerNorm(dz), nn.Dropout(0.1), nn.Linear(768 + dz, n_out)

    def forward(self, h, z):
        return self.lin(self.drop(torch.cat([self.ln_h(h), self.ln_z(z)], -1)))


class VAECondAST(train_lora.ASTClassifier):
    z_mode = "normal"                                  # normal | zero | shuffle (reliance checks)

    def __init__(self, n_out, lora_r=8, full_ft=False, frozen=False, n_genus=0):
        super().__init__(n_out, lora_r, full_ft, frozen, n_genus)
        self.vae_enc, dz = load_encoder(os.environ["VAE_CKPT"])
        self.head = CondHead(dz, n_out)               # name "head" -> saved by train_final's checkpoint filter

    def train(self, mode=True):
        super().train(mode); self.vae_enc.eval(); return self

    def forward(self, wav):
        feats = self.fbank(wav)
        if feats.shape[1] < 192: feats = F.pad(feats, (0, 0, 0, 192 - feats.shape[1]))
        emb = self.ast(input_values=feats).last_hidden_state[:, 2:].mean(1)
        with torch.no_grad(), torch.autocast(device_type=feats.device.type, enabled=False):
            z = self.vae_enc(feats.float().unsqueeze(1))[0]
        if self.z_mode == "zero": z = torch.zeros_like(z)
        elif self.z_mode == "shuffle": z = z[torch.randperm(len(z), device=z.device)]
        return self.head(emb, z.to(emb.dtype)), None, emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", default=None, help="noise VAE checkpoint (default <runs>/noise_vae/vae.pt)")
    ap.add_argument("--wait_dep_min", type=float, default=0)
    ap.add_argument("--out", required=True)
    a, rest = ap.parse_known_args()
    vae = a.vae or os.path.join(os.path.dirname(os.path.abspath(a.out)), "noise_vae", "vae.pt")
    from train_ssl import wait_for
    wait_for(vae, a.wait_dep_min)
    os.environ["VAE_CKPT"] = vae
    train_final.ASTClassifier = VAECondAST
    sys.argv = ["train_final.py", "--task", "det", "--weight", "none", *rest, "--out", a.out]
    if os.path.exists(f"{a.out}/final.json") and "reliance" in json.load(open(f"{a.out}/final.json")):
        print("already finished:", a.out); return
    train_final.main()

    # ----- post-hoc: recording ids for the bootstrap, and reliance checks on Test B
    fa = json.load(open(f"{a.out}/final.json")); ta = fa["args"]
    trn, val, teA, teB, bg = train_lora.humbug_tables(ta["root"])
    tests = {"val": val, "testA": teA, "testB": teB}
    if ta.get("limit"): tests = {k: v.groupby("label").head(max(2, ta["limit"] // 8)) for k, v in tests.items()}
    for k, v in tests.items():
        p = f"{a.out}/preds_{k}.npz"; d = dict(np.load(p))
        if len(d["y"]) == len(v): np.savez_compressed(p, **d, id=v.id.astype(str).values.astype("U"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VAECondAST(1, ta["lora_r"]).to(dev)
    model.load_state_dict(torch.load(f"{a.out}/adapter.pt", map_location=dev), strict=False)
    rel = {}
    for mode in ("normal", "zero", "shuffle"):
        VAECondAST.z_mode = mode; torch.manual_seed(0)
        z, y = train_final.logits(model, train_final.EvalSet(tests["testB"]), dev, ta["workers"])
        rel[mode] = train_final.det_report(z, y)
    VAECondAST.z_mode = "normal"
    fa["reliance"] = rel; fa["vae_ckpt"] = vae
    json.dump(fa, open(f"{a.out}/final.json", "w"), indent=1)
    print("RELIANCE", json.dumps({k: round(v["pr_auc"], 4) for k, v in rel.items()}), flush=True)


if __name__ == "__main__":
    main()
