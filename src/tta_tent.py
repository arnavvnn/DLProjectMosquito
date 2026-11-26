"""Test-time adaptation (Tent, Wang et al. ICLR 2021) for a trained LoRA AST detector.
Adapts only LayerNorm affine parameters of the AST encoder by minimising prediction entropy on the
UNLABELLED windows of one target test set (transductive, labels never used), then re-scores that set.
Deployment reading: a new phone/site provides unlabelled audio before predictions are reported.
   python src/tta_tent.py --run results/runs/det_h0_s0 --split testB [--steps 1 --lr 1e-4]
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score as ap, roc_auc_score as roc
sys.path.insert(0, os.path.dirname(__file__))
from train_lora import ASTClassifier, humbug_tables
from train_final import EvalSet, det_report

g = argparse.ArgumentParser()
g.add_argument("--run", required=True); g.add_argument("--split", default="testB")
g.add_argument("--epochs", type=int, default=1); g.add_argument("--lr", type=float, default=1e-4)
g.add_argument("--bs", type=int, default=32); g.add_argument("--workers", type=int, default=6)
g.add_argument("--root", default=os.environ.get("MOSQ_ROOT", "."))
a = g.parse_args()
torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args = json.load(open(f"{a.run}/final.json"))["args"]
model = ASTClassifier(1, args["lora_r"], args["full_ft"], args["frozen"], n_genus=0).to(dev)
sd = torch.load(f"{a.run}/adapter.pt", map_location=dev)
missing, unexpected = model.load_state_dict(sd, strict=False); assert not unexpected, unexpected
_, _, teA, teB, _ = humbug_tables(a.root); items = {"testA": teA, "testB": teB}[a.split]
ds = EvalSet(items)

@torch.no_grad()
def score():
    model.eval(); Z = []
    for x, y, _ in DataLoader(ds, 64, num_workers=a.workers):
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            Z.append(model(x.to(dev))[0].float().squeeze(-1).cpu())
    return torch.cat(Z).numpy()

y = items.label.values
z0 = score(); before = det_report(z0, y)
# Tent: train only LayerNorm affine parameters of the encoder; everything else frozen
for p in model.parameters(): p.requires_grad = False
params = []
for m in model.ast.modules():
    if isinstance(m, nn.LayerNorm):
        for p in (m.weight, m.bias): p.requires_grad = True; params.append(p)
opt = torch.optim.Adam(params, lr=a.lr)
for ep in range(a.epochs):
    model.train()
    for x, _, _ in DataLoader(ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True):
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            z = model(x.to(dev))[0].float().squeeze(-1)
        p = torch.sigmoid(z).clamp(1e-6, 1 - 1e-6)
        loss = -(p * p.log() + (1 - p) * (1 - p).log()).mean()
        opt.zero_grad(); loss.backward(); opt.step()
z1 = score(); after = det_report(z1, y)
out = {"run": a.run, "split": a.split, "lr": a.lr, "epochs": a.epochs, "before": before, "after": after}
os.makedirs("results/tta", exist_ok=True)
json.dump(out, open(f"results/tta/{os.path.basename(a.run)}_{a.split}_lr{a.lr}.json", "w"), indent=1)
np.savez_compressed(f"results/tta/{os.path.basename(a.run)}_{a.split}_lr{a.lr}.npz", z0=z0, z1=z1, y=y)
print("TTA", os.path.basename(a.run), a.split, "PR %.3f -> %.3f  ROC %.3f -> %.3f  ECE %.3f -> %.3f" % (
    before["pr_auc"], after["pr_auc"], before["roc_auc"], after["roc_auc"], before["ece"], after["ece"]), flush=True)
