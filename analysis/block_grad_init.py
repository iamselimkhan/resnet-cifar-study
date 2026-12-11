"""Activation gradients at initialisation: the loss gradient with respect to each block's OUTPUT.

Why this script exists. The depth-study figures (fig5, fig6, gradient_spread_init) show WEIGHT-gradient
norms ||dL/dW_l||. The chain-rule argument for residual networks is about ACTIVATION gradients
||dL/dx_l||. The two are related (dL/dW_l is built from dL/dx_l and the layer's input) but not the same.
The trainer's probe records both; only the weight gradients were exported from the Modal Volume. This
script re-creates the initial state of the CIFAR-10 depth-study runs on the CPU and measures both
quantities with the project's own probe(), so the activation-gradient claim rests on its own data.

Exactly as in the trainer (training/trainer.py, seed 0):
  - torch.manual_seed(0), then the model is built (the runs built it on the CPU before moving it to the GPU,
    so the initial weights are identical);
  - probe batch = 256 images of the training part, indices arange(256) * (45000 // 256), no augmentation;
  - preprocessing = /255, minus the per-pixel mean image, divided by the per-channel std (from the split file);
  - probe() in float32.
Check: the weight-gradient maximum per network is compared with the logged table gradient_spread_init.

Usage: python analysis/block_grad_init.py <folder containing cifar-10-batches-py>
Writes results/tables/block_output_grad_init.{csv,md}. Trains nothing; uses no validation or test images.
"""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.cifar_resnet import CifarResNet  # noqa: E402
from training.trainer import probe  # noqa: E402

DEPTHS = (8, 14, 20, 32, 44, 56, 80, 110, 164)


def load_cifar10_train(folder: Path):
    xs, ys = [], []
    for i in range(1, 6):
        with open(folder / "cifar-10-batches-py" / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32))
        ys.extend(d[b"labels"])
    return np.concatenate(xs), np.asarray(ys, dtype=np.int64)


def main():
    x, y = load_cifar10_train(Path(sys.argv[1]))
    s = np.load(ROOT / "results" / "splits" / "cifar10.npz")
    tr = s["train_idx"]
    mean = torch.from_numpy(s["pixel_mean"]).view(1, 3, 32, 32)
    std = torch.from_numpy(s["channel_std"]).view(1, 3, 1, 1)
    n = len(tr)
    pidx = np.arange(256) * (n // 256)
    xb = (torch.from_numpy(x[tr][pidx]).float() / 255 - mean) / std
    yb = torch.from_numpy(y[tr][pidx])

    logged = {}
    with open(ROOT / "results" / "tables" / "gradient_spread_init.csv") as f:
        for r in csv.DictReader(f):
            logged[(r["net"], int(r["depth"]))] = float(r["max_layer_grad"])

    rows = []
    for net, residual in (("plain", False), ("ResNet", True)):
        for depth in DEPTHS:
            torch.manual_seed(0)
            model = CifarResNet(depth, residual=residual)
            p = probe(model, xb, yb)
            w = np.array([v[0] for v in p["params"].values()], dtype=float)
            g = np.array(p["blocks"]["out_grad"], dtype=float)  # block 1 (input side) ... block N (output side)
            rows.append({
                "net": net, "depth": depth, "blocks": len(g),
                "weight_grad_max": f"{w.max():.4g}", "logged_weight_grad_max": f"{logged[(net, depth)]:.4g}",
                "act_grad_first_block": f"{g[0]:.4g}", "act_grad_last_block": f"{g[-1]:.4g}",
                "act_grad_max": f"{g.max():.4g}", "act_grad_min": f"{g.min():.4g}",
                "act_ratio_first_to_last": f"{g[0] / g[-1]:.4g}", "act_ratio_max_to_min": f"{g.max() / g.min():.4g}",
                "block_of_act_max": int(g.argmax()) + 1,
            })
            print({k: rows[-1][k] for k in ("net", "depth", "weight_grad_max", "logged_weight_grad_max",
                                            "act_grad_first_block", "act_grad_last_block", "act_ratio_max_to_min")},
                  flush=True)

    out = ROOT / "results" / "tables" / "block_output_grad_init"
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(out.with_suffix(".md"), "w") as f:
        f.write("| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(v) for v in r.values()) + " |\n")
    print("wrote", out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
