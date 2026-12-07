"""One-time setup for the demo: download the trained models and the validation images.

Downloads (no GPU, no cost beyond storage reads):
  - final.pt of the six CIFAR-10 depth-study models (seed 0, 40 epochs): plain / ResNet at depths 20, 56, 110
    -> demo/models/<plain20|res20|...>.pt
  - the five CIFAR-10 training batches, from which only the 5,000 VALIDATION images (results/splits/cifar10.npz,
    val_idx) are kept -> demo/val_images.npz. The models never trained on these images. The official test set
    is not used by the demo.

  python demo/prepare_demo.py
"""
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
VOLUME = "resnet-research"
MODELS = {f"{n}{d}": f"cifar10-{n}{d}-bn-relu-he-lr0.1-e40-s0" for n in ("plain", "res") for d in (20, 56, 110)}


def modal_get(remote: str, local: Path):
    modal = Path(sys.executable).with_name("modal.exe")
    subprocess.run([str(modal if modal.exists() else "modal"), "volume", "get", VOLUME, remote, str(local), "--force"],
                   check=True)


def main():
    (DEMO / "models").mkdir(exist_ok=True)
    for name, run_id in MODELS.items():
        out = DEMO / "models" / f"{name}.pt"
        if not out.exists():
            modal_get(f"runs/{run_id}/final.pt", out)

    out = DEMO / "val_images.npz"
    if out.exists():
        print("already there:", out.relative_to(ROOT))
        return
    with tempfile.TemporaryDirectory() as tmp:
        xs, ys = [], []
        for b in range(1, 6):
            f = Path(tmp) / f"data_batch_{b}"
            modal_get(f"data/cifar10/cifar-10-batches-py/data_batch_{b}", f)
            with open(f, "rb") as fh:  # official CIFAR-10 files (pickled numpy arrays)
                d = pickle.load(fh, encoding="bytes")
            xs.append(d[b"data"].reshape(-1, 3, 32, 32))
            ys.append(np.asarray(d[b"labels"], dtype=np.int64))
    x, y = np.concatenate(xs), np.concatenate(ys)  # same order as torchvision's CIFAR10(train=True)
    val_idx = np.load(ROOT / "results" / "splits" / "cifar10.npz")["val_idx"]
    np.savez_compressed(out, x=x[val_idx], y=y[val_idx], val_idx=val_idx)
    print("wrote", out.relative_to(ROOT), x[val_idx].shape)


if __name__ == "__main__":
    main()
