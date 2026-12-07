"""Loading the demo models and preparing images, shared by demo/app.py and demo/verify_demo.py."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.cifar_resnet import CifarResNet  # noqa: E402

DEMO = ROOT / "demo"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
NETS = {"plain": False, "ResNet": True}
DEPTHS = (20, 56, 110)
RUN_ID = "cifar10-{tag}{depth}-bn-relu-he-lr0.1-e40-s0"

_split = np.load(ROOT / "results" / "splits" / "cifar10.npz")
MEAN = torch.from_numpy(_split["pixel_mean"]).view(1, 3, 32, 32)
STD = torch.from_numpy(_split["channel_std"]).view(1, 3, 1, 1)


def tag(net: str) -> str:
    return "res" if net == "ResNet" else "plain"


def load_model(net: str, depth: int) -> torch.nn.Module:
    m = CifarResNet(depth, residual=NETS[net], norm="bn", act="relu")
    sd = torch.load(DEMO / "models" / f"{tag(net)}{depth}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    return m.eval()


def load_val():
    d = np.load(DEMO / "val_images.npz")
    return d["x"], d["y"]  # uint8 (5000, 3, 32, 32), int64 (5000,)


def normalise(x_uint8: np.ndarray) -> torch.Tensor:
    """Same preprocessing as training (training/data.py): /255, minus the mean image, divided by channel std."""
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).float()
    if x.dim() == 3:
        x = x.unsqueeze(0)
    return (x / 255 - MEAN) / STD


@torch.no_grad()
def predict(model, x_uint8: np.ndarray) -> np.ndarray:
    """Class probabilities, shape (N, 10)."""
    return torch.softmax(model(normalise(x_uint8)), 1).numpy()
