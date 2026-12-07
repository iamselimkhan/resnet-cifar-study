"""Data for the Modal containers: images live on the GPU as uint8, and every step of augmentation and
normalisation runs there too (the container has only 2 CPU cores).

Splits come from /vol/splits/<name>.npz (experiments/make_splits.py): a fixed, stratified train/validation
split of each official *training* set. The official test set is read only by load_test(), which only the
final evaluation (experiments/runs.py: evaluate_test) calls; the trainer never imports it.

Preprocessing (He et al. 2016, section 4.2, plus one logged deviation):
  - pixel values are scaled to [0, 1], the per-pixel mean image of the training part is subtracted
    (the paper) and the result is divided by the per-channel standard deviation (deviation: the paper
    does not divide; dividing keeps the same inputs scale for the non-BN ablations).
  - training augmentation: pad 4 pixels with zeros *after* normalisation (zero = the mean image, as in the
    paper's mean-subtracted inputs), take a random 32x32 crop, and flip horizontally with probability 0.5.
    SVHN is not flipped (digits are not mirror-symmetric).
"""
import numpy as np
import torch
import torch.nn.functional as F

VOL = "/vol"
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "svhn": 10}
FLIP = {"cifar10": True, "cifar100": True, "svhn": False}


def _official(name: str, train: bool):
    """The official split as (uint8 array (N, 3, 32, 32), int64 labels (N,))."""
    from torchvision import datasets
    root = f"{VOL}/data/{name}"
    if name == "cifar10":
        ds = datasets.CIFAR10(root, train=train, download=False)
        return ds.data.transpose(0, 3, 1, 2), np.asarray(ds.targets, dtype=np.int64)
    if name == "cifar100":
        ds = datasets.CIFAR100(root, train=train, download=False)
        return ds.data.transpose(0, 3, 1, 2), np.asarray(ds.targets, dtype=np.int64)
    if name == "svhn":
        ds = datasets.SVHN(root, split="train" if train else "test", download=False)
        return ds.data, np.asarray(ds.labels, dtype=np.int64)
    raise ValueError(f"unknown dataset {name!r}")


def load_stats(name: str, device):
    s = np.load(f"{VOL}/splits/{name}.npz")
    mean = torch.from_numpy(s["pixel_mean"]).to(device).view(1, 3, 32, 32)
    std = torch.from_numpy(s["channel_std"]).to(device).view(1, 3, 1, 1)
    return mean, std


def load_train_val(name: str, device, n_train: int | None = None, n_val: int | None = None) -> dict:
    """Training and validation parts of the official training set, on `device`.

    n_train / n_val take the first n images of each part (only for quick smoke tests).
    """
    x, y = _official(name, train=True)
    s = np.load(f"{VOL}/splits/{name}.npz")
    tr, va = s["train_idx"][:n_train], s["val_idx"][:n_val]
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    mean, std = load_stats(name, device)
    return {"x_train": to(x[tr]), "y_train": to(y[tr]), "x_val": to(x[va]), "y_val": to(y[va]),
            "mean": mean, "std": std, "num_classes": NUM_CLASSES[name], "flip": FLIP[name]}


def load_test(name: str, device) -> dict:
    """The official test set. Used once, at the very end: by evaluate_test (experiments/runs.py) and by the
    classical baselines after their setting is chosen on validation (training/classical.py). Never by the trainer."""
    x, y = _official(name, train=False)
    mean, std = load_stats(name, device)
    return {"x_test": torch.from_numpy(x).to(device), "y_test": torch.from_numpy(y).to(device),
            "mean": mean, "std": std, "num_classes": NUM_CLASSES[name]}


def normalise(x_uint8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x_uint8.float() / 255 - mean) / std


def augment(x: torch.Tensor, flip: bool, gen: torch.Generator) -> torch.Tensor:
    """Random crop from a 4-pixel zero-padded image (+ random horizontal flip); x is normalised (B, 3, 32, 32)."""
    b, dev = x.shape[0], x.device
    xp = F.pad(x, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (b,), device=dev, generator=gen)
    ox = torch.randint(0, 9, (b,), device=dev, generator=gen)
    ar = torch.arange(32, device=dev)
    iy = (oy[:, None] + ar)[:, :, None]
    ix = (ox[:, None] + ar)[:, None, :]
    out = xp[torch.arange(b, device=dev)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)
    if flip:
        f = torch.rand(b, device=dev, generator=gen) < 0.5
        out = torch.where(f[:, None, None, None], out.flip(3), out)
    return out.contiguous()
