"""Phase 2b: fixed, stratified train/validation splits and normalisation statistics for each dataset.

Each official *training* set is split once into a training part and a validation part (the official
test set is never touched here; it is used only for the final evaluation). Every training seed
(0, 1, 2) uses the same split, so seeds change only the weight initialisation and data order.

    modal run experiments/make_splits.py

Runs on a small CPU container in Modal (well under a minute) and saves:
  - /vol/splits/<dataset>.npz on the Volume (read by the trainer), and the same files in results/splits/
  - results/summaries/splits.json: sizes, class counts, statistics, checks and a fingerprint (SHA-256)
    of the index arrays, so anyone can confirm later that the same split was used.

Each .npz holds:
  train_idx, val_idx   positions in the official training set (sorted, int32)
  pixel_mean           mean image (3, 32, 32) of the training part, pixel values scaled to [0, 1]
                       (He et al. 2016 subtract the per-pixel mean)
  channel_mean/std     per-channel mean and standard deviation of the training part, [0, 1] scale
"""
import json
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = "resnet-research"
VOL = "/vol"
SPLITS_DIR = PROJECT_ROOT / "results" / "splits"
SUMMARY_OUT = PROJECT_ROOT / "results" / "summaries" / "splits.json"

SPLIT_SEED = 0  # fixed before any run; never changed
# Validation images per class. CIFAR-10: 5,000 in total (500 per class), the 45k/5k split of He et al.
# CIFAR-100: also 5,000 (50 per class). SVHN is imbalanced, so it uses 10% of each class instead.
VAL_PER_CLASS = {"cifar10": 500, "cifar100": 50}
SVHN_VAL_FRACTION = 0.10

image = modal.Image.debian_slim(python_version="3.11").pip_install_from_requirements(
    str(PROJECT_ROOT / "requirements.txt"))
volume = modal.Volume.from_name(VOLUME_NAME)
app = modal.App("make-splits", image=image)


def stratified_split(labels, n_val_per_class: dict, seed: int):
    """Pick n_val_per_class[c] random images of each class c for validation; the rest are training."""
    import numpy as np
    rng = np.random.default_rng(seed)
    val = []
    for c in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == c)
        val.append(rng.choice(members, size=n_val_per_class[c], replace=False))
    val_idx = np.sort(np.concatenate(val)).astype(np.int32)
    train_idx = np.setdiff1d(np.arange(len(labels)), val_idx).astype(np.int32)
    return train_idx, val_idx


@app.function(volumes={VOL: volume}, cpu=2, memory=4096, timeout=15 * 60)
def make_splits() -> dict:
    import hashlib
    import io
    import os

    import numpy as np
    from torchvision import datasets

    def load(name):
        root = f"{VOL}/data/{name}"
        if name == "cifar10":
            ds = datasets.CIFAR10(root, train=True, download=False)
            return ds.data.transpose(0, 3, 1, 2), np.asarray(ds.targets)
        if name == "cifar100":
            ds = datasets.CIFAR100(root, train=True, download=False)
            return ds.data.transpose(0, 3, 1, 2), np.asarray(ds.targets)
        ds = datasets.SVHN(root, split="train", download=False)
        return ds.data, np.asarray(ds.labels)  # already (N, 3, 32, 32)

    def fingerprint(*arrays):
        h = hashlib.sha256()
        for a in arrays:
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    os.makedirs(f"{VOL}/splits", exist_ok=True)
    summary, files = {}, {}
    for name in ("cifar10", "cifar100", "svhn"):
        x, y = load(name)  # x: uint8 (N, 3, 32, 32)
        n_classes = int(y.max()) + 1
        counts = np.bincount(y, minlength=n_classes)
        if name == "svhn":
            n_val = {c: int(round(SVHN_VAL_FRACTION * counts[c])) for c in range(n_classes)}
        else:
            n_val = {c: VAL_PER_CLASS[name] for c in range(n_classes)}

        train_idx, val_idx = stratified_split(y, n_val, SPLIT_SEED)
        again = stratified_split(y, n_val, SPLIT_SEED)  # same seed must give the identical split

        # Statistics from the training part only (exact integer sums, then scaled to [0, 1]).
        xt = x[train_idx]
        n_px = len(train_idx) * 32 * 32
        pixel_mean = (xt.sum(axis=0, dtype=np.int64) / len(train_idx) / 255).astype(np.float32)
        ch_sum = xt.sum(axis=(0, 2, 3), dtype=np.int64)
        ch_sq = (xt.astype(np.int64) ** 2).sum(axis=(0, 2, 3))
        ch_mean = ch_sum / n_px
        ch_std = np.sqrt(ch_sq / n_px - ch_mean ** 2)
        full_mean = x.sum(axis=(0, 2, 3), dtype=np.int64) / (len(y) * 32 * 32)

        val_counts = np.bincount(y[val_idx], minlength=n_classes)
        train_counts = np.bincount(y[train_idx], minlength=n_classes)
        checks = {
            "disjoint": len(np.intersect1d(train_idx, val_idx)) == 0,
            "covers_whole_training_set": len(train_idx) + len(val_idx) == len(y)
                                         and np.array_equal(np.union1d(train_idx, val_idx), np.arange(len(y))),
            "val_counts_as_planned": all(val_counts[c] == n_val[c] for c in range(n_classes)),
            "train_counts_are_the_rest": np.array_equal(train_counts, counts - val_counts),
            "same_seed_same_split": np.array_equal(train_idx, again[0]) and np.array_equal(val_idx, again[1]),
            "stats_finite_and_in_range": bool(np.isfinite(pixel_mean).all() and (ch_std > 0).all()
                                              and pixel_mean.min() >= 0 and pixel_mean.max() <= 1),
        }

        buf = io.BytesIO()
        np.savez(buf, train_idx=train_idx, val_idx=val_idx, pixel_mean=pixel_mean,
                 channel_mean=(ch_mean / 255).astype(np.float32), channel_std=(ch_std / 255).astype(np.float32))
        with open(f"{VOL}/splits/{name}.npz", "wb") as f:
            f.write(buf.getvalue())
        files[name] = buf.getvalue()

        summary[name] = {
            "split_seed": SPLIT_SEED,
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "train_class_counts": train_counts.tolist(),
            "val_class_counts": val_counts.tolist(),
            "channel_mean_train_part": [round(float(v) / 255, 5) for v in ch_mean],
            "channel_std_train_part": [round(float(v) / 255, 5) for v in ch_std],
            "channel_mean_whole_training_set": [round(float(v) / 255, 5) for v in full_mean],
            "sha256_train_idx_val_idx": fingerprint(train_idx, val_idx),
            "checks": {k: bool(v) for k, v in checks.items()},
            "passed": bool(all(checks.values())),
        }
        print(f"[{name}] train {len(train_idx):,} / val {len(val_idx):,}, val per class "
              f"{val_counts.min()}-{val_counts.max()}, checks "
              f"{'ALL PASS' if summary[name]['passed'] else 'FAILED: ' + str(checks)}", flush=True)
    volume.commit()
    return {"summary": summary, "files": files}


@app.local_entrypoint()
def main():
    out = make_splits.remote()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in out["files"].items():
        (SPLITS_DIR / f"{name}.npz").write_bytes(data)
    SUMMARY_OUT.write_text(json.dumps(out["summary"], indent=2))
    print(f"\nSaved {SUMMARY_OUT} and results/splits/*.npz")
    for name, s in out["summary"].items():
        print(f"  {name:9s} train {s['train_size']:>6,}  val {s['val_size']:>5,}  "
              f"{'PASS' if s['passed'] else 'FAIL'}  sha256 {s['sha256_train_idx_val_idx'][:16]}…")
    if not all(s["passed"] for s in out["summary"].values()):
        raise SystemExit("Some split checks FAILED - see the summary.")
