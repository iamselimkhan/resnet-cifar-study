"""Phase 2a: download CIFAR-10, CIFAR-100 and SVHN into the Modal Volume and verify them.

The job runs entirely on Modal, so the laptop can sleep or be switched off while it runs.
(Earlier attempts used `modal run`, which depends on the laptop staying connected; they were
cancelled when Windows Modern Standby turned off Wi-Fi. See PROJECT_LOG.md.)

Run from the project folder (with .venv active):
    modal deploy experiments/download_datasets.py               # 1. install the function on Modal (once, and after every edit)
    python experiments/download_datasets.py launch cifar10 cifar100   # 2. start downloads; returns immediately
    python experiments/download_datasets.py status              # 3. are they still running?
    python experiments/download_datasets.py collect             # 4. save results/summaries/dataset_manifest.json

What each download does, on a CPU container in Modal (no GPU needed), one container per dataset:
  1. Downloads the files with curl (automatic retry + resume) into the Volume "resnet-research"
     under /vol/data/<name>. SVHN comes from its official Stanford server; CIFAR comes from
     Hugging Face copies, because the official Toronto server is very slow (~30-60 KB/s).
  2. Checks each file against its published MD5 checksum. A file that fails is deleted and
     downloaded once more from scratch; if it fails again the job stops with an error.
  3. Opens each dataset with torchvision (which checks MD5 again and extracts), checks image count,
     shape, data type and label range for each split, and writes /vol/data/manifest_<name>.json.

`launch` refuses to start while an earlier download is still running, so two jobs never write
the same file. The IDs of launched jobs are kept in runs/download_calls.json (not in git).
This script does NOT create the train/validation split; that is the next step.
"""
import json
import sys
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "download-datasets"
VOLUME_NAME = "resnet-research"
VOL = "/vol"
DATA_ROOT = f"{VOL}/data"
CALLS_FILE = PROJECT_ROOT / "runs" / "download_calls.json"
MANIFEST_OUT = PROJECT_ROOT / "results" / "summaries" / "dataset_manifest.json"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl")
    .pip_install_from_requirements(str(PROJECT_ROOT / "requirements.txt"))
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)

# Official download URLs (the same ones torchvision uses). The files are saved under the names
# torchvision expects and must match torchvision's published MD5, whichever server they come from.
OFFICIAL_SOURCES = {
    "cifar10": ["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"],
    "cifar100": ["https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"],
}
# Where we actually download from. The Toronto server sends only ~30-60 KB/s (about an hour per
# file), so CIFAR comes from Hugging Face copies (~5 MB/s). A copy is accepted only if its MD5
# equals the official checksum, i.e. it is byte-for-byte the official file.
SOURCES = {
    "cifar10": ["https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz"],
    "cifar100": ["https://huggingface.co/datasets/nakroy/cifar100-python/resolve/main/cifar-100-python.tar.gz"],
    "svhn": [
        "http://ufldl.stanford.edu/housenumbers/train_32x32.mat",
        "http://ufldl.stanford.edu/housenumbers/test_32x32.mat",
        # The 531,131-image "extra" split is deliberately not used.
    ],
}
# Official split sizes (dataset web pages / torchvision documentation).
EXPECTED_SIZES = {
    "cifar10": {"train": 50_000, "test": 10_000},
    "cifar100": {"train": 50_000, "test": 10_000},
    "svhn": {"train": 73_257, "test": 26_032},
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "svhn": 10}


@app.function(volumes={VOL: volume}, timeout=4 * 3600, cpu=1, retries=2)
def fetch_and_verify(name: str) -> dict:
    import datetime
    import os
    import platform
    import subprocess
    import time

    import numpy as np
    import torch
    import torchvision
    from torchvision import datasets
    from torchvision.datasets.utils import check_integrity

    root = f"{DATA_ROOT}/{name}"
    os.makedirs(root, exist_ok=True)

    # Published MD5 checksums, taken from torchvision itself (not typed by hand).
    md5 = {
        "cifar-10-python.tar.gz": datasets.CIFAR10.tgz_md5,
        "cifar-100-python.tar.gz": datasets.CIFAR100.tgz_md5,
        **{fname: digest for _, fname, digest in datasets.SVHN.split_list.values()},
    }

    def curl(url: str, path: str, resume: bool) -> None:
        cmd = ["curl", "-L", "-sS", "--fail", "--retry", "50", "--retry-all-errors",
               "--retry-delay", "10", "-o", path, url]
        if resume:
            cmd[4:4] = ["-C", "-"]  # continue a partial file instead of starting over
        subprocess.run(cmd, check=True)

    # 1-2. Download (or resume) each file and check its MD5; skip files already complete and intact.
    for url in SOURCES[name]:
        fname = url.rsplit("/", 1)[1]
        path = f"{root}/{fname}"
        if check_integrity(path, md5[fname]):
            print(f"[{name}] {fname} already complete, MD5 OK - skipping download", flush=True)
            continue
        start = time.time()
        print(f"[{name}] downloading {url}", flush=True)
        curl(url, path, resume=True)
        if not check_integrity(path, md5[fname]):
            print(f"[{name}] {fname} FAILED its MD5 check - deleting it and downloading again "
                  f"from scratch", flush=True)
            os.remove(path)
            curl(url, path, resume=False)
            if not check_integrity(path, md5[fname]):
                raise RuntimeError(f"{fname} failed its MD5 check twice; stopping.")
        size_mb = os.path.getsize(path) / 1e6
        print(f"[{name}] done, MD5 OK: {size_mb:.1f} MB in {(time.time() - start) / 60:.1f} min", flush=True)
        volume.commit()  # keep finished files even if a later step fails

    # 3. Open with torchvision (MD5 check + extraction) and verify each split.
    def load(split: str):
        if name == "cifar10":
            return datasets.CIFAR10(root, train=(split == "train"), download=True)
        if name == "cifar100":
            return datasets.CIFAR100(root, train=(split == "train"), download=True)
        # torchvision already maps SVHN's original label "10" (digit zero) to 0.
        return datasets.SVHN(root, split=split, download=True)

    result = {
        "dataset": name,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        # str(): torch's version object cannot be unpickled on the laptop (no torch there).
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "sources": SOURCES[name],
        "official_sources": OFFICIAL_SOURCES.get(name, SOURCES[name]),
        "md5_checked_by_torchvision": True,
        "splits": {},
    }
    for split, expected in EXPECTED_SIZES[name].items():
        ds = load(split)
        images = ds.data  # uint8 array: CIFAR is (N, 32, 32, 3), SVHN is (N, 3, 32, 32)
        labels = np.asarray(ds.labels if name == "svhn" else ds.targets)
        n_classes = NUM_CLASSES[name]
        class_counts = np.bincount(labels, minlength=n_classes)

        checks = {
            "count_matches_official": len(labels) == expected,
            "one_label_per_image": len(images) == len(labels),
            "images_are_uint8_32x32x3": images.dtype == np.uint8 and sorted(images.shape[1:]) == [3, 32, 32],
            "labels_in_range": int(labels.min()) == 0 and int(labels.max()) == n_classes - 1,
            "every_class_present": bool((class_counts > 0).all()) and len(class_counts) == n_classes,
        }
        print(f"[{name}/{split}] {len(labels):,} images (official {expected:,}), shape {images.shape}, "
              f"class counts {class_counts.min():,}-{class_counts.max():,}", flush=True)
        for check, ok in checks.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {check}", flush=True)

        result["splits"][split] = {
            "num_images": int(len(labels)),
            "expected": expected,
            "array_shape": list(images.shape),
            "num_classes": n_classes,
            "class_counts": class_counts.tolist(),
            "checks": {k: bool(v) for k, v in checks.items()},
            "passed": bool(all(checks.values())),
        }

    result["passed"] = all(s["passed"] for s in result["splits"].values())
    with open(f"{DATA_ROOT}/manifest_{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    volume.commit()
    return result


# ---------------------------------------------------------------------------------------------
# Laptop-side commands. They only talk to the deployed app on Modal; nothing here needs torch.
# ---------------------------------------------------------------------------------------------

def _load_calls() -> dict:
    return json.loads(CALLS_FILE.read_text()) if CALLS_FILE.exists() else {}


def _call_state(call_id: str) -> str:
    """'running', 'finished' or 'failed' for a launched download."""
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return "finished"
    except Exception as e:  # still running -> Modal raises a timeout error after waiting 0 s
        return "running" if "Timeout" in type(e).__name__ else f"failed ({type(e).__name__}: {e})"


def launch(names: list[str]) -> None:
    unknown = [n for n in names if n not in SOURCES]
    if unknown or not names:
        raise SystemExit(f"Give one or more of {list(SOURCES)}; got {names}")
    calls = _load_calls()
    running = [n for n, c in calls.items() if _call_state(c["call_id"]) == "running"]
    if running:
        raise SystemExit(f"Not launching: earlier downloads are still running for {running}. "
                         f"Wait for them (see `status`), so two jobs never write the same file.")
    fn = modal.Function.from_name(APP_NAME, "fetch_and_verify")
    import datetime
    for name in names:
        call = fn.spawn(name)
        calls[name] = {"call_id": call.object_id,
                       "launched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        print(f"Launched {name}: {call.object_id}")
    CALLS_FILE.parent.mkdir(exist_ok=True)
    CALLS_FILE.write_text(json.dumps(calls, indent=2))
    print(f"Call IDs saved to {CALLS_FILE}. The laptop may now sleep; check later with `status`.")


def status() -> None:
    calls = _load_calls()
    if not calls:
        print("No launched downloads recorded.")
    for name, c in calls.items():
        print(f"  {name:9s} {c['call_id']}  launched {c['launched_utc']}  -> {_call_state(c['call_id'])}")


def collect() -> None:
    vol = modal.Volume.from_name(VOLUME_NAME)
    manifest, missing = {}, []
    for name in SOURCES:
        try:
            manifest[name] = json.loads(b"".join(vol.read_file(f"data/manifest_{name}.json")))
        except Exception:
            missing.append(name)
    if missing:
        raise SystemExit(f"No manifest yet for {missing} - not finished (or failed). See `status`.")
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2))
    print(f"Manifest saved to {MANIFEST_OUT}\n\nSummary")
    for name, r in manifest.items():
        for split, info in r["splits"].items():
            print(f"  {name + '/' + split:16s} {info['num_images']:>7,} images  {'PASS' if info['passed'] else 'FAIL'}")
    if not all(r["passed"] for r in manifest.values()):
        raise SystemExit("Some dataset checks FAILED - see the manifest.")
    print("All dataset checks passed.")


if __name__ == "__main__":
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if command == "launch":
        launch(args)
    elif command == "status":
        status()
    elif command == "collect":
        collect()
    else:
        raise SystemExit("Usage: python experiments/download_datasets.py launch <datasets...> | status | collect")
