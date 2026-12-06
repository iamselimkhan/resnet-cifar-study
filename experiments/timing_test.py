"""Step 0 of the $25 plan: a short timing test on Modal T4 and L4, to forecast the project's GPU time and cost.

Nothing here is a training result. Each configuration trains for only ~120 iterations, to measure speed.
The model is a compact stand-in for the CIFAR ResNet of He et al. (2016) (depth 6n+2, widths 16/32/64,
option-A shortcuts), with the same layer shapes the real experiments will use. The real model code is
written in Phase 3.

Run from the project folder (with .venv active):
    modal deploy experiments/timing_test.py         # 1. install on Modal (once, and after every edit)
    python experiments/timing_test.py launch        # 2. start the T4 and L4 tests; returns immediately
    python experiments/timing_test.py status        # 3. still running?
    python experiments/timing_test.py collect       # 4. save results/summaries/timing_test.json + forecast

Each GPU writes /vol/timing/timing_<gpu>.json after every configuration, so a crash keeps what finished.
"""
import datetime
import json
import sys
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "timing-test"
VOLUME_NAME = "resnet-research"
VOL = "/vol"
CALLS_FILE = PROJECT_ROOT / "runs" / "timing_calls.json"
OUT_FILE = PROJECT_ROOT / "results" / "summaries" / "timing_test.json"

# Container size, pinned so the real runs can reuse exactly the same values (speed and the CPU/memory
# part of the bill both depend on it). The data lives on the GPU, so the CPU only launches kernels.
CPU_CORES = 2.0
MEMORY_MB = 6144

image = modal.Image.debian_slim(python_version="3.11").pip_install_from_requirements(
    str(PROJECT_ROOT / "requirements.txt"))
volume = modal.Volume.from_name(VOLUME_NAME)
app = modal.App(APP_NAME, image=image)

BATCH = 128
TRAIN_SIZE = 45_000          # planned training split (50k minus a 5k validation split); an assumption until Phase 2b
VAL_SIZE = 5_000
WARMUP_ITERS = 20
TIMED_ITERS = 100

# (name, depth, residual, norm, amp, track_grads). Every depth in the run list is measured directly.
CONFIGS = (
    [(f"res{d}", d, True, "bn", True, False) for d in (8, 14, 20, 32, 44, 56, 110, 218)]
    + [("plain56", 56, False, "bn", True, False),
       ("plain110", 110, False, "bn", True, False),
       ("res56_fp32", 56, True, "bn", False, False),        # is mixed precision worth it?
       ("res56_gradtrack", 56, True, "bn", True, True),     # per-layer gradient norms every step
       ("res56_groupnorm", 56, True, "gn", True, False),    # R4 normalisation variants
       ("res56_nonorm", 56, True, "none", True, False)]
)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def _measure(gpu_label: str) -> dict:
    import gc
    import os
    import time

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import datasets

    t_entry = time.time()
    out = {"gpu_requested": gpu_label, "entry_utc": _now(), "cpu_cores": CPU_CORES, "memory_mb": MEMORY_MB,
           "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0),
           "batch": BATCH, "train_size": TRAIN_SIZE, "val_size": VAL_SIZE,
           "warmup_iters": WARMUP_ITERS, "timed_iters": TIMED_ITERS, "configs": {}}
    os.makedirs(f"{VOL}/timing", exist_ok=True)
    out_path = f"{VOL}/timing/timing_{gpu_label}.json"

    def save():
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        volume.commit()

    torch.backends.cudnn.benchmark = True
    dev = "cuda"

    # ---- data: CIFAR-10 from the Volume, kept on the GPU as uint8 -----------------------------
    ds = datasets.CIFAR10(f"{VOL}/data/cifar10", train=True, download=False)
    x_all = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().to(dev)     # (50000,3,32,32) uint8
    y_all = torch.tensor(ds.targets, device=dev)
    x_tr, y_tr = x_all[:TRAIN_SIZE], y_all[:TRAIN_SIZE]                             # timing only: not the real split
    x_va, y_va = x_all[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE], y_all[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]
    mean = (x_tr.float().mean((0, 2, 3)) / 255).view(1, 3, 1, 1)
    std = (x_tr.float().std((0, 2, 3)) / 255).view(1, 3, 1, 1)
    torch.cuda.synchronize()
    out["data_ready_s"] = round(time.time() - t_entry, 2)

    ar = torch.arange(32, device=dev)

    def augment(xb):  # random 32x32 crop from a 4-pixel zero-padded image, plus a random horizontal flip
        b = xb.shape[0]
        xp = F.pad(xb, (4, 4, 4, 4))
        oy = torch.randint(0, 9, (b,), device=dev)
        ox = torch.randint(0, 9, (b,), device=dev)
        iy = (oy[:, None] + ar)[:, :, None]
        ix = (ox[:, None] + ar)[:, None, :]
        xc = xp[torch.arange(b, device=dev)[:, None, None], :, iy, ix].permute(0, 3, 1, 2)  # (b,3,32,32)
        flip = torch.rand(b, device=dev) < 0.5
        xc = torch.where(flip[:, None, None, None], xc.flip(3), xc)
        return xc

    def normalise(xb):
        return ((xb.float() / 255 - mean) / std).contiguous(memory_format=torch.channels_last)

    # ---- timing stand-in for the CIFAR ResNet ---------------------------------------------------
    def norm_layer(kind, c):
        return {"bn": lambda: nn.BatchNorm2d(c), "gn": lambda: nn.GroupNorm(min(8, c), c),
                "none": lambda: nn.Identity()}[kind]()

    class Block(nn.Module):
        def __init__(self, cin, cout, stride, residual, norm):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.n1 = norm_layer(norm, cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.n2 = norm_layer(norm, cout)
            self.residual, self.stride, self.pad = residual, stride, cout - cin

        def forward(self, x):
            o = self.n2(self.c2(F.relu(self.n1(self.c1(x)))))
            if self.residual:
                s = x[:, :, ::self.stride, ::self.stride] if self.stride > 1 else x
                if self.pad:  # option A: zero-pad the new channels (no extra parameters)
                    s = F.pad(s, (0, 0, 0, 0, 0, self.pad))
                o = o + s
            return F.relu(o)

    class Net(nn.Module):
        def __init__(self, depth, residual, norm):
            super().__init__()
            n = (depth - 2) // 6
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), norm_layer(norm, 16), nn.ReLU())
            layers, cin = [], 16
            for i, w in enumerate((16, 32, 64)):
                for j in range(n):
                    layers.append(Block(cin, w, 2 if (i > 0 and j == 0) else 1, residual, norm))
                    cin = w
            self.layers = nn.Sequential(*layers)
            self.fc = nn.Linear(64, 10)

        def forward(self, x):
            return self.fc(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1))

    # ---- one configuration ----------------------------------------------------------------------
    def run_config(depth, residual, norm, amp, track):
        model = Net(depth, residual, norm).to(dev).to(memory_format=torch.channels_last)
        conv_ws = [m.weight for m in model.modules() if isinstance(m, nn.Conv2d)]
        opt = torch.optim.SGD(model.parameters(), lr=0.1 if norm != "none" else 0.01,
                              momentum=0.9, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        perm = torch.randperm(TRAIN_SIZE, device=dev)
        grad_log = []

        def step(i):
            idx = perm[(i * BATCH) % (TRAIN_SIZE - BATCH):][:BATCH]
            xb, yb = normalise(augment(x_tr[idx])), y_tr[idx]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if track:  # the version we will ship: unscale, all norms on the GPU, one transfer per step
                scaler.unscale_(opt)
                grad_log.append(torch.stack(torch._foreach_norm([w.grad for w in conv_ws])).float().cpu())
            scaler.step(opt)
            scaler.update()

        model.train()
        for i in range(WARMUP_ITERS):
            step(i)
        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(WARMUP_ITERS, WARMUP_ITERS + TIMED_ITERS):
            step(i)
        torch.cuda.synchronize()
        s_per_iter = (time.time() - t0) / TIMED_ITERS

        model.eval()  # validation pass over the 5k validation images
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            for _ in range(2):  # first pass warms up cudnn for the eval shapes; second is timed
                torch.cuda.synchronize()
                t1 = time.time()
                for k in range(0, VAL_SIZE, 1000):
                    model(normalise(x_va[k:k + 1000])).argmax(1)
                torch.cuda.synchronize()
                eval_s = time.time() - t1

        iters_per_epoch = -(-TRAIN_SIZE // BATCH)
        return {"params": sum(p.numel() for p in model.parameters()),
                "s_per_iter": round(s_per_iter, 5),
                "train_s_per_epoch": round(s_per_iter * iters_per_epoch, 2),
                "eval_s_per_epoch": round(eval_s, 3),
                "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "grad_norms_logged": len(grad_log)}

    for name, depth, residual, norm, amp, track in CONFIGS:
        t_cfg = time.time()
        torch.cuda.reset_peak_memory_stats()
        try:
            r = run_config(depth, residual, norm, amp, track)
            r["status"] = "ok"
        except Exception as e:  # keep going: one failed configuration must not lose the others
            r = {"status": f"failed: {type(e).__name__}: {e}"}
        r.update({"depth": depth, "residual": residual, "norm": norm, "amp": amp, "track_grads": track,
                  "config_wall_s": round(time.time() - t_cfg, 2)})
        out["configs"][name] = r
        print(f"[{gpu_label}] {name}: {r}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        save()

    out["total_wall_s"] = round(time.time() - t_entry, 2)
    out["exit_utc"] = _now()
    save()
    return out


FN_KW = dict(volumes={VOL: volume}, cpu=CPU_CORES, memory=MEMORY_MB, timeout=30 * 60, retries=0,
             scaledown_window=2)  # shut the container down 2 s after it finishes (idle time is billed)


@app.function(gpu="T4", **FN_KW)
def time_t4() -> dict:
    return _measure("T4")


@app.function(gpu="L4", **FN_KW)
def time_l4() -> dict:
    return _measure("L4")


# ---------------------------------------------------------------------------------------------
# Laptop side: launch, status, collect + forecast. Nothing here needs torch.
# ---------------------------------------------------------------------------------------------
FUNCTIONS = {"T4": "time_t4", "L4": "time_l4"}

# Modal list prices (USD per hour) used for the forecast; checked against the real bill after the test.
GPU_PRICE = {"T4": 0.59, "L4": 0.80}
CPU_PRICE_PER_CORE_H = 0.0473
MEM_PRICE_PER_GIB_H = 0.0080


def _run_list():
    """The $25 plan (PROJECT_LOG.md section 5) as individual training runs: (step, dataset, config, epochs).

    Assumptions: Step 4 runs at depth 56 (the real depth is chosen after the sweep); LN costs the same
    as GN; activation/init/clipping/LR variants cost the same as the BN baseline; Step 5 re-runs
    plain/residual 20, 56, 110 with gradient tracking. Baselines (Step 6) are not GPU-timed here.
    """
    runs = []
    for d in (20, 32, 44, 56):
        runs.append(("1 reproduction", "cifar10", ("res", d, "bn"), 164))
    for d in (8, 14, 20, 32, 44, 56, 110):
        for kind in ("plain", "res"):
            runs.append(("2 depth sweep", "cifar10", (kind, d, "bn"), 40))
    for _seed in (1, 2):
        for d in (20, 56):
            for kind in ("plain", "res"):
                runs.append(("2 depth sweep", "cifar10", (kind, d, "bn"), 40))
    runs.append(("2 depth sweep", "cifar10", ("res", 218, "bn"), 20))
    for ds in ("cifar100", "svhn"):
        for d in (20, 56, 110):
            for kind in ("plain", "res"):
                runs.append(("3 cross-dataset", ds, (kind, d, "bn"), 40))
    for kind in ("plain", "res"):
        for norm in ("gn", "ln", "none"):
            runs.append(("4 alternative fixes", "cifar10", (kind, 56, norm), 40))
        for _variant in ("xavier", "orthogonal", "clip", "act1", "act2", "low_lr"):
            runs.append(("4 alternative fixes", "cifar10", (kind, 56, "bn"), 40))
    runs.append(("4 alternative fixes", "cifar10", ("res", 56, "bn"), 40))  # zero-init residual
    for d in (20, 56, 110):
        for kind in ("plain", "res"):
            runs.append(("5 gradient tracking", "cifar10", (kind, d, "bn+track"), 40))
    return runs


DATA_FACTOR = {"cifar10": 1.0, "cifar100": 1.0, "svhn": 65_931 / 45_000}  # SVHN: 73,257 minus a 10% val split


def _epoch_seconds(cfgs: dict, kind: str, depth: int, norm: str) -> tuple[float, float]:
    """(train, eval) seconds per epoch for one run, from measured configurations."""
    def get(name):
        c = cfgs[name]
        return c["train_s_per_epoch"], c["eval_s_per_epoch"]
    tr, ev = get(f"res{depth}")
    if kind == "plain":  # same layers minus the shortcut add: scale by the measured plain/res ratio
        pd = 110 if depth >= 110 else 56
        ratio = cfgs[f"plain{pd}"]["train_s_per_epoch"] / cfgs[f"res{pd}"]["train_s_per_epoch"]
        tr *= ratio
    base = cfgs["res56"]["train_s_per_epoch"]
    if norm in ("gn", "ln"):
        tr *= cfgs["res56_groupnorm"]["train_s_per_epoch"] / base
    elif norm == "none":
        tr *= cfgs["res56_nonorm"]["train_s_per_epoch"] / base
    elif norm == "bn+track":
        tr *= cfgs["res56_gradtrack"]["train_s_per_epoch"] / base
    return tr, ev


def forecast(result: dict, startup_s: float) -> dict:
    cfgs = result["configs"]
    gpu = result["gpu_requested"]
    rate = GPU_PRICE[gpu] + CPU_CORES * CPU_PRICE_PER_CORE_H + MEMORY_MB / 1024 * MEM_PRICE_PER_GIB_H
    per_step, total_h = {}, 0.0
    for step, ds, (kind, depth, norm), epochs in _run_list():
        tr, ev = _epoch_seconds(cfgs, kind, depth, norm)
        hours = (epochs * (tr + ev) * DATA_FACTOR[ds] + startup_s) / 3600
        s = per_step.setdefault(step, {"runs": 0, "gpu_hours": 0.0})
        s["runs"] += 1
        s["gpu_hours"] += hours
        total_h += hours
    for s in per_step.values():
        s["gpu_hours"] = round(s["gpu_hours"], 2)
        s["usd"] = round(s["gpu_hours"] * rate, 2)
    return {"usd_per_hour_incl_cpu_mem": round(rate, 3), "startup_s_per_run": round(startup_s, 1),
            "steps": per_step, "total_gpu_hours": round(total_h, 2), "total_usd": round(total_h * rate, 2)}


def _load_calls() -> dict:
    return json.loads(CALLS_FILE.read_text()) if CALLS_FILE.exists() else {}


def _call_state(call_id: str) -> str:
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return "finished"
    except Exception as e:  # still running -> Modal raises a timeout error after waiting 0 s
        return "running" if "Timeout" in type(e).__name__ else f"failed ({type(e).__name__}: {e})"


def launch() -> None:
    calls = _load_calls()
    if any(_call_state(c["call_id"]) == "running" for c in calls.values()):
        raise SystemExit("A timing test is still running; see `status`.")
    for gpu, fn_name in FUNCTIONS.items():
        call = modal.Function.from_name(APP_NAME, fn_name).spawn()
        calls[gpu] = {"call_id": call.object_id, "launched_utc": _now()}
        print(f"Launched {gpu}: {call.object_id}")
    CALLS_FILE.parent.mkdir(exist_ok=True)
    CALLS_FILE.write_text(json.dumps(calls, indent=2))


def status() -> None:
    for gpu, c in _load_calls().items():
        print(f"  {gpu}  {c['call_id']}  launched {c['launched_utc']}  -> {_call_state(c['call_id'])}")


def collect() -> None:
    vol = modal.Volume.from_name(VOLUME_NAME)
    calls = _load_calls()
    report = {}
    for gpu in FUNCTIONS:
        r = json.loads(b"".join(vol.read_file(f"timing/timing_{gpu}.json")))
        if "exit_utc" not in r:
            raise SystemExit(f"{gpu} has not finished yet.")
        launched = datetime.datetime.fromisoformat(calls[gpu]["launched_utc"])
        entered = datetime.datetime.fromisoformat(r["entry_utc"])
        r["queue_and_container_start_s"] = round((entered - launched).total_seconds(), 1)
        startup = r["queue_and_container_start_s"] + r["data_ready_s"]
        failed = [n for n, c in r["configs"].items() if c["status"] != "ok"]
        r["forecast"] = forecast(r, startup) if not failed else f"not computed: failed configs {failed}"
        report[gpu] = r
    OUT_FILE.write_text(json.dumps(report, indent=2))
    print(f"Saved {OUT_FILE}\n")
    for gpu, r in report.items():
        print(f"{gpu} ({r['device']}): total wall {r['total_wall_s']} s, start-up "
              f"{r['queue_and_container_start_s']} s + data {r['data_ready_s']} s")
        for n, c in r["configs"].items():
            if c["status"] == "ok":
                print(f"  {n:16s} train {c['train_s_per_epoch']:7.1f} s/epoch  eval {c['eval_s_per_epoch']:5.2f} s"
                      f"  mem {c['peak_gpu_mem_gb']:5.2f} GB")
            else:
                print(f"  {n:16s} {c['status']}")
        f = r["forecast"]
        if isinstance(f, dict):
            for step, s in f["steps"].items():
                print(f"  forecast {step:22s} {s['runs']:3d} runs  {s['gpu_hours']:6.2f} h  ${s['usd']:6.2f}")
            print(f"  forecast TOTAL {f['total_gpu_hours']} GPU-h  ${f['total_usd']}  "
                  f"(at ${f['usd_per_hour_incl_cpu_mem']}/h)\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"launch": launch, "status": status, "collect": collect}.get(
        cmd, lambda: sys.exit("Usage: python experiments/timing_test.py launch | status | collect"))()
