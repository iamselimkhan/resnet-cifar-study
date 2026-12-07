"""Phase 3: every training run of the project, launched on Modal T4 GPUs with a budget guard.

    python experiments/runs.py list <step>        # show the runs of a step and their forecast cost
    python experiments/runs.py launch <step>      # deploy the code and start the step's runs (returns at once)
    python experiments/runs.py status [<step>]    # state of every run
    python experiments/runs.py collect            # copy result.json + probes.json to results/runs/<id>/
    python experiments/runs.py gate1|gate2|gate3  # checks before any full run (PROJECT_LOG.md section 5)
    python experiments/runs.py test-eval <steps>  # ONCE, at the very end: test-set errors of the final models
                                                  # (`test-eval baselines` separately, for the MLP and CNN)
    python experiments/runs.py baselines-check    # smoke check of all baselines on small subsets, no test set
    python experiments/runs.py classical-launch   # perceptron + HOG/SVM/RF/DT jobs on CPU (scored on test once)
    python experiments/runs.py classical-status   # state of those jobs

Steps: 1 reproduction, 2 depth sweep, 3 cross-dataset, 4 alternative fixes, vit, gate5 (AMP check),
baselines (MLP and small CNN; the classical baselines are separate CPU jobs).

Safety rules built in:
  - the code is deployed from a clean git tree only, and each run records the git commit;
  - a run id names everything that defines the run, so a run is never trained twice: finished or diverged
    runs are skipped, runs still running are skipped, a run that crashed is relaunched only with --retry;
  - budget guard: money already billed + forecast of runs in flight + forecast of the new runs must stay
    below BUDGET_USD - SAFETY_USD, otherwise nothing is launched;
  - retries=0 (a crash is a bug to look at, not something to repeat), each run gets its own time limit
    (2.5 x its forecast), checkpoints every 5 minutes, and a relaunch resumes from the checkpoint;
  - the test set is read only by evaluate_test, which refuses to run before every run of the given steps
    has ended (and by each classical baseline job, once, after it has chosen its setting on validation);
    has ended.
"""
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # so that the models/training/tests packages are found
    sys.path.insert(0, str(PROJECT_ROOT))

import modal  # noqa: E402

APP_NAME = "resnet-runs"
VOLUME_NAME = "resnet-research"
VOL = "/vol"
CALLS_FILE = PROJECT_ROOT / "runs" / "calls.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "runs"
SUMMARIES = PROJECT_ROOT / "results" / "summaries"

BUDGET_USD = 25.0
SAFETY_USD = 1.0
BILLING_START = "2026-12-06"   # first day this project used Modal
BILLING_LAG_H = 3              # runs that ended this recently may not be billed yet: count their forecast
RATE_USD_PER_H = 0.733         # T4 + 2 CPU + 6 GiB, calibrated against the real bill of the timing test
MAX_TIMEOUT_S = 6 * 3600

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install_from_requirements(str(PROJECT_ROOT / "requirements.txt"))
         .add_local_python_source("models", "training", "tests"))
volume = modal.Volume.from_name(VOLUME_NAME)
app = modal.App(APP_NAME, image=image)
GPU_KW = dict(gpu="T4", volumes={VOL: volume}, cpu=2.0, memory=6144, retries=0, scaledown_window=2)
# Classical baselines: their own image, so the training image above stays exactly as it was.
classical_image = (modal.Image.debian_slim(python_version="3.11")
                   .pip_install_from_requirements(str(PROJECT_ROOT / "requirements.txt"))
                   .pip_install("scikit-learn==1.9.1", "scikit-image==0.26.0")
                   .add_local_python_source("models", "training", "tests"))
CPU_KW = dict(image=classical_image, volumes={VOL: volume}, cpu=4.0, memory=8192, retries=0, scaledown_window=2)
CPU_RATE_USD_PER_H = 4 * 0.0473 + 8 * 0.0080   # Modal list price: per core-hour and per GiB-hour
CLASSICAL_DATASETS = ("cifar10", "cifar100", "svhn")
CLASSICAL_METHODS = ("perceptron", "svm", "rf", "dt")


# =============================================================================================
# Modal side
# =============================================================================================
@app.function(timeout=MAX_TIMEOUT_S, max_containers=10, **GPU_KW)
def train_run(spec: dict) -> dict:
    t0 = time.time()
    from training.trainer import train
    deadline = t0 + spec["timeout_s"] - 180
    r = train(spec, f"{VOL}/runs/{spec['id']}", volume.commit, deadline)
    return {k: r.get(k) for k in ("id", "status", "reason", "epochs_done", "final_val_err", "best_val_err")}


@app.function(timeout=3600, **GPU_KW)
def run_tests() -> dict:
    import traceback

    import tests.test_core as tc
    out = {}
    for name in [n for n in vars(tc) if n.startswith("test_")]:
        t = time.time()
        try:
            getattr(tc, name)()
            out[name] = {"ok": True}
        except Exception:
            out[name] = {"ok": False, "error": traceback.format_exc()[-3000:]}
        out[name]["seconds"] = round(time.time() - t, 1)
        print(name, "PASS" if out[name]["ok"] else "FAIL\n" + out[name]["error"], flush=True)
    return out


@app.function(timeout=600, cpu=0.25, memory=256, retries=0, scaledown_window=2)
def sleep_probe(seconds: int) -> str:
    time.sleep(seconds)
    return "woke up: the time limit was NOT applied"


@app.function(timeout=3 * 3600, **GPU_KW)
def smoke(specs: list, timing_specs: list) -> dict:
    """Gate 2: every kind of run on a small subset (2 epochs, stopped after 1 and resumed), then
    one full-size epoch of the configurations whose speed was not measured in the timing test."""
    import shutil
    import traceback

    from training.trainer import train
    out = {"smoke": {}, "timing": {}}
    for group, items in (("smoke", specs), ("timing", timing_specs)):
        for s in items:
            d = f"{VOL}/smoke/{s['id']}"
            shutil.rmtree(d, ignore_errors=True)
            t = time.time()
            try:
                if group == "smoke":
                    first = train(s, d, stop_after_epochs=1)
                    r = train(s, d)
                    with open(f"{d}/probes.json") as f:
                        n_probes = len(json.load(f))
                    out[group][s["id"]] = {"first_call": first["status"], "status": r["status"],
                                           "reason": r["reason"], "resumes": r["resumes"],
                                           "epochs": len(r["history"]), "val_err": r["final_val_err"],
                                           "probes": n_probes, "params": r["params"]}
                else:
                    r = train(s, d)
                    h = r["history"][-1]
                    out[group][s["id"]] = {"status": r["status"], "epoch_s": h["epoch_s"],
                                           "iters": r["iters_per_epoch"], "params": r["params"]}
            except Exception:
                out[group][s["id"]] = {"status": "error", "error": traceback.format_exc()[-3000:]}
            out[group][s["id"]]["wall_s"] = round(time.time() - t, 1)
            print(group, s["id"], out[group][s["id"]], flush=True)
    shutil.rmtree(f"{VOL}/smoke", ignore_errors=True)
    volume.commit()
    return out


@app.function(timeout=3600, **GPU_KW)
def evaluate_test(ids: list, name: str = "test_eval.json") -> dict:
    """Test-set error of each run's final model. Called once, at the end of the project."""
    import torch

    from training.data import load_test
    from training.trainer import build_model, evaluate, full_spec
    volume.reload()
    out, cache = {}, {}
    for rid in ids:
        with open(f"{VOL}/runs/{rid}/result.json") as f:
            res = json.load(f)
        s = full_spec(res["spec"])
        if s["dataset"] not in cache:
            cache[s["dataset"]] = load_test(s["dataset"], "cuda")
        t = cache[s["dataset"]]
        model = build_model(s, t["num_classes"]).cuda().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(f"{VOL}/runs/{rid}/final.pt", map_location="cuda"))
        # float16 only if the run actually trained in it (the guard switched some runs to float32)
        v = evaluate(model, t["x_test"], t["y_test"], t["mean"], t["std"], t["num_classes"], res.get("amp_used", s["amp"]))
        out[rid] = {"test_err": v["err"], "test_loss": v["loss"], "class_correct": v["class_correct"],
                    "class_total": v["class_total"], "final_val_err": res["final_val_err"]}
        print(rid, round(v["err"], 2), flush=True)
    with open(f"{VOL}/{name}", "w") as f:  # copy on the Volume, in case the laptop loses the reply
        json.dump(out, f, indent=1)
    volume.commit()
    return out


@app.function(timeout=MAX_TIMEOUT_S, max_containers=12, **CPU_KW)
def classical_run(job: dict) -> dict:
    """One classical baseline: choose its setting on validation, then score it on the test set once.
    The result goes to /vol/baselines/<id>.json; an existing result is never overwritten."""
    import os
    import platform

    import sklearn
    import skimage

    from training.classical import run
    volume.reload()
    path = f"{VOL}/baselines/{job['id']}.json"
    if os.path.exists(path):
        raise RuntimeError(f"{path} exists: this baseline has already been scored on the test set")
    r = run(job["dataset"], job["method"], job["seed"], test=True)
    r.update(id=job["id"], git=job["git"], versions={"python": platform.python_version(),
             "sklearn": sklearn.__version__, "skimage": skimage.__version__})
    os.makedirs(f"{VOL}/baselines", exist_ok=True)
    with open(path, "w") as f:
        json.dump(r, f, indent=1)
    volume.commit()
    return {k: r[k] for k in ("id", "chosen", "test_err", "total_s")}


@app.function(timeout=2 * 3600, **CPU_KW)
def classical_check(jobs: list) -> dict:
    """Smoke check / timing on small subsets. Validation only: never loads the test set."""
    import traceback

    from training.classical import run
    out = {}
    for j in jobs:
        t = time.time()
        try:
            out[j["name"]] = run(j["dataset"], j["method"], 0, j["n_train"], j["n_val"], test=False, grid=j.get("grid"))
        except Exception:
            out[j["name"]] = {"error": traceback.format_exc()[-3000:]}
        out[j["name"]]["wall_s"] = round(time.time() - t, 1)
        print(j["name"], out[j["name"]].get("chosen"), out[j["name"]]["wall_s"], flush=True)
    return out


# =============================================================================================
# The runs (manifest). Only overrides of training/trainer.py DEFAULTS are written here.
# =============================================================================================
SHORT, PAPER = 40, 182         # epochs; 182 x 351 iterations = 63,882, the paper's 64k iterations
ABLATION_DEPTH = 56  # chosen 7 Dec 2026 from step-2 VALIDATION results: the deepest depth at which the plain net
#   still trains (train err 22.0% over 3 seeds) yet clearly degrades (ResNet-56: 3.9%); plain-80+ barely learn at all.          # set after the depth sweep (step 2), from validation results only
DEFAULT_ID_FIELDS = dict(model="resnet", norm="bn", act="relu", init="he", zero_init=False, clip=None,
                         lr=0.1, amp=True)
TRAIN_SIZE = {"cifar10": 45_000, "cifar100": 45_000, "svhn": 65_931}


def run_id(s: dict) -> str:
    g = {**DEFAULT_ID_FIELDS, **s}
    if g["model"] in ("vit", "mlp", "cnn"):
        return f"{g['dataset']}-{g['model']}-lr{g['lr']}-e{g['epochs']}-s{g['seed']}"
    parts = [g["dataset"], f"{'res' if g['residual'] else 'plain'}{g['depth']}", g["norm"], g["act"], g["init"]]
    if g["zero_init"]:
        parts.append("zi")
    if g["clip"]:
        parts.append(f"clip{g['clip']}")
    parts += [f"lr{g['lr']}"] + ([] if g["amp"] else ["fp32"]) + [f"e{g['epochs']}", f"s{g['seed']}"]
    return "-".join(parts)


def make(step, dataset, depth, residual, epochs=SHORT, seed=0, **kw) -> dict:
    s = dict(step=str(step), dataset=dataset, depth=depth, residual=residual, epochs=epochs, seed=seed, **kw)
    s["id"] = run_id(s)
    return s


def vit_spec(epochs=100) -> dict:
    s = dict(step="vit", dataset="cifar10", model="vit", epochs=epochs, seed=0, optimizer="adamw", lr=1e-3,
             weight_decay=0.05, schedule="cosine", warmup_iters=5 * 351, clip=1.0)
    s["id"] = run_id(s)
    return s


def baseline_spec(model: str, dataset: str, seed: int, epochs: int = SHORT) -> dict:
    """MLP / small CNN: same trainer, data pipeline and 40-epoch schedule as the sweep, but lr 0.01
    (no normalisation layers, so the ResNet's 0.1 is too large). Fixed before any baseline was run."""
    s = dict(step="baselines", dataset=dataset, model=model, epochs=epochs, seed=seed, lr=0.01)
    s["id"] = run_id(s)
    return s


def classical_id(dataset: str, method: str, seed: int = 0) -> str:
    return f"{dataset}-{'perceptron' if method == 'perceptron' else 'hog-' + method}-s{seed}"


ABLATIONS = [dict(norm="gn"), dict(norm="ln"), dict(norm="none"), dict(init="xavier"), dict(init="orthogonal"),
             dict(clip=1.0), dict(act="gelu"), dict(act="tanh"), dict(lr=0.01)]


def manifest(step: str) -> list:
    runs = []
    if step == "1":
        runs = [make(1, "cifar10", d, True, PAPER) for d in (20, 32, 44, 56)]
    elif step == "2":
        runs = [make(2, "cifar10", d, r) for d in (8, 14, 20, 32, 44, 56, 80, 110, 164) for r in (False, True)]
        runs += [make(2, "cifar10", d, r, seed=sd) for sd in (1, 2) for d in (20, 56) for r in (False, True)]
        runs.append(make(2, "cifar10", 218, True, PAPER))
        # Rerun: plain-80 above ran in float16 (guard limit was 1e4, its init gradient norm 6,623) and diverged.
        # Kept as a logged failure; this float32 run is the one used in the analysis.
        runs.append(make(2, "cifar10", 80, False, amp=False))
    elif step == "3":
        runs = [make(3, ds, d, r, seed=sd) for ds in ("cifar100", "svhn") for d in (20, 56, 110)
                for r in (False, True) for sd in (0, 1, 2)]
    elif step == "4":
        if ABLATION_DEPTH is None:
            raise SystemExit("Step 4 needs ABLATION_DEPTH, chosen from the step-2 validation results.")
        runs = [make(4, "cifar10", ABLATION_DEPTH, r, **kw) for kw in ABLATIONS for r in (False, True)]
        runs.append(make(4, "cifar10", ABLATION_DEPTH, True, zero_init=True))
    elif step == "vit":
        runs = [vit_spec()]
    elif step == "baselines":
        runs = [baseline_spec(m, ds, sd) for ds in CLASSICAL_DATASETS for m in ("mlp", "cnn") for sd in (0, 1, 2)]
    elif step == "gate5":  # is float16 mixed precision safe for the hardest cases? (fp32 vs AMP, 5 epochs)
        runs = [make("gate5", "cifar10", 110, False, 5, amp=a) for a in (True, False)]
        runs += [make("gate5", "cifar10", 56, True, 5, norm="none", amp=a) for a in (True, False)]
        runs += [make("gate5", "cifar10", 56, False, 5, amp=a) for a in (True, False)]
        runs.append(make("gate5", "cifar10", 164, False, 5, amp=False))  # plain-164 skipped every AMP step in gate 2
    elif step == "pilot":
        runs = [make(1, "cifar10", 20, True, PAPER)]
    else:
        raise SystemExit(f"unknown step {step!r}")
    unique = {}
    for s in runs:
        unique.setdefault(s["id"], s)
    return list(unique.values())


# =============================================================================================
# Forecast (seconds per epoch on a T4 at 45k images, measured in the timing test)
# =============================================================================================
EPOCH_S = {8: 2.3, 14: 3.3, 20: 4.4, 32: 6.7, 44: 9.2, 56: 11.4, 80: 15.6, 110: 21.9, 164: 31.1, 218: 42.1}
EXTRA_S = {"vit": 10.6, "mlp": 2.0, "cnn": 3.0}  # 80, 164 and ViT measured in gate 2; mlp/cnn guessed
NORM_FACTOR = {"bn": 1.0, "gn": 16.5 / 11.4, "ln": 16.5 / 11.4, "none": 7.6 / 11.4}
PLAIN_FACTOR = 0.91            # plain/residual speed, timing test (10.4/11.4, 20.0/21.9)
FP32_FACTOR = 25.9 / 11.4
PER_EPOCH_OVERHEAD_S = 1.5     # validation pass + one float32 probe
STARTUP_S = 40


def likely_fp32(s: dict) -> bool:
    """Runs the trainer's float16 guard is expected to switch to float32 (gate 5: plain-110 and no-norm
    ResNet-56 have weight-gradient norms above 1e4 at initialisation; plain-56 does not). Forecast only."""
    return s.get("model", "resnet") == "resnet" and ((not s["residual"] and s["depth"] > 56) or s.get("norm") == "none")


def epoch_seconds(s: dict) -> float:
    if s.get("model", "resnet") != "resnet":
        base = EXTRA_S[s["model"]]
    else:
        d = s["depth"]
        if d in EPOCH_S:
            base = EPOCH_S[d]
        else:  # linear in depth between the two nearest measured depths
            lo = max(k for k in EPOCH_S if k < d)
            hi = min(k for k in EPOCH_S if k > d)
            base = EPOCH_S[lo] + (EPOCH_S[hi] - EPOCH_S[lo]) * (d - lo) / (hi - lo)
        base *= NORM_FACTOR[s.get("norm", "bn")] * (1 if s["residual"] else PLAIN_FACTOR)
        if s.get("act") in ("gelu", "tanh"):
            base *= 1.05  # gate 2: GELU 11.66 s, tanh 11.57 s vs ReLU 11.06 s per epoch (ResNet-56)
    if s.get("amp") is False or likely_fp32(s):
        base *= FP32_FACTOR
    return base * TRAIN_SIZE[s["dataset"]] / 45_000 + PER_EPOCH_OVERHEAD_S


def forecast_s(s: dict) -> float:
    return s["epochs"] * epoch_seconds(s) + STARTUP_S


def forecast_usd(s: dict) -> float:
    return forecast_s(s) / 3600 * RATE_USD_PER_H


def timeout_s(s: dict) -> int:
    return int(min(MAX_TIMEOUT_S, max(900, 2.5 * forecast_s(s) + 600)))


# =============================================================================================
# Laptop side: state, budget guard, launch. Nothing here imports torch.
# =============================================================================================
def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _load_calls() -> dict:
    return json.loads(CALLS_FILE.read_text()) if CALLS_FILE.exists() else {}


def _save_calls(calls: dict) -> None:
    CALLS_FILE.parent.mkdir(exist_ok=True)
    tmp = CALLS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(calls, indent=1))
    tmp.replace(CALLS_FILE)


def _call_state(call_id: str) -> str:
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return "returned"
    except modal.exception.FunctionTimeoutError:
        return "killed: time limit"
    except (modal.exception.TimeoutError, TimeoutError):  # get(timeout=0) raises the builtin one: still running
        return "running"
    except Exception as e:
        return f"crashed: {type(e).__name__}: {str(e)[:200]}"


def _read_json(vol, path: str):
    try:
        return json.loads(b"".join(vol.read_file(path)))
    except Exception:
        return None


def run_states(specs: list) -> dict:
    """id -> (state, result or None). state: finished | diverged | timeout | running | crashed... | new."""
    vol = modal.Volume.from_name(VOLUME_NAME)
    calls = _load_calls()
    try:
        have = {e.path.split("/")[1] for e in vol.listdir("runs", recursive=True) if e.path.endswith("result.json")}
    except Exception:
        have = set()
    out = {}
    for s in specs:
        res = _read_json(vol, f"runs/{s['id']}/result.json") if s["id"] in have else None
        c = calls.get(s["id"])
        cs = _call_state(c["call_id"]) if c else None
        if cs == "running":
            state = "running"
        elif res and res["status"] in ("finished", "diverged", "timeout"):
            state = res["status"]
        elif c:
            state = cs if cs != "returned" else "returned without result"
        else:
            state = "new"
        out[s["id"]] = (state, res)
    return out


def billed_usd() -> float:
    """Money Modal has billed since BILLING_START: whole days before today, then today's whole hours."""
    exe = str(PROJECT_ROOT / ".venv" / "Scripts" / "modal.exe")
    exe = exe if Path(exe).exists() else "modal"
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()

    def report(*args):
        r = subprocess.run([exe, "billing", "report", *args, "--json"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise SystemExit(f"Could not read the Modal bill ({r.stderr.strip()[:300]}); not launching.")
        return sum(float(row["cost"]) for row in json.loads(r.stdout or "[]"))

    days = report("--start", BILLING_START, "--end", today) if today > BILLING_START else 0.0
    return days + report("--start", today, "-r", "h")


def budget_check(new_specs: list, extra_usd: float = 0.0) -> None:
    calls = _load_calls()
    billed = billed_usd()
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=BILLING_LAG_H)
    in_flight = 0.0
    for rid, c in calls.items():  # running, or ended so recently that the bill may not show it yet
        if datetime.datetime.fromisoformat(c["launched_utc"]) > cutoff or _call_state(c["call_id"]) == "running":
            in_flight += c.get("forecast_usd", 0.0)
    new = sum(forecast_usd(s) for s in new_specs) + extra_usd
    total = billed + in_flight + new
    print(f"Budget: billed ${billed:.2f} + in flight / not yet billed ${in_flight:.2f} + new ${new:.2f} "
          f"= ${total:.2f} (limit ${BUDGET_USD - SAFETY_USD:.2f})")
    if total > BUDGET_USD - SAFETY_USD:
        raise SystemExit("REFUSED: this would exceed the budget.")


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def clean_commit() -> str:
    dirty = _git("status", "--porcelain", "--", "models", "training", "tests", "experiments", "requirements.txt")
    if dirty:
        raise SystemExit(f"Code has uncommitted changes; commit first so every run records its code:\n{dirty}")
    return _git("rev-parse", "HEAD")


def deploy() -> None:
    exe = str(PROJECT_ROOT / ".venv" / "Scripts" / "modal.exe")
    exe = exe if Path(exe).exists() else "modal"
    r = subprocess.run([exe, "deploy", str(Path(__file__).resolve())], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"modal deploy failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    print("Deployed", APP_NAME)


def fn(name: str):
    return modal.Function.from_name(APP_NAME, name)


def cmd_list(step: str) -> None:
    specs = manifest(step)
    for s in specs:
        print(f"  {s['id']:55s} {forecast_s(s) / 3600:5.2f} h  ${forecast_usd(s):5.2f}  limit {timeout_s(s) / 3600:4.1f} h")
    print(f"{len(specs)} runs, {sum(forecast_s(s) for s in specs) / 3600:.2f} GPU-h, "
          f"${sum(forecast_usd(s) for s in specs):.2f}")


def cmd_launch(step: str, retry: bool = False) -> None:
    specs = manifest(step)
    commit = clean_commit()
    states = run_states(specs)
    todo = []
    for s in specs:
        state = states[s["id"]][0]
        if state in ("finished", "diverged", "running"):
            continue
        if state.startswith(("crashed", "killed", "returned")) and not retry:
            print(f"  NOT relaunched (look at it first, then use --retry): {s['id']}  [{state}]")
            continue
        todo.append(s)
    print(f"Step {step}: {len(specs)} runs, {len(todo)} to launch.")
    if not todo:
        return
    budget_check(todo)
    deploy()
    calls = _load_calls()
    f = fn("train_run")
    for s in todo:
        s = {**s, "git": commit, "timeout_s": timeout_s(s)}
        call = f.with_options(timeout=s["timeout_s"]).spawn(s)
        calls[s["id"]] = {"call_id": call.object_id, "launched_utc": _now(), "step": step,
                          "forecast_usd": round(forecast_usd(s), 4), "timeout_s": s["timeout_s"], "git": commit}
        _save_calls(calls)
        print(f"  launched {s['id']}  ({call.object_id}, limit {s['timeout_s'] / 3600:.1f} h)")


def cmd_status(step: str | None = None) -> None:
    calls = _load_calls()
    steps = [step] if step else sorted({c["step"] for c in calls.values()})
    for st in steps:
        specs = [s for s in manifest(st)]
        states = run_states(specs)
        print(f"step {st}:")
        for s in specs:
            state, res = states[s["id"]]
            extra = ""
            if res:
                extra = (f"epochs {res['epochs_done']}/{s['epochs']}  val_err {res['final_val_err']}"
                         f"  best {res['best_val_err']}")
            print(f"  {s['id']:55s} {state:10s} {extra}")


def cmd_collect() -> None:
    vol = modal.Volume.from_name(VOLUME_NAME)
    n = 0
    for e in vol.listdir("runs", recursive=True):
        parts = e.path.split("/")
        if len(parts) == 3 and parts[2] in ("result.json", "probes.json"):
            dst = RESULTS_DIR / parts[1] / parts[2]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"".join(vol.read_file(e.path)))
            n += 1
    try:
        for e in vol.listdir("baselines"):
            dst = PROJECT_ROOT / "results" / "baselines" / e.path.split("/")[-1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"".join(vol.read_file(e.path)))
            n += 1
    except Exception:  # no classical baseline has finished yet
        pass
    print(f"Copied {n} files to {RESULTS_DIR} and results/baselines")


def _save_summary(name: str, obj) -> Path:
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    p = SUMMARIES / name
    p.write_text(json.dumps(obj, indent=1))
    return p


def cmd_gate1() -> None:
    commit = clean_commit()
    budget_check([], extra_usd=0.3)
    deploy()
    print("Unit tests on a T4 (a few minutes)...")
    tests = fn("run_tests").remote()
    print("Checking that a per-call time limit (with_options) is applied: 30 s limit on a 120 s sleep...")
    t = time.time()
    try:
        msg = fn("sleep_probe").with_options(timeout=30).remote(120)
        limit = {"ok": False, "detail": msg}
    except modal.exception.FunctionTimeoutError as e:
        limit = {"ok": True, "detail": f"stopped after {time.time() - t:.0f} s: {e}"}
    out = {"git": commit, "utc": _now(), "tests": tests, "with_options_timeout": limit}
    p = _save_summary("gate1.json", out)
    for name, r in tests.items():
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {name}  ({r['seconds']} s)")
        if not r["ok"]:
            print("      " + r["error"].strip().splitlines()[-1])
    print(f"  {'PASS' if limit['ok'] else 'FAIL'}  per-call time limit: {limit['detail']}")
    print(f"Saved {p}")


def smoke_specs() -> tuple[list, list]:
    small = dict(n_train=1280, n_val=500, epochs=2, probe_iters=[0, 5], warmup_iters=5)
    variants = [dict(), dict(norm="gn"), dict(norm="ln"), dict(norm="none"), dict(init="xavier"),
                dict(init="orthogonal"), dict(clip=1.0), dict(act="gelu"), dict(act="tanh"), dict(lr=0.01)]
    specs = []
    for kw in variants:
        for r in (False, True):
            specs.append(make("smoke", "cifar10", 20, r, **{**small, **kw}))
    specs.append(make("smoke", "cifar10", 20, True, zero_init=True, **small))
    for ds in ("cifar100", "svhn"):
        for r in (False, True):
            specs.append(make("smoke", ds, 110, r, **small))
    specs.append(make("smoke", "cifar10", 218, True, **small))
    v = vit_spec()
    v.update(small, warmup_iters=5)
    specs.append(v)
    timing = [make("timing", "cifar10", d, r, epochs=1) for d, r in ((80, True), (164, True), (164, False))]
    timing += [make("timing", "cifar10", 56, True, epochs=1, **kw)
               for kw in (dict(act="gelu"), dict(act="tanh"), dict(norm="ln"), dict(norm="gn"), dict())]
    v = vit_spec(epochs=1)
    v["warmup_iters"] = 10
    timing.append(v)
    for prefix, group in (("smoke-", specs), ("timing-", timing)):
        for s in group:
            s["id"] = prefix + run_id(s)
    return specs, timing


def cmd_gate2() -> None:
    commit = clean_commit()
    specs, timing = smoke_specs()
    budget_check([], extra_usd=0.5)
    deploy()
    print(f"Smoke runs: {len(specs)} small runs + {len(timing)} one-epoch timings on a T4...")
    out = fn("smoke").remote(specs, timing)
    out.update(git=commit, utc=_now())
    p = _save_summary("gate2_smoke.json", out)
    bad = [k for k, v in out["smoke"].items()
           if v["status"] != "finished" or v.get("first_call") != "stopped" or v.get("resumes") != 1
           or v.get("epochs") != 2]
    for k, v in out["smoke"].items():
        print(f"  {'FAIL' if k in bad else 'ok  '}  {k:60s} {v.get('status')} val_err {v.get('val_err')} "
              f"probes {v.get('probes')}" + (("\n" + v.get("error", "")[-800:]) if k in bad else ""))
    for k, v in out["timing"].items():
        print(f"  timing {k:60s} {v.get('epoch_s')} s/epoch  {v.get('status')}")
    print(f"{'ALL SMOKE RUNS PASS' if not bad else f'{len(bad)} FAILED'}; saved {p}")


def _wait(call, poll_s: int = 10, limit_s: int = 3600):
    t = time.time()
    while time.time() - t < limit_s:
        try:
            return call.get(timeout=poll_s)
        except modal.exception.FunctionTimeoutError:
            raise
        except (modal.exception.TimeoutError, TimeoutError):  # builtin one from get(timeout=...)
            continue
    raise SystemExit("gave up waiting")


def cmd_gate3() -> None:
    """Kill a running job and relaunch it (it must resume from its checkpoint), and let a job hit its own
    time limit (it must save, report 'timeout', and finish after a relaunch)."""
    commit = clean_commit()
    budget_check([], extra_usd=0.3)
    deploy()
    vol = modal.Volume.from_name(VOLUME_NAME)
    f = fn("train_run")
    out = {"git": commit, "utc": _now()}

    for e in vol.listdir("runs"):  # start from nothing: earlier gate 3 attempts may have left files
        if e.path.split("/")[-1].startswith("gate3-"):
            vol.remove_file(e.path, recursive=True)

    # (a) cancel and resume: ResNet-56, 10 full epochs (~11 s each), checkpoint after every epoch.
    # (A first version used 6 short epochs; the run finished before the cancel arrived, so it tested nothing.)
    a = make("gate3", "cifar10", 56, True, epochs=10, ckpt_every_s=0)
    a["id"] = "gate3-cancel-" + a["id"]
    a.update(git=commit, timeout_s=1800)
    call = f.with_options(timeout=1800).spawn(a)
    print("(a) started; waiting for 2 epochs on the Volume, then cancelling...")
    t = time.time()
    while True:
        p = _read_json(vol, f"runs/{a['id']}/probes.json")
        done = max((q["epoch"] for q in p if q["epoch_end"]), default=0) if p else 0
        if done >= 2:
            break
        if p and done >= a["epochs"] - 2:
            raise SystemExit("(a) the run got too far before the cancel; the test would prove nothing")
        if time.time() - t > 900:
            raise SystemExit("(a) no progress in 15 minutes")
        time.sleep(5)
    call.cancel(terminate_containers=True)
    print(f"(a) cancelled after epoch {done}; relaunching...")
    time.sleep(10)
    r = _wait(f.with_options(timeout=1800).spawn(a))
    res = _read_json(vol, f"runs/{a['id']}/result.json")
    eps = [h["epoch"] for h in res["history"]]
    out["cancel_resume"] = {"ok": res["status"] == "finished" and res["resumes"] >= 1 and eps == list(range(1, a["epochs"] + 1)),
                            "cancelled_after_epoch": done, "status": res["status"], "resumes": res["resumes"],
                            "epochs": eps, "val_err": [h["val_err"] for h in res["history"]], "returned": r}

    # (b) own time limit: ResNet-20, 80 full epochs (~4.4 s each = ~350 s of training) with a 420 s limit; the
    # trainer stops 180 s before the limit, so it must save and report 'timeout'. (ResNet-8 was too fast.)
    b = make("gate3", "cifar10", 20, True, epochs=80)
    b["id"] = "gate3-limit-" + b["id"]
    b.update(git=commit, timeout_s=420)
    print("(b) started with a 420 s limit...")
    r1 = _wait(f.with_options(timeout=420).spawn(b))
    b["timeout_s"] = 1800
    print(f"(b) first call returned {r1['status']} after {r1['epochs_done']} epochs; relaunching...")
    r2 = _wait(f.with_options(timeout=1800).spawn(b))
    res = _read_json(vol, f"runs/{b['id']}/result.json")
    out["deadline_resume"] = {"ok": r1["status"] == "timeout" and r2["status"] == "finished"
                              and [h["epoch"] for h in res["history"]] == list(range(1, 81)),
                              "first": r1, "second": r2, "resumes": res["resumes"]}
    p = _save_summary("gate3.json", out)
    for k in ("cancel_resume", "deadline_resume"):
        print(f"  {'PASS' if out[k]['ok'] else 'FAIL'}  {k}: {out[k]}")
    print(f"Saved {p}")


def cmd_test_eval(steps: list) -> None:
    if "baselines" in steps and steps != ["baselines"]:
        raise SystemExit("Evaluate the baselines on their own: test-eval baselines")
    name = "test_eval_baselines.json" if steps == ["baselines"] else "test_eval.json"
    out_file = SUMMARIES / name
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: the test set has already been used. Not running again.")
    specs = [s for st in steps for s in manifest(st)]
    states = run_states(specs)
    open_runs = [i for i, (st, _) in states.items() if st not in ("finished", "diverged")]
    if open_runs:
        raise SystemExit(f"{len(open_runs)} runs have not ended, e.g. {open_runs[:3]}; test evaluation waits.")
    ids = [i for i, (st, _) in states.items() if st == "finished"]
    budget_check([], extra_usd=0.2)
    deploy()
    out = fn("evaluate_test").remote(ids, name)
    _save_summary(name, {"utc": _now(), "steps": steps, "git": clean_commit(), "results": out})
    print(f"Saved {out_file}")


def classical_jobs() -> list:
    return [dict(id=classical_id(ds, m), dataset=ds, method=m, seed=0)
            for ds in CLASSICAL_DATASETS for m in CLASSICAL_METHODS]


def cmd_baselines_check() -> None:
    """MLP and CNN: 2-epoch smoke runs (stopped after 1 and resumed) + one full-size timing epoch each.
    Classical: every method on 5,000 training / 1,000 validation images, to check it works and to time the SVM."""
    commit = clean_commit()
    small = [{**baseline_spec(m, ds, 0, epochs=2), "n_train": 1024, "n_val": 512}
             for m in ("mlp", "cnn") for ds in CLASSICAL_DATASETS]
    for x in small:
        x["id"] = "smoke-" + x["id"]
    timing = [{**baseline_spec(m, "cifar10", 0, epochs=1)} for m in ("mlp", "cnn")]
    for x in timing:
        x["id"] = "timing-" + x["id"]
    jobs = [dict(name=f"{ds}-{m}-5k", dataset=ds, method=m, n_train=5000, n_val=1000,
                 grid=[1.0] if m == "svm" else None)
            for ds in CLASSICAL_DATASETS for m in CLASSICAL_METHODS]
    budget_check([], extra_usd=0.6)
    deploy()
    print("Deep baselines (T4) and classical baselines (CPU), in parallel...")
    deep = fn("smoke").spawn(small, timing)
    classical = fn("classical_check").spawn(jobs)
    d, c = _wait(deep, limit_s=3 * 3600), _wait(classical, limit_s=3 * 3600)
    out = {"git": commit, "utc": _now(), "deep": d, "classical": c}
    p = _save_summary("baselines_check.json", out)
    bad = [k for k, v in d["smoke"].items() if v["status"] != "finished" or v.get("resumes") != 1 or v.get("epochs") != 2]
    bad += [k for k, v in d["timing"].items() if v["status"] != "finished"]
    bad += [k for k, v in c.items() if "error" in v]
    for k, v in {**d["smoke"], **d["timing"]}.items():
        print(f"  {'FAIL' if k in bad else 'ok  '}  {k:50s} {v.get('status')} val_err {v.get('val_err')} "
              f"epoch_s {v.get('epoch_s')} probes {v.get('probes')}" + ((" | " + v.get("error", "")[-800:]) if k in bad else ""))
    for k, v in c.items():
        info = v.get("error", "")[-800:] if k in bad else (f"val_err {v['chosen']['val_err']:.2f}  "
                                                           f"fit {[x.get('fit_s') for x in v['candidates']][:3]} s")
        print(f"  {'FAIL' if k in bad else 'ok  '}  {k:30s} {v['wall_s']:7.1f} s  {info}")
    print(f"{'ALL BASELINE CHECKS PASS' if not bad else f'{len(bad)} FAILED'}; saved {p}")


def cmd_classical_launch(forecast_usd_total: float) -> None:
    commit = clean_commit()
    vol = modal.Volume.from_name(VOLUME_NAME)
    try:
        done = {e.path.split("/")[-1][:-5] for e in vol.listdir("baselines")}
    except Exception:
        done = set()
    calls = _load_calls()
    todo = [j for j in classical_jobs() if j["id"] not in done
            and not (f"classical:{j['id']}" in calls and _call_state(calls[f"classical:{j['id']}"]["call_id"]) == "running")]
    print(f"Classical baselines: {len(classical_jobs())} jobs, {len(todo)} to launch.")
    if not todo:
        return
    budget_check([], extra_usd=forecast_usd_total)
    deploy()
    f = fn("classical_run")
    for j in todo:
        call = f.spawn({**j, "git": commit})
        calls[f"classical:{j['id']}"] = {"call_id": call.object_id, "launched_utc": _now(), "step": "classical",
                                          "forecast_usd": round(forecast_usd_total / len(todo), 4), "git": commit}
        print(f"  launched {j['id']}")
    _save_calls(calls)


def cmd_classical_status() -> None:
    vol = modal.Volume.from_name(VOLUME_NAME)
    calls = _load_calls()
    for j in classical_jobs():
        r = _read_json(vol, f"baselines/{j['id']}.json")
        if r:
            print(f"  {j['id']:28s} done     val {r['chosen']['val_err']:6.2f}  test {r['test_err']:6.2f}  "
                  f"({r['total_s'] / 60:.0f} min)")
        else:
            c = calls.get(f"classical:{j['id']}")
            print(f"  {j['id']:28s} {_call_state(c['call_id']) if c else 'new'}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    c = a[0]
    if c == "list":
        cmd_list(a[1])
    elif c == "launch":
        cmd_launch(a[1], retry="--retry" in a)
    elif c == "status":
        cmd_status(a[1] if len(a) > 1 else None)
    elif c == "collect":
        cmd_collect()
    elif c in ("gate1", "gate2", "gate3"):
        {"gate1": cmd_gate1, "gate2": cmd_gate2, "gate3": cmd_gate3}[c]()
    elif c == "baselines-check":
        cmd_baselines_check()
    elif c == "classical-launch":
        cmd_classical_launch(float(a[1]))
    elif c == "classical-status":
        cmd_classical_status()
    elif c == "test-eval":
        cmd_test_eval(a[1:])
    else:
        raise SystemExit(__doc__)
