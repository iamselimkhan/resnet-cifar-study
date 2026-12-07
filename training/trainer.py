"""One training run, end to end, inside a Modal GPU container.

    result = train(spec, out_dir, commit, deadline)

`spec` is a plain dict (built by experiments/runs.py; every key is listed in DEFAULTS). The run writes to
out_dir (= /vol/runs/<id>/):
  ckpt.pt       checkpoint (model, optimiser, AMP scaler, epoch, iteration, history, probes), rewritten
                atomically every `ckpt_every_s` seconds and when the run stops. A relaunch resumes from it.
  final.pt      the final model weights (the model that is evaluated on the test set at the end)
  probes.json   per-layer gradient and layer-response measurements (R5), see probe()
  result.json   status, errors, timings, the spec and the git commit of the code

status is one of
  finished   all epochs done
  diverged   weights became non-finite, or more than half the steps of an epoch had a non-finite loss,
             or every step of an epoch was skipped by the AMP scaler. Not retried: it is a result.
  timeout    the container's time limit was close; the checkpoint is saved, relaunch to resume.

float16 guard: before the first step of a fresh run with amp=True, the probe (float32) measures the weight
gradients at initialisation. If any weight's gradient norm exceeds AMP_GRAD_LIMIT the run trains in float32
instead (result: "amp_used": false and "amp_note"). Gate 2 and 5 showed why: plain-110 has a first-layer
gradient norm of about 3e5 at initialisation (plain-56: 185), which float16 cannot hold, so the AMP scaler
skipped every step (plain-80, 6.6e3, also failed). The exploding gradient itself is part of what this project measures; float16 must not hide it.

Only training and validation data are used here. The test set is never loaded in this file.
"""
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

AMP_GRAD_LIMIT = 1e3  # weight-gradient norm at initialisation above which a run uses float32
# Was 1e4 until 7 Dec 2026: plain-80 (init norm 6,623) then ran in float16 and diverged. Measured on all step 1-3
# runs: plain-56 max 290 and every ResNet (up to 218 layers) max 27 trained fine in float16; plain-80 and deeper failed.

from models.cifar_resnet import CifarResNet
from models.baselines import MLP, SmallCNN
from models.vit import ViT
from training import data as D

DEFAULTS = dict(
    id=None, step=None, dataset="cifar10", model="resnet",
    depth=20, residual=True, norm="bn", act="relu", init="he", zero_init=False,
    seed=0, epochs=40, batch=128,
    optimizer="sgd", lr=0.1, momentum=0.9, weight_decay=1e-4,
    schedule="step",                 # step: lr/10 at 50% and 75% of the iterations (He et al.); cosine (ViT)
    warmup_iters=400, warmup_factor=0.1,  # step: lr x 0.1 for the first 400 iterations; cosine: linear 0 -> lr
    clip=None,                       # max total gradient norm, or None
    amp=True,                        # float16 mixed precision (the probe always runs in float32)
    probe_iters=(0, 50, 100, 200, 400), probe_size=256,
    n_train=None, n_val=None,        # subsets, for smoke tests only
    ckpt_every_s=300, deterministic=False, git=None, timeout_s=None,
)


def full_spec(spec: dict) -> dict:
    unknown = set(spec) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown spec keys: {sorted(unknown)}")
    return {**DEFAULTS, **spec}


def lr_at(it: int, total: int, s: dict) -> float:
    base, w = s["lr"], s["warmup_iters"]
    if s["schedule"] == "step":
        if it < w:
            return base * s["warmup_factor"]
        if it >= 0.75 * total:
            return base * 0.01
        if it >= 0.5 * total:
            return base * 0.1
        return base
    if s["schedule"] == "cosine":
        if it < w:
            return base * (it + 1) / w
        return 0.5 * base * (1 + math.cos(math.pi * (it - w) / max(1, total - w)))
    raise ValueError(f"unknown schedule {s['schedule']!r}")


def build_model(s: dict, num_classes: int) -> nn.Module:
    if s["model"] == "resnet":
        return CifarResNet(s["depth"], s["residual"], s["norm"], s["act"], s["init"], s["zero_init"], num_classes)
    if s["model"] == "vit":
        return ViT(num_classes)
    if s["model"] == "mlp":
        return MLP(num_classes)
    if s["model"] == "cnn":
        return SmallCNN(num_classes)
    raise ValueError(f"unknown model {s['model']!r}")


def make_optimizer(model: nn.Module, s: dict):
    if s["optimizer"] == "sgd":  # weight decay on every parameter, as in the usual CIFAR ResNet recipe
        return torch.optim.SGD(model.parameters(), lr=s["lr"], momentum=s["momentum"],
                               weight_decay=s["weight_decay"])
    if s["optimizer"] == "adamw":  # no decay on biases, norms, position embedding, class token
        decay = [p for p in model.parameters() if p.dim() > 1 and p is not getattr(model, "pos", None)]
        ids = {id(p) for p in decay}
        rest = [p for p in model.parameters() if id(p) not in ids]
        return torch.optim.AdamW([{"params": decay, "weight_decay": s["weight_decay"]},
                                  {"params": rest, "weight_decay": 0.0}], lr=s["lr"])
    raise ValueError(f"unknown optimizer {s['optimizer']!r}")


def _sig(v: float, digits: int = 5):
    return float(f"{v:.{digits}g}") if math.isfinite(v) else str(v)


def probe(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> dict:
    """Per-layer gradients and layer responses on a fixed batch, in float32, without changing the model.

    For every weight tensor with more than one dimension (all convolutions and linear layers):
      [L2 norm of the gradient, mean |gradient|, max |gradient|, L2 norm of the weight].
    For every block i:
      resp_n1/resp_n2  standard deviation of the output of the block's first / second normalisation
                       layer (after BN, before the ReLU and before the addition: the "layer responses"
                       of He et al. 2016, Fig. 7). ResNet only.
      out_grad         L2 norm of the loss gradient with respect to the block's output.
    The model stays in training mode (as during training); BN running statistics are saved and restored,
    and the gradients are cleared afterwards, so the probe has no effect on training.
    """
    was_training = model.training
    model.train()
    buffers = {n: b.clone() for n, b in model.named_buffers()}
    model.zero_grad(set_to_none=True)
    resp1, resp2, outs, hooks = [], [], [], []

    def keep_out(_m, _i, out):
        out.retain_grad()
        outs.append(out)

    for b in model.blocks:
        hooks.append(b.register_forward_hook(keep_out))
        if hasattr(b, "n1"):
            hooks.append(b.n1.register_forward_hook(lambda _m, _i, o: resp1.append(o.detach().float().std())))
            hooks.append(b.n2.register_forward_hook(lambda _m, _i, o: resp2.append(o.detach().float().std())))
    try:
        with torch.autocast("cuda", enabled=False):
            loss = F.cross_entropy(model(xb.float()), yb)
            loss.backward()
        names, rows = [], []
        for n, p in model.named_parameters():
            if p.dim() > 1:
                g = p.grad.float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
                names.append(n)
                rows.append(torch.stack([g.norm(), g.abs().mean(), g.abs().max(), p.detach().float().norm()]))
        table = torch.stack(rows).tolist()
        out_grad = torch.stack([o.grad.float().norm() if o.grad is not None else torch.zeros((), device=xb.device)
                                for o in outs]).tolist()
        r1 = torch.stack(resp1).tolist() if resp1 else []
        r2 = torch.stack(resp2).tolist() if resp2 else []
        result = {"loss": _sig(loss.item()),
                  "params": {n: [_sig(v) for v in row] for n, row in zip(names, table)},
                  "blocks": {"resp_n1": [_sig(v) for v in r1], "resp_n2": [_sig(v) for v in r2],
                             "out_grad": [_sig(v) for v in out_grad]}}
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for n, b in model.named_buffers():
                b.copy_(buffers[n])
        model.train(was_training)
    return result


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, mean, std, num_classes: int,
             amp: bool, batch: int = 1000) -> dict:
    """Error (%), mean loss and per-class correct/total counts, with the model in eval mode."""
    was_training = model.training
    model.eval()
    correct = torch.zeros(num_classes, device=x.device, dtype=torch.long)
    total = torch.zeros(num_classes, device=x.device, dtype=torch.long)
    loss_sum = torch.zeros((), device=x.device)
    for k in range(0, len(x), batch):
        xb = D.normalise(x[k:k + batch], mean, std).contiguous(memory_format=torch.channels_last)
        yb = y[k:k + batch]
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(xb)
        loss_sum += F.cross_entropy(out.float(), yb, reduction="sum")
        hit = out.argmax(1) == yb
        correct += torch.bincount(yb[hit], minlength=num_classes)
        total += torch.bincount(yb, minlength=num_classes)
    model.train(was_training)
    c, t = correct.sum().item(), total.sum().item()
    loss = loss_sum.item() / t
    return {"err": 100.0 * (1 - c / t), "loss": loss if math.isfinite(loss) else str(loss),
            "class_correct": correct.tolist(), "class_total": total.tolist()}


def _atomic_save(obj, path: str, as_json: bool = False):
    tmp = path + ".tmp"
    if as_json:
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def train(spec: dict, out_dir: str, commit=lambda: None, deadline: float | None = None,
          stop_after_epochs: int | None = None, device: str = "cuda") -> dict:
    s = full_spec(spec)
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path, result_path = f"{out_dir}/ckpt.pt", f"{out_dir}/result.json"
    if os.path.exists(result_path):
        with open(result_path) as f:
            old = json.load(f)
        if old["status"] in ("finished", "diverged"):
            return old  # already done: never train twice

    torch.backends.cudnn.benchmark = not s["deterministic"]
    torch.backends.cudnn.deterministic = s["deterministic"]

    d = D.load_train_val(s["dataset"], device, s["n_train"], s["n_val"])
    x_tr, y_tr, mean, std = d["x_train"], d["y_train"], d["mean"], d["std"]
    n, batch = len(x_tr), s["batch"]
    ipe = n // batch  # iterations per epoch (the last incomplete batch is dropped)
    if ipe < 1:
        raise ValueError(f"training set ({n}) smaller than one batch ({batch})")
    total_iters = s["epochs"] * ipe
    data_s = time.time() - t_start

    torch.manual_seed(s["seed"])
    model = build_model(s, d["num_classes"]).to(device).to(memory_format=torch.channels_last)
    opt = make_optimizer(model, s)
    params = [p for p in model.parameters()]
    n_params = sum(p.numel() for p in params)

    # Fixed probe batch: 256 training images spread over the training part, no augmentation.
    pidx = torch.arange(min(s["probe_size"], n), device=device) * (n // min(s["probe_size"], n))
    probe_x = D.normalise(x_tr[pidx], mean, std).contiguous(memory_format=torch.channels_last)
    probe_y = y_tr[pidx]

    epoch, it, history, probes, resumed_from = 0, 0, [], [], None
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["spec_core"] != _core(s):
            raise RuntimeError("checkpoint was made with a different spec; refusing to resume")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        epoch, it, history, probes = ck["epoch"], ck["it"], ck["history"], ck["probes"]
        resumed_from = epoch
        use_amp, amp_note = ck["use_amp"], ck["amp_note"]
    elif s["amp"]:
        worst = max(v[0] for v in probe(model, probe_x, probe_y)["params"].values())
        use_amp = math.isfinite(worst) and worst <= AMP_GRAD_LIMIT
        amp_note = "" if use_amp else (f"float32 used: a weight gradient norm at initialisation was {worst:.3g} "
                                       f"(limit {AMP_GRAD_LIMIT:g}), too large for float16 training")
    else:
        use_amp, amp_note = False, ""
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if resumed_from is not None:
        scaler.load_state_dict(ck["scaler"])
    if amp_note:
        print(f"[{s['id']}] {amp_note}", flush=True)
    resumes = (history[-1].get("resumes", 0) if history else 0) + (resumed_from is not None)

    def save_ckpt():
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": epoch, "it": it, "history": history, "probes": probes, "spec_core": _core(s),
                      "use_amp": use_amp, "amp_note": amp_note},
                     ckpt_path)
        _atomic_save(probes, f"{out_dir}/probes.json", as_json=True)
        commit()

    def finish(status: str, reason: str = ""):
        if status == "finished":
            _atomic_save(model.state_dict(), f"{out_dir}/final.pt")
        save_ckpt()
        vals = [h["val_err"] for h in history if isinstance(h.get("val_err"), float)]
        best = min(range(len(vals)), key=vals.__getitem__) if vals else None
        res = {"id": s["id"], "status": status, "reason": reason,
               "epochs_done": epoch, "iterations_done": it, "iters_per_epoch": ipe, "total_iters": total_iters,
               "final_val_err": history[-1]["val_err"] if history else None,
               "best_val_err": vals[best] if vals else None,
               "best_val_epoch": history[best]["epoch"] if vals else None,
               "final_train_err": history[-1]["train_err"] if history else None,
               "params": n_params, "device": str(torch.cuda.get_device_name(0)), "torch": str(torch.__version__),
               "train_size": n, "val_size": len(d["x_val"]), "data_load_s": round(data_s, 2),
               "wall_s_this_call": round(time.time() - t_start, 1),
               "train_s_total": round(sum(h["epoch_s"] for h in history), 1),
               "resumes": resumes, "amp_used": use_amp, "amp_note": amp_note, "history": history, "spec": s}
        _atomic_save(res, result_path, as_json=True)
        commit()
        return res

    def take_probe(epoch_end: bool):
        p = probe(model, probe_x, probe_y)
        p.update({"iter": it, "epoch": epoch, "epoch_end": epoch_end})
        probes.append(p)

    last_save, last_epoch_s = time.time(), None
    model.train()
    while epoch < s["epochs"]:
        t_ep = time.time()
        g = torch.Generator(device=device)
        g.manual_seed(s["seed"] * 1_000_003 + epoch)
        perm = torch.randperm(n, device=device, generator=g)
        z = lambda: torch.zeros((), device=device)
        loss_sum, correct, nonfinite, skipped, gn_sum, gn_max = z(), z(), z(), z(), z(), z()
        for i in range(ipe):
            if it in s["probe_iters"] and not (probes and probes[-1]["iter"] == it):
                take_probe(epoch_end=False)
            idx = perm[i * batch:(i + 1) * batch]
            xb = D.augment(D.normalise(x_tr[idx], mean, std), d["flip"], g).contiguous(
                memory_format=torch.channels_last)
            yb = y_tr[idx]
            lr = lr_at(it, total_iters, s)
            for pg in opt.param_groups:
                pg["lr"] = lr
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xb)
                loss = F.cross_entropy(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, s["clip"] if s["clip"] else float("inf"))
            scaler.step(opt)
            scaler.update()
            fin = torch.isfinite(loss)
            gfin = torch.isfinite(gn)
            loss_sum += torch.where(fin, loss.detach(), 0.0)
            correct += (out.argmax(1) == yb).sum()
            nonfinite += ~fin
            skipped += ~gfin  # AMP skips exactly the steps whose gradients are not finite
            gn_sum += torch.where(gfin, gn, 0.0)
            gn_max = torch.maximum(gn_max, torch.where(gfin, gn, 0.0))
            it += 1
        epoch += 1
        stats = torch.stack([loss_sum, correct, nonfinite, skipped, gn_sum, gn_max]).tolist()
        params_finite = bool(torch.stack([torch.isfinite(p).all() for p in params]).all().item())
        v = evaluate(model, d["x_val"], d["y_val"], mean, std, d["num_classes"], use_amp)
        ok_steps = ipe - stats[2]
        last_epoch_s = time.time() - t_ep
        history.append({
            "epoch": epoch, "iter": it, "lr_end": lr,
            "train_loss": stats[0] / ok_steps if ok_steps else "nan",
            "train_err": 100.0 * (1 - stats[1] / (ipe * batch)),
            "val_err": v["err"], "val_loss": v["loss"], "val_class_correct": v["class_correct"],
            "nonfinite_loss_steps": int(stats[2]), "amp_skipped_steps": int(stats[3]),
            "grad_norm_mean": stats[4] / max(1, ipe - stats[3]), "grad_norm_max": stats[5],
            "amp_scale": scaler.get_scale() if use_amp else None,
            "epoch_s": round(last_epoch_s, 2), "resumes": resumes})
        print(f"[{s['id']}] epoch {epoch}/{s['epochs']}  train_err {history[-1]['train_err']:.2f}  "
              f"val_err {v['err']:.2f}  loss {history[-1]['train_loss'] if ok_steps else 'nan'}  "
              f"skipped {int(stats[3])}  {last_epoch_s:.1f}s", flush=True)

        if not params_finite or stats[2] > ipe / 2 or stats[3] == ipe:
            if params_finite:
                take_probe(epoch_end=True)
            why = ("non-finite weights" if not params_finite else
                   "more than half the steps had a non-finite loss" if stats[2] > ipe / 2 else
                   "every step was skipped by the AMP scaler")
            return finish("diverged", why)
        take_probe(epoch_end=True)
        if stop_after_epochs is not None and epoch >= stop_after_epochs and epoch < s["epochs"]:
            save_ckpt()
            return {"status": "stopped", "epochs_done": epoch}
        if deadline is not None and time.time() + 1.5 * last_epoch_s + 60 > deadline:
            return finish("timeout", f"container time limit; resume from epoch {epoch}")
        if time.time() - last_save > s["ckpt_every_s"]:
            save_ckpt()
            last_save = time.time()
    return finish("finished")


def _core(s: dict) -> dict:
    """The spec keys that define the run (a checkpoint may only be resumed by the same run)."""
    skip = {"ckpt_every_s", "git", "timeout_s", "step"}
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items() if k not in skip}
