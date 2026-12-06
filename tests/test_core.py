"""Gate 1: unit tests, run on a Modal T4 before any real training (python experiments/runs.py gate1).

Each test_* function raises AssertionError on failure. No pytest needed: experiments/runs.py runs them
one by one and reports every result. The data-based tests read the Volume (/vol), so they run on Modal.
"""
import inspect
import math
import os
import shutil

import numpy as np
import torch
import torch.nn as nn

from models.cifar_resnet import BasicBlock, CifarResNet
from models.vit import ViT
from training import data as D
from training import trainer as T

DEV = "cuda"
TMP = "/tmp/gate1"


def test_splits():
    sizes = {"cifar10": (45000, 5000), "cifar100": (45000, 5000), "svhn": (65931, 7326)}
    for name, (ntr, nva) in sizes.items():
        s = np.load(f"{D.VOL}/splits/{name}.npz")
        tr, va = s["train_idx"], s["val_idx"]
        assert (len(tr), len(va)) == (ntr, nva), (name, len(tr), len(va))
        assert len(np.intersect1d(tr, va)) == 0, name
        d = D.load_train_val(name, DEV, n_train=1000, n_val=500)
        assert d["x_train"].dtype == torch.uint8 and d["x_train"].shape == (1000, 3, 32, 32)
        assert int(d["y_train"].max()) < D.NUM_CLASSES[name]
        x = D.normalise(D.load_train_val(name, DEV)["x_train"][:20000], d["mean"], d["std"])
        m, sd = x.mean((0, 2, 3)), x.std((0, 2, 3))
        assert m.abs().max() < 0.05 and (sd - 1).abs().max() < 0.1, (name, m.tolist(), sd.tolist())


def test_param_counts_match_paper():
    paper = {20: 0.27, 32: 0.46, 44: 0.66, 56: 0.85, 110: 1.7}  # He et al. 2016, Table 6 (millions)
    for depth, m in paper.items():
        p = sum(q.numel() for q in CifarResNet(depth).parameters())
        q = sum(q.numel() for q in CifarResNet(depth, residual=False).parameters())
        assert p == q, f"plain-{depth} has {q} params, ResNet-{depth} has {p}"
        digits = 1 if depth == 110 else 2
        assert round(p / 1e6, digits) == m, f"ResNet-{depth}: {p} params, paper {m}M"


def test_weighted_layer_count_equals_depth():
    for depth in (8, 20, 56, 110, 218):
        net = CifarResNet(depth)
        n = sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in net.modules())
        assert n == depth, (depth, n)


def test_block_with_zero_convs():
    """With both convolutions zeroed the residual branch outputs 0: a residual block is then relu(x),
    a plain block outputs 0. This is exactly the shortcut's job."""
    torch.manual_seed(0)
    x = torch.randn(4, 16, 8, 8)
    for residual, expected in ((True, torch.relu(x)), (False, torch.zeros_like(x))):
        b = BasicBlock(16, 16, 1, residual, "bn", "relu").eval()
        nn.init.zeros_(b.c1.weight)
        nn.init.zeros_(b.c2.weight)
        assert torch.allclose(b(x), expected), residual
    b = BasicBlock(16, 32, 2, True, "bn", "relu").eval()  # downsampling block, option A shortcut
    nn.init.zeros_(b.c1.weight)
    nn.init.zeros_(b.c2.weight)
    y = b(x)
    assert y.shape == (4, 32, 4, 4)
    assert torch.allclose(y[:, 8:24], torch.relu(x[:, :, ::2, ::2])) and y[:, :8].abs().sum() == 0 \
        and y[:, 24:].abs().sum() == 0


def test_init():
    torch.manual_seed(0)
    net = CifarResNet(56)
    w = net.blocks[-1].c2.weight  # 64 x 64 x 3 x 3, fan_in 576
    assert abs(w.std().item() / math.sqrt(2 / 576) - 1) < 0.05
    for kind in ("xavier", "orthogonal"):
        CifarResNet(20, init=kind)
    z = CifarResNet(20, zero_init=True)
    assert all(b.n2.weight.abs().sum() == 0 for b in z.blocks)
    assert all(b.n1.weight.abs().sum() > 0 for b in z.blocks)
    for bad in (dict(depth=21), dict(depth=20, residual=False, zero_init=True), dict(depth=20, norm="x")):
        try:
            CifarResNet(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad options {bad}")
    for norm in ("gn", "ln", "none"):
        for act in ("gelu", "tanh"):
            assert CifarResNet(20, norm=norm, act=act)(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_probe_matches_autograd_and_has_no_side_effects():
    torch.manual_seed(0)
    net = CifarResNet(20).to(DEV)
    x, y = torch.randn(32, 3, 32, 32, device=DEV), torch.randint(0, 10, (32,), device=DEV)
    net(x)  # move the BN running stats away from their initial values
    before = {n: b.clone() for n, b in net.named_buffers()}
    p = T.probe(net, x, y)
    assert all(q.grad is None for q in net.parameters()), "probe left gradients behind"
    assert all(torch.equal(before[n], b) for n, b in net.named_buffers()), "probe changed BN buffers"
    # reference: the same computation by hand
    ref = CifarResNet(20).to(DEV)
    ref.load_state_dict(net.state_dict())
    ref.train()
    loss = nn.functional.cross_entropy(ref(x), y)
    loss.backward()
    assert abs(p["loss"] - loss.item()) < 1e-4 * max(1, loss.item())
    for n, q in ref.named_parameters():
        if q.dim() > 1:
            g = q.grad
            got = p["params"][n]
            for a, b in zip(got, [g.norm().item(), g.abs().mean().item(), g.abs().max().item(), q.norm().item()]):
                assert abs(a - b) <= 2e-4 * abs(b) + 1e-12, (n, got, b)
    assert len(p["blocks"]["resp_n1"]) == len(net.blocks) == len(p["blocks"]["out_grad"])
    assert all(v > 0 for v in p["blocks"]["out_grad"])
    vit = ViT().to(DEV)
    pv = T.probe(vit, x, y)
    assert len(pv["blocks"]["out_grad"]) == 6 and not pv["blocks"]["resp_n1"]


def test_lr_schedule():
    s = T.full_spec({})
    total = 64000
    assert T.lr_at(0, total, s) == T.lr_at(399, total, s) == 0.1 * 0.1
    assert T.lr_at(400, total, s) == T.lr_at(31999, total, s) == 0.1
    assert abs(T.lr_at(32000, total, s) - 0.01) < 1e-12 and abs(T.lr_at(47999, total, s) - 0.01) < 1e-12
    assert abs(T.lr_at(48000, total, s) - 0.001) < 1e-12 and abs(T.lr_at(63999, total, s) - 0.001) < 1e-12
    c = T.full_spec({"schedule": "cosine", "lr": 1e-3, "warmup_iters": 100})
    assert abs(T.lr_at(99, 1000, c) - 1e-3) < 1e-12 and T.lr_at(0, 1000, c) == 1e-5
    assert T.lr_at(999, 1000, c) < 1e-6
    try:
        T.full_spec({"lrr": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown spec key accepted")


def test_augment():
    g = torch.Generator(device=DEV)
    g.manual_seed(0)
    x = torch.randn(64, 3, 32, 32, device=DEV)
    xp = nn.functional.pad(x, (4, 4, 4, 4))
    for flip in (False, True):
        out = D.augment(x, flip, g)
        assert out.shape == x.shape
        n_flipped = 0
        for b in range(64):
            crops = [xp[b, :, i:i + 32, j:j + 32] for i in range(9) for j in range(9)]
            plain = any(torch.equal(out[b], c) for c in crops)
            mirrored = any(torch.equal(out[b], c.flip(2)) for c in crops)
            assert plain or mirrored, "output is not a crop of the padded image"
            n_flipped += mirrored and not plain
        if flip:
            assert 15 < n_flipped < 49, n_flipped
        else:
            assert n_flipped == 0, "image flipped although flip=False (SVHN)"
    assert D.FLIP["svhn"] is False


def test_evaluate_counts():
    d = D.load_train_val("cifar10", DEV, n_train=128, n_val=1000)
    net = CifarResNet(8).to(DEV).to(memory_format=torch.channels_last)
    v = T.evaluate(net, d["x_val"], d["y_val"], d["mean"], d["std"], 10, amp=True)
    assert sum(v["class_total"]) == 1000 and sum(v["class_correct"]) <= 1000
    assert abs(v["err"] - 100 * (1 - sum(v["class_correct"]) / 1000)) < 1e-9


def _small(**kw):
    s = dict(id="gate1", dataset="cifar10", depth=8, epochs=2, n_train=2560, n_val=500,
             probe_iters=(0, 5), deterministic=True, warmup_iters=5)
    s.update(kw)
    return s


def test_resume_gives_same_model():
    shutil.rmtree(TMP, ignore_errors=True)
    a = T.train(_small(), f"{TMP}/a")
    assert a["status"] == "finished" and a["epochs_done"] == 2 and len(a["history"]) == 2
    stop = T.train(_small(), f"{TMP}/b", stop_after_epochs=1)
    assert stop["status"] == "stopped" and not os.path.exists(f"{TMP}/b/result.json")
    b = T.train(_small(), f"{TMP}/b")
    assert b["status"] == "finished" and b["resumes"] == 1 and len(b["history"]) == 2
    wa, wb = torch.load(f"{TMP}/a/final.pt"), torch.load(f"{TMP}/b/final.pt")
    diff = max((wa[k].float() - wb[k].float()).abs().max().item() for k in wa)
    assert diff < 1e-4, f"resumed model differs from the straight run by {diff}"
    assert abs(a["history"][-1]["val_err"] - b["history"][-1]["val_err"]) <= 0.4  # <= 2 of 500 images
    again = T.train(_small(), f"{TMP}/a")  # a finished run is never trained twice
    assert again["wall_s_this_call"] == a["wall_s_this_call"]
    try:
        T.train(_small(lr=0.2), f"{TMP}/b_other", stop_after_epochs=1)
        os.makedirs(f"{TMP}/c", exist_ok=True)
        shutil.copy(f"{TMP}/b_other/ckpt.pt", f"{TMP}/c/ckpt.pt")
        T.train(_small(), f"{TMP}/c")
    except RuntimeError as e:
        assert "different spec" in str(e)
    else:
        raise AssertionError("resumed from a checkpoint of a different run")


def test_probes_file_and_iterations():
    shutil.rmtree(f"{TMP}/p", ignore_errors=True)
    r = T.train(_small(epochs=1), f"{TMP}/p")
    import json
    probes = json.load(open(f"{TMP}/p/probes.json"))
    assert [p["iter"] for p in probes] == [0, 5, 20], [p["iter"] for p in probes]
    assert probes[-1]["epoch_end"] and len(probes[0]["params"]) == 8
    assert r["iters_per_epoch"] == 20


def test_divergence_is_detected():
    shutil.rmtree(f"{TMP}/div", ignore_errors=True)
    r = T.train(_small(norm="none", lr=1e5, warmup_iters=0, epochs=3, deterministic=False), f"{TMP}/div")
    assert r["status"] == "diverged", r["status"]


def test_float16_guard():
    """Plain-110 explodes gradients at initialisation: the run must switch itself to float32 (gate 2/5)."""
    for depth, residual, expect in ((110, False, False), (20, True, True)):
        out = f"{TMP}/amp{depth}{residual}"
        shutil.rmtree(out, ignore_errors=True)
        r = T.train(_small(depth=depth, residual=residual, epochs=1, deterministic=False), out)
        assert r["amp_used"] is expect, (depth, residual, r["amp_used"], r["amp_note"])
        assert bool(r["amp_note"]) is not expect
        assert r["history"][-1]["amp_scale"] is None or expect


def test_trainer_never_touches_the_test_set():
    src = inspect.getsource(T)
    assert "load_test" not in src and "train=False" not in src and "x_test" not in src


def test_vit_and_ablation_options_train():
    for kw in (dict(model="vit", optimizer="adamw", lr=1e-3, weight_decay=0.05, schedule="cosine", clip=1.0),
               dict(norm="gn"), dict(norm="ln", residual=False), dict(act="tanh", init="orthogonal"),
               dict(zero_init=True), dict(dataset="svhn"), dict(dataset="cifar100", act="gelu", init="xavier")):
        name = "_".join(f"{k}{v}" for k, v in kw.items())
        shutil.rmtree(f"{TMP}/{name}", ignore_errors=True)
        r = T.train(_small(epochs=1, deterministic=False, **kw), f"{TMP}/{name}")
        assert r["status"] == "finished", (kw, r["status"], r.get("reason"))
        assert isinstance(r["final_val_err"], float)
