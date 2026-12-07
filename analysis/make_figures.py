"""Turn the collected runs into the report's figures (results/figures) and tables (results/tables).

Reads only files that already exist locally after `experiments/runs.py collect`:
  results/runs/<id>/result.json, probes.json      training history, per-layer gradient probes
  results/summaries/test_eval.json                one-shot test errors, steps 1-4 + ViT
  results/summaries/test_eval_baselines.json      one-shot test errors, MLP / CNN
  results/baselines/<id>.json                     classical baselines (val choice + one test score)
Nothing here trains, evaluates or chooses anything: every number is read from those files.

  python analysis/make_figures.py
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS, SUM = ROOT / "results" / "runs", ROOT / "results" / "summaries"
FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"

# Colour by role, fixed across every figure (dataviz reference palette, light mode).
RES, PLAIN, OTHER = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "svhn": "SVHN"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 5,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- loading

def load_runs() -> dict:
    out = {}
    for d in RUNS.iterdir():
        if (d / "result.json").exists() and not d.name.startswith(("gate", "smoke", "timing")):
            out[d.name] = json.loads((d / "result.json").read_text())
    return out


def probes(run_id: str) -> list:
    return json.loads((RUNS / run_id / "probes.json").read_text())


RUN = load_runs()
TEST = {**json.loads((SUM / "test_eval.json").read_text())["results"],
        **json.loads((SUM / "test_eval_baselines.json").read_text())["results"]}
CLASSICAL = {p.stem: json.loads(p.read_text()) for p in (ROOT / "results" / "baselines").glob("*.json")}


def is_default(s: dict) -> bool:
    """The standard recipe: BN, ReLU, He init, no clipping, lr 0.1."""
    return (s.get("model", "resnet") == "resnet" and s["norm"] == "bn" and s["act"] == "relu"
            and s["init"] == "he" and not s.get("zero_init") and s.get("clip") is None and s["lr"] == 0.1)


def sweep(dataset: str, epochs: int = 40) -> dict:
    """{(depth, residual): [run ids]} of finished default-recipe runs."""
    g = {}
    for i, r in RUN.items():
        s = r["spec"]
        if (r["status"] == "finished" and s["dataset"] == dataset and s["epochs"] == epochs
                and s["step"] in ("2", "3") and is_default(s)):
            g.setdefault((s["depth"], s["residual"]), []).append(i)
    return g


def mean_sd(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)


def write_table(name: str, header: list, rows: list) -> None:
    with open(TAB / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    fmt = lambda x: (f"{x:.3g}" if abs(x) >= 1e4 else f"{x:.2f}") if isinstance(x, float) else ("–" if x is None else str(x))
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", f"results/figures/{name}.png")


def kind(res: bool) -> str:
    return "ResNet" if res else "plain"


# ---------------------------------------------------------------- R1 / R2: degradation with depth

def fig_degradation():
    g = sweep("cifar10")
    depths = sorted({d for d, _ in g})
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for res, col in ((False, PLAIN), (True, RES)):
        ds = [d for d in depths if (d, res) in g]
        tr = [mean_sd([RUN[i]["final_train_err"] for i in g[(d, res)]]) for d in ds]
        te = [mean_sd([TEST[i]["test_err"] for i in g[(d, res)]]) for d in ds]
        for ax, vals in ((axes[0], tr), (axes[1], te)):
            ax.errorbar(ds, [m for m, _ in vals], yerr=[s for _, s in vals], color=col, marker="o",
                        capsize=2, label=kind(res))
        for d, (trm, _), (tem, tes) in zip(ds, tr, te):
            ids = g[(d, res)]
            rows.append([kind(res), d, len(ids), round(trm, 2),
                         round(st.mean(RUN[i]["final_val_err"] for i in ids), 2), round(tem, 2),
                         round(tes, 2) if len(ids) > 1 else None])
    for ax, t in zip(axes, ("Training error (last epoch)", "Test error")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(depths, [str(d) for d in depths])
        ax.minorticks_off()
        ax.set_xlabel("depth (weight layers)")
        ax.set_title(t, loc="left")
    axes[0].set_ylabel("error (%)")
    axes[1].legend(loc="upper left")
    fig.suptitle("CIFAR-10, 40 epochs: plain nets degrade with depth, ResNets do not", x=0.01, y=1.03, ha="left",
                 fontsize=11)
    save(fig, "fig1_degradation_cifar10")
    write_table("degradation_cifar10", ["net", "depth", "seeds", "train_err", "val_err", "test_err", "test_sd"],
                sorted(rows, key=lambda r: (r[0], r[1])))

    # Paper reproduction (182 epochs) and the deepest ResNet, for R2.
    rep = sorted((i for i, r in RUN.items() if r["spec"]["epochs"] == 182 and r["status"] == "finished"),
                 key=lambda i: RUN[i]["spec"]["depth"])
    paper = {20: 8.75, 32: 7.51, 44: 7.17, 56: 6.97, 110: 6.43}
    write_table("reproduction_182ep", ["net", "depth", "train_err", "val_err", "test_err", "paper_test_err"],
                [["ResNet", RUN[i]["spec"]["depth"], round(RUN[i]["final_train_err"], 2),
                  round(RUN[i]["final_val_err"], 2), round(TEST[i]["test_err"], 2),
                  paper.get(RUN[i]["spec"]["depth"])] for i in rep])


# ---------------------------------------------------------------- training curves (He et al. Fig. 1 / 6 style)

def fig_curves():
    g = sweep("cifar10")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, d in zip(axes, (20, 56, 110)):
        for res, col in ((False, PLAIN), (True, RES)):
            h = RUN[sorted(g[(d, res)])[0]]["history"]  # seed 0
            ep = [x["epoch"] for x in h]
            ax.plot(ep, [x["train_err"] for x in h], color=col, lw=1, ls="--")
            ax.plot(ep, [x["val_err"] for x in h], color=col, label=f"{kind(res)}-{d}")
        ax.set_title(f"depth {d}", loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 100)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("error (%)")
    fig.suptitle("CIFAR-10, seed 0: solid = validation error, dashed = training error", x=0.01, y=1.03, ha="left",
                 fontsize=11)
    save(fig, "fig2_training_curves_cifar10")


# ---------------------------------------------------------------- R3: three datasets

def fig_cross_dataset():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    rows = []
    for ax, (ds, name) in zip(axes, DATASETS.items()):
        g = sweep(ds)
        for res, col in ((False, PLAIN), (True, RES)):
            dd = [d for d in (20, 56, 110) if (d, res) in g]
            v = [mean_sd([TEST[i]["test_err"] for i in g[(d, res)]]) for d in dd]
            ax.errorbar(range(len(dd)), [m for m, _ in v], yerr=[s for _, s in v], color=col, marker="o",
                        capsize=2, label=kind(res))
            for d, (m, s) in zip(dd, v):
                ids = g[(d, res)]
                rows.append([name, kind(res), d, len(ids),
                             round(st.mean(RUN[i]["final_train_err"] for i in ids), 2),
                             round(st.mean(RUN[i]["final_val_err"] for i in ids), 2), round(m, 2),
                             round(s, 2) if len(ids) > 1 else None])
        ax.set_xticks(range(3), ["20", "56", "110"])
        ax.set_xlabel("depth")
        ax.set_ylim(0, 100)
        ax.set_title(name, loc="left")
    axes[0].set_ylabel("test error (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Same pattern on all three datasets (40 epochs; mean ± sd over seeds 0–2, "
                 "CIFAR-10 depth 110 seed 0 only)", x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, "fig3_cross_dataset")
    write_table("cross_dataset", ["dataset", "net", "depth", "seeds", "train_err", "val_err", "test_err", "test_sd"],
                rows)


# ---------------------------------------------------------------- R4: ablations at depth 56

ABLATIONS = [  # (label, spec fields that differ from the default)
    ("default: BN, ReLU, He init", {}),
    ("GroupNorm", {"norm": "gn"}), ("LayerNorm", {"norm": "ln"}), ("no normalisation", {"norm": "none"}),
    ("Xavier init", {"init": "xavier"}), ("orthogonal init", {"init": "orthogonal"}),
    ("zero-init last BN of block", {"zero_init": True}),
    ("gradient clipping 1.0", {"clip": 1.0}),
    ("GELU", {"act": "gelu"}), ("tanh", {"act": "tanh"}),
    ("learning rate 0.01", {"lr": 0.01}),
]


def ablation_ids(change: dict, res: bool) -> list:
    base = {"norm": "bn", "act": "relu", "init": "he", "zero_init": False, "clip": None, "lr": 0.1}
    want = {**base, **change}
    return sorted(i for i, r in RUN.items()
                  if r["spec"]["dataset"] == "cifar10" and r["spec"].get("depth") == 56
                  and r["spec"]["residual"] == res and r["spec"]["epochs"] == 40
                  and r["spec"].get("model", "resnet") == "resnet"
                  and all((r["spec"].get(k) or (False if k == "zero_init" else None)) == v
                          for k, v in want.items()))


def fig_ablations():
    rows, y = [], np.arange(len(ABLATIONS))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for res, col, dy in ((False, PLAIN, 0.14), (True, RES, -0.14)):
        xs, ys = [], []
        for yy, (label, ch) in zip(y, ABLATIONS):
            ids = ablation_ids(ch, res)
            fin = [i for i in ids if RUN[i]["status"] == "finished"]
            if not ids:
                rows.append([label, kind(res), "not applicable (ResNet only)", None, None, None])
                ax.text(2, yy + dy, "plain: not applicable (no residual branch)", va="center", fontsize=8, color=INK2)
                continue
            if not fin:
                rows.append([label, kind(res), "diverged", None, None, None])
                ax.text(2, yy + dy, "ResNet-56 diverged (epoch 1)", va="center", fontsize=8, color=INK2)
                continue
            te = st.mean(TEST[i]["test_err"] for i in fin)
            rows.append([label, kind(res), f"finished ({len(fin)} seed{'s' if len(fin) > 1 else ''})",
                         round(st.mean(RUN[i]["final_train_err"] for i in fin), 2),
                         round(st.mean(RUN[i]["final_val_err"] for i in fin), 2), round(te, 2)])
            xs.append(te)
            ys.append(yy + dy)
        ax.scatter(xs, ys, color=col, s=36, zorder=3, label=f"{kind(res)}-56",
                   edgecolors=SURFACE, linewidths=1)
    ax.set_yticks(y, [a for a, _ in ABLATIONS])
    ax.axhline(y[0] - 0.5, color=INK2, lw=0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("test error (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Changing one thing at a time at depth 56 (CIFAR-10, 40 epochs; default row = mean of 3 seeds)",
                 loc="left", fontsize=10)
    save(fig, "fig4_ablations_depth56")
    write_table("ablations_depth56", ["setting", "net", "status", "train_err", "val_err", "test_err"], rows)


# ---------------------------------------------------------------- R5: per-layer gradients

def layer_grads(run_id: str, which: int) -> np.ndarray:
    """L2 norm of the weight gradient of every layer (network order) at probe `which` (0 = initialisation)."""
    p = probes(run_id)[which]
    return np.array([float(v[0]) for v in p["params"].values()])


def fig_gradients():
    g = sweep("cifar10")
    depths = (20, 56, 110)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey="row")
    for c, d in enumerate(depths):
        for res, col in ((False, PLAIN), (True, RES)):
            rid = sorted(g[(d, res)])[0]
            for r, which in enumerate((0, -1)):
                v = layer_grads(rid, which)
                axes[r, c].plot(np.arange(1, len(v) + 1), v, color=col, lw=1.4, label=kind(res))
        axes[0, c].set_title(f"depth {d}", loc="left")
        axes[1, c].set_xlabel("layer (input → output)")
    for r, t in enumerate(("at initialisation", "after 40 epochs")):
        axes[r, 0].set_ylabel(f"‖∂L/∂W‖₂ {t}")
        for ax in axes[r]:
            ax.set_yscale("log")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Weight-gradient norm per layer, CIFAR-10 seed 0 (one fixed batch of 256 images, float32)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, "fig5_layer_gradients")

    # Spread of the per-layer gradient norms at initialisation, for every depth.
    rows = []
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ds_all = sorted({d for d, _ in g})
    for res, col in ((False, PLAIN), (True, RES)):
        ds, spread = [], []
        for d in ds_all:
            if (d, res) not in g:
                continue
            v = layer_grads(sorted(g[(d, res)])[0], 0)
            ds.append(d)
            spread.append(v.max() / v.min())
            rows.append([kind(res), d, float(f"{v.max():.4g}"), float(f"{v.min():.4g}"),
                         float(f"{v.max() / v.min():.4g}"), int(np.argmax(v)) + 1, len(v)])
        ax.plot(ds, spread, color=col, marker="o", label=kind(res))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ds_all, [str(d) for d in ds_all])
    ax.minorticks_off()
    ax.set_xlabel("depth")
    ax.set_ylabel("largest / smallest layer gradient norm")
    ax.legend(loc="upper left")
    ax.set_title("At initialisation, plain nets' gradients spread over\nmany orders of magnitude (CIFAR-10, seed 0)",
                 loc="left")
    save(fig, "fig6_gradient_spread_init")
    write_table("gradient_spread_init", ["net", "depth", "max_layer_grad", "min_layer_grad", "ratio",
                                         "layer_of_max", "layers"], rows)

    # Heatmap: layer x training time, plain-56 vs ResNet-56.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    mats = []
    for res in (False, True):
        pr = probes(sorted(g[(56, res)])[0])
        mats.append((np.array([[float(v[0]) for v in p["params"].values()] for p in pr]).T,
                     [p["iter"] / RUN[sorted(g[(56, res)])[0]]["iters_per_epoch"] for p in pr]))
    lo = min(m[m > 0].min() for m, _ in mats)
    hi = max(m.max() for m, _ in mats)
    for ax, res, (m, ep) in zip(axes, (False, True), mats):
        im = ax.imshow(m, aspect="auto", origin="lower", cmap=BLUES, norm=LogNorm(lo, hi),
                       interpolation="nearest")
        ticks = [0, 4] + list(range(9, len(ep), 10)) + [len(ep) - 1]
        ax.set_xticks(ticks, [f"{ep[t]:.2g}" for t in ticks])
        ax.set_xlabel("epoch (probe points)")
        ax.set_title(f"{kind(res)}-56", loc="left")
        ax.grid(False)
    axes[0].set_ylabel("layer (input → output)")
    fig.colorbar(im, ax=axes, label="‖∂L/∂W‖₂ (log scale)", fraction=0.03)
    fig.suptitle("Weight-gradient norm per layer during training, CIFAR-10 seed 0 (darker = larger)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, "fig7_gradient_heatmap_56")

    # Layer responses (He et al. 2016, Fig. 7): std of each block's second BN output, after training.
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    resp_rows = []
    for ax, d in zip(axes, depths):
        for res, col in ((False, PLAIN), (True, RES)):
            v = probes(sorted(g[(d, res)])[0])[-1]["blocks"]["resp_n2"]
            resp_rows.append([kind(res), d, f"{min(v):.3g}", f"{max(v):.3g}", int(np.argmax(v)) + 1])
            ax.plot(np.arange(1, len(v) + 1), v, color=col, lw=1.4, label=kind(res))
        ax.set_title(f"depth {d}", loc="left")
        ax.set_xlabel("block")
    axes[0].set_ylabel("std of block response (log)")
    axes[0].set_yscale("log")
    axes[0].legend(loc="upper right")
    fig.suptitle("Layer responses after training (std of each block's second BN output; cf. He et al. Fig. 7)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, "fig8_layer_responses")
    write_table("layer_responses", ["net", "depth", "min_block_std", "max_block_std", "block_of_max"], resp_rows)


# ---------------------------------------------------------------- algorithm comparison

def fig_baselines():
    methods = [("perceptron", "perceptron"), ("HOG + decision tree", "hog-dt"), ("HOG + random forest", "hog-rf"),
               ("HOG + SVM", "hog-svm"), ("MLP", "mlp"), ("small CNN", "cnn"),
               ("plain-56", ("res", 56, False)), ("ResNet-56", ("res", 56, True)), ("ResNet-110", ("res", 110, True))]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    y = np.arange(len(methods))[::-1]
    for ax, (ds, name) in zip(axes, DATASETS.items()):
        g = sweep(ds)
        for yy, (label, key) in zip(y, methods):
            if isinstance(key, tuple):
                ids = g.get((key[1], key[2]), [])
                te = [TEST[i]["test_err"] for i in ids]
                va = [RUN[i]["final_val_err"] for i in ids]
            elif key in ("mlp", "cnn"):
                ids = sorted(i for i in TEST if i.startswith(f"{ds}-{key}-"))
                te = [TEST[i]["test_err"] for i in ids]
                va = [RUN[i]["final_val_err"] for i in ids]
            else:
                r = CLASSICAL.get(f"{ds}-{key}-s0")
                te = [r["test_err"]] if r else []
                va = [r["chosen"]["val_err"]] if r else []
            if not te:
                rows.append([name, label, 0, None, None, None])
                ax.text(1, yy, "not finished", va="center", fontsize=8, color=INK2)
                continue
            m = st.mean(te)
            rows.append([name, label, len(te), round(st.mean(va), 2), round(m, 2),
                         round(st.stdev(te), 2) if len(te) > 1 else None])
            col = RES if label.startswith("ResNet") else PLAIN if label.startswith("plain") else OTHER
            ax.barh(yy, m, color=col, height=0.62)
            ax.text(m + 1, yy, f"{m:.1f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, 105)
        ax.set_title(name, loc="left")
        ax.set_xlabel("test error (%)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [m for m, _ in methods])
    fig.suptitle("Algorithm comparison (deep nets: 40 epochs, mean of seeds 0–2; classical: seed 0)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, "fig9_baselines")
    write_table("baselines", ["dataset", "method", "seeds", "val_err", "test_err", "test_sd"], rows)


# ---------------------------------------------------------------- Part 15 extras: loss, gap, gradients over time

def fig_loss_and_gap():
    g = sweep("cifar10")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, d in zip(axes, (20, 56, 110)):
        for res, col in ((False, PLAIN), (True, RES)):
            h = RUN[sorted(g[(d, res)])[0]]["history"]  # seed 0
            ep = [x["epoch"] for x in h]
            ax.plot(ep, [x["train_loss"] for x in h], color=col, lw=1, ls="--")
            ax.plot(ep, [x["val_loss"] for x in h], color=col, label=f"{kind(res)}-{d}")
        ax.set_title(f"depth {d}", loc="left")
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("cross-entropy loss (log scale)")
    fig.suptitle("CIFAR-10, seed 0: solid = validation loss, dashed = training loss", x=0.01, y=1.03, ha="left",
                 fontsize=11)
    save(fig, "fig10_loss_curves_cifar10")

    # Generalisation gap = validation error - training error at the last epoch, against depth.
    rows = []
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    depths = sorted({d for d, _ in g})
    for res, col in ((False, PLAIN), (True, RES)):
        ds = [d for d in depths if (d, res) in g]
        v = [mean_sd([RUN[i]["final_val_err"] - RUN[i]["final_train_err"] for i in g[(d, res)]]) for d in ds]
        ax.errorbar(ds, [m for m, _ in v], yerr=[s for _, s in v], color=col, marker="o", capsize=2,
                    label=kind(res))
        rows += [[kind(res), d, len(g[(d, res)]), round(m, 2), round(s, 2) if len(g[(d, res)]) > 1 else None]
                 for d, (m, s) in zip(ds, v)]
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths, [str(d) for d in depths])
    ax.minorticks_off()
    ax.set_xlabel("depth")
    ax.set_ylabel("validation − training error (points)")
    ax.legend(loc="lower left")
    ax.set_title("Generalisation gap at the last epoch\n(CIFAR-10, 40 epochs)", loc="left")
    save(fig, "fig11_generalisation_gap_cifar10")
    write_table("generalisation_gap_cifar10", ["net", "depth", "seeds", "gap_mean", "gap_sd"], rows)


def fig_gradients_over_training():
    g = sweep("cifar10")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    rows = []
    for ax, d in zip(axes, (20, 56, 110)):
        for res, col in ((False, PLAIN), (True, RES)):
            rid = sorted(g[(d, res)])[0]
            pr, ipe = probes(rid), RUN[rid]["iters_per_epoch"]
            ep = [p["iter"] / ipe for p in pr]
            first = [float(next(iter(p["params"].values()))[0]) for p in pr]
            last = [float(list(p["params"].values())[-1][0]) for p in pr]  # fc weight (weights only, in order)
            after = [f for p, f in zip(pr, first) if p["iter"] >= 400]  # after the 400-iteration warm-up
            rows.append([kind(res), d, f"{first[0]:.3g}", f"{min(after):.3g}", f"{max(after):.3g}",
                         f"{first[-1]:.3g}", f"{last[0]:.3g}", f"{float(np.median(last)):.3g}"])
            ax.plot(ep, first, color=col, label=f"{kind(res)}: first conv")
            ax.plot(ep, last, color=col, lw=1, ls=":", label=f"{kind(res)}: fc layer")
        ax.set_yscale("log")
        ax.set_title(f"depth {d}", loc="left")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("‖∂L/∂W‖₂ (log scale)")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Gradient norm of the first and the last layer during training (CIFAR-10, seed 0, fixed probe batch)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, "fig12_gradients_over_training")
    write_table("gradients_over_training", ["net", "depth", "first_conv_init", "first_conv_min_after_warmup",
                                            "first_conv_max_after_warmup", "first_conv_final", "fc_init",
                                            "fc_median"], rows)


def fig_reproduction():
    rep = sorted((i for i, r in RUN.items() if r["spec"]["epochs"] == 182 and r["status"] == "finished"),
                 key=lambda i: RUN[i]["spec"]["depth"])
    paper = {20: 8.75, 32: 7.51, 44: 7.17, 56: 6.97}
    fig, ax = plt.subplots(figsize=(6, 3.3))
    x = np.arange(len(rep))
    ours = [TEST[i]["test_err"] for i in rep]
    pp = [paper.get(RUN[i]["spec"]["depth"]) for i in rep]
    ax.bar(x - 0.18, ours, 0.34, color=RES, label="ours (seed 0, test)")
    ax.bar([xx + 0.18 for xx, p in zip(x, pp) if p], [p for p in pp if p], 0.34, color=OTHER,
           label="He et al. 2016 (test)")
    for xx, o in zip(x, ours):
        ax.text(xx - 0.18, o + 0.15, f"{o:.2f}", ha="center", fontsize=8)
    for xx, p in zip(x, pp):
        if p:
            ax.text(xx + 0.18, p + 0.15, f"{p:.2f}", ha="center", fontsize=8)
        else:
            ax.text(xx + 0.18, 0.4, "not in\npaper", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, [f"ResNet-{RUN[i]['spec']['depth']}" for i in rep])
    ax.set_ylabel("CIFAR-10 test error (%)")
    ax.set_ylim(0, 10)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Paper reproduction, full recipe (182 epochs)", loc="left")
    save(fig, "fig13_reproduction_vs_paper")


def table_balanced():
    """Per-class (balanced) test error, which matters for imbalanced SVHN."""
    rows = []
    for ds, name in DATASETS.items():
        g = sweep(ds)
        for (d, res), ids in sorted(g.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if d not in (20, 56, 110):
                continue
            bal = [100 * (1 - st.mean(c / t for c, t in zip(TEST[i]["class_correct"], TEST[i]["class_total"])))
                   for i in ids]
            worst = [100 * (1 - min(c / t for c, t in zip(TEST[i]["class_correct"], TEST[i]["class_total"])))
                     for i in ids]
            rows.append([name, kind(res), d, len(ids), round(st.mean(TEST[i]["test_err"] for i in ids), 2),
                         round(st.mean(bal), 2), round(st.mean(worst), 2)])
    write_table("balanced_error", ["dataset", "net", "depth", "seeds", "test_err", "balanced_test_err",
                                   "worst_class_err"], rows)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    fig_degradation()
    fig_curves()
    fig_cross_dataset()
    fig_ablations()
    fig_gradients()
    fig_baselines()
    fig_loss_and_gap()
    fig_gradients_over_training()
    fig_reproduction()
    table_balanced()
