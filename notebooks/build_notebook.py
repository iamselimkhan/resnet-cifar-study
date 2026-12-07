"""Builds notebooks/research_experiments.ipynb (Part 14). Run, then execute the notebook:

  python notebooks/build_notebook.py
  jupyter nbconvert --to notebook --execute --inplace notebooks/research_experiments.ipynb
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("research_experiments.ipynb"))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Why Do Residual Networks Work? â€” research notebook

This notebook explains the project and demonstrates its main ideas on a laptop CPU. It is the companion of the
report (`reports/report.pdf`) and the slides.

**How the project is split**

| part | where | what |
|---|---|---|
| training and evaluation | Python scripts (`training/`, `experiments/`), run on Modal cloud GPUs | every network in the report |
| analysis | `analysis/make_figures.py` | figures and tables from the logged results |
| explanation and demonstration | **this notebook** | the ideas, a small live experiment, the results, the trained models |

**Rules this notebook follows**

- It **trains nothing**. All training happened in the scripts, and every run is recorded in `PROJECT_LOG.md`.
- It **never uses the test set**. Test errors were computed once, at the end of the project. Below they are
  only *read* from the result files. Everything computed here uses the 5,000 **validation** images.
- Every number shown comes from code in this notebook or from a file in `results/`.

**Before running:** `python demo/prepare_demo.py` (downloads the six trained CIFAR-10 models and the
validation images; see `demo/`). Then run the cells from top to bottom. It takes about a minute on a CPU.
""")

md("""
## 1. Setup

The notebook imports the project's own code rather than copying it, so what is explained here is exactly
what was trained: `models/cifar_resnet.py` builds the networks and `training/trainer.py` contains the gradient
probe.
""")
code(r"""
import csv, json, sys, time, inspect
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "models").exists():          # started from notebooks/
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demo"))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

from models.cifar_resnet import CifarResNet, BasicBlock
from training.trainer import probe
from model_io import CLASSES, load_model, load_val, normalise, predict

RESULTS = ROOT / "results"
BLUE, ORANGE = "#2a78d6", "#eb6834"
torch.set_num_threads(max(1, torch.get_num_threads()))
print("torch", torch.__version__, "| numpy", np.__version__, "| project folder:", ROOT.name)
""")

md(r"""
## 2. The two networks differ in one line

He et al. (2016) build CIFAR networks of depth $6n+2$: one $3\times3$ convolution, three stages of $n$ blocks
(16, 32 and 64 filters), global average pooling and one linear layer. Each block has two $3\times3$
convolutions with batch normalisation (BN) and ReLU.

- A **plain** block computes $x_{l+1} = \mathrm{ReLU}(F(x_l))$.
- A **residual** block computes $x_{l+1} = \mathrm{ReLU}(x_l + F(x_l))$: the input is added back ("shortcut").

The shortcut is *option A* of the paper: identity, with zero-padding when the number of channels grows. It
has **no parameters**, so plain-N and ResNet-N have exactly the same weights. This is what makes the comparison
fair. The code of one block shows the only difference:
""")
code(r"""
print(inspect.getsource(BasicBlock.forward))
""")
code(r"""
for depth in (20, 56, 110):
    p = sum(t.numel() for t in CifarResNet(depth, residual=False).parameters())
    r = sum(t.numel() for t in CifarResNet(depth, residual=True).parameters())
    print(f"depth {depth:>3}: plain {p:>9,} parameters   ResNet {r:>9,} parameters   equal: {p == r}")
""")

md("""
## 3. The data

CIFAR-10 has 50,000 training images in 10 classes; we split off 5,000 of them as a **validation** set
(fixed, stratified, `results/splits/cifar10.npz`) and train on the remaining 45,000. The demo file holds
exactly those 5,000 validation images, which no model saw during training.

Preprocessing is the same as in training (`training/data.py`): scale pixels to [0, 1], subtract the mean
image of the training part, divide by the per-channel standard deviation.
""")
code(r"""
x_val, y_val = load_val()
print("validation images:", x_val.shape, x_val.dtype, "| images per class:", np.bincount(y_val))

fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for ax, i in zip(axes.flat, np.random.default_rng(0).choice(len(y_val), 16, replace=False)):
    ax.imshow(x_val[i].transpose(1, 2, 0)); ax.set_title(CLASSES[y_val[i]], fontsize=9); ax.axis("off")
fig.suptitle("16 CIFAR-10 validation images (32 x 32 pixels)"); plt.tight_layout(); plt.show()

xn = normalise(x_val[:1000])
print(f"after preprocessing: mean {xn.mean():.3f}, std {xn.std():.3f} (close to 0 and 1)")
""")

md(r"""
## 4. Live experiment: gradients at initialisation

**Question (R5).** The paper argues that degradation is *not* caused by vanishing gradients, because BN keeps
the forward signal well-scaled. What do the per-layer gradients actually look like?

**Method.** Build freshly initialised networks (He initialisation, seed 0), run one forward and backward pass
on a batch of validation images, and measure the L2 norm of the loss gradient for the weights of every layer.
We use the **same `probe` function** that recorded gradients during training.

**Why it matters.** Backpropagation multiplies the gradient by one Jacobian per layer:
$\frac{\partial L}{\partial x_l} = \frac{\partial L}{\partial x_L}\prod_{k=l}^{L-1}\frac{\partial x_{k+1}}{\partial x_k}$.
In a plain network each factor is $\partial F/\partial x$, so the product can grow or shrink exponentially with
depth. In a residual network each factor is $I + \partial F/\partial x$; the identity term keeps a direct path
from the loss to every layer.

This uses 128 validation images, whereas training probed 256 training images. The numbers therefore differ
slightly from the logged table (`gradient_spread_init`); the pattern is what we compare.
""")
code(r"""
xb = normalise(x_val[:128]); yb = torch.from_numpy(y_val[:128])
grads = {}
for residual, name in ((False, "plain"), (True, "ResNet")):
    for depth in (20, 56, 110):
        torch.manual_seed(0)
        model = CifarResNet(depth, residual=residual)
        t = time.time()
        p = probe(model, xb, yb)
        g = np.array([v[0] for v in p["params"].values()])    # gradient L2 norm per layer, input -> output
        grads[(name, depth)] = g
        print(f"{name:>6}-{depth:<3} loss {p['loss']:.3f}  largest layer gradient {g.max():10.3g} at layer "
              f"{g.argmax() + 1:>3} of {len(g)}   largest/smallest {g.max() / g.min():10.3g}   ({time.time() - t:.1f} s)")
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, depth in zip(axes, (20, 56, 110)):
    for name, colour in (("plain", ORANGE), ("ResNet", BLUE)):
        g = grads[(name, depth)]
        ax.semilogy(np.arange(1, len(g) + 1), g, color=colour, lw=2, label=name)
    ax.set_title(f"depth {depth}"); ax.set_xlabel("layer (1 = next to the input)")
axes[0].set_ylabel("weight-gradient L2 norm (log scale)"); axes[0].legend()
fig.suptitle("Per-layer gradient at initialisation (CIFAR-10, 128 validation images, seed 0, CPU)")
plt.tight_layout(); plt.show()
""")
code(r"""
rows = list(csv.DictReader(open(RESULTS / "tables" / "gradient_spread_init.csv", encoding="utf-8")))
print("Logged during training (256 training images, float32), largest/smallest layer gradient:")
for r in rows:
    if r["depth"] in ("20", "56", "110"):
        print(f"  {r['net']:>6}-{r['depth']:<3}  ratio {float(r['ratio']):10.3g}   largest at layer {r['layer_of_max']}")
""")
md("""
**What we see.** In plain networks of 20 layers or more, the gradient is largest next to the **input** (layer 2),
and the gap between the largest and smallest layer grows extremely fast with depth (in the logged table:
about 6 at 20 layers, about 2,400 at 56, about 3.4 million at 110). With BN, the plain network's gradients
**explode toward the input**; they do not vanish. In ResNets the largest gradient is at the output end and the
gap grows only slowly (about 16, 67 and 77 at the same depths). Section 6 shows what happens
later in training: the early layers of deep plain networks end up receiving almost no gradient.

*This is the interpretation we give in the report: shortcuts keep all layers on a common gradient scale, so a
single learning rate suits all of them. The measurement shows that the two go together; it is not a
controlled proof that one causes the other.*
""")

md("""
## 5. Results of the cloud experiments

The following figures were made by `analysis/make_figures.py` from the logged runs. The notebook only reads
them. Most experiments use a 40-epoch schedule (the same for both families); only the paper reproduction
uses the full 182-epoch recipe.

### 5.1 Paper reproduction (182 epochs, seed 0, test error)
""")
code(r"""
def table(name, cols=None):
    rows = list(csv.DictReader(open(RESULTS / "tables" / f"{name}.csv", encoding="utf-8")))
    cols = cols or list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    display(Markdown("\n".join(lines)))

table("reproduction_182ep")
display(Image(filename=str(RESULTS / "figures" / "fig13_reproduction_vs_paper.png"), width=650))
""")
md("""
Our single runs land within 0.3 points of the paper for depths 20–44 and 0.63 points for depth 56. Each is one
seed; in the 40-epoch runs ResNet-56's test error varies between seeds with a standard deviation of 0.38 points.
So the reproduction is *close to* the paper; we cannot claim it is identical.

### 5.2 Degradation: plain networks get worse with depth (R1, R2)
""")
code(r"""
table("degradation_cifar10")
display(Image(filename=str(RESULTS / "figures" / "fig1_degradation_cifar10.png"), width=850))
""")
md("""
The **training** error of plain networks rises from depth 20â€“32 onwards. A deeper network that fits its own
training data worse is not overfitting: this is the *degradation problem*. ResNets of the same depths and the
same parameter counts keep improving, up to the deepest one we trained (218 layers, full schedule).

### 5.3 How the gradients evolve during training
""")
code(r"""
table("gradients_over_training")
display(Image(filename=str(RESULTS / "figures" / "fig12_gradients_over_training.png"), width=900))
""")
md("""
After the first few hundred iterations the initial explosion is gone. Plain-56 and ResNet-56 then look
similar, but plain-110's first layer receives gradients thousands of times smaller than ResNet-110's for the
whole run (at the end about 5e-05 against 0.05, a factor of about 1,000): its early layers hardly learn.

### 5.4 Three datasets (R3, R6) and alternative fixes (R4)
""")
code(r"""
display(Image(filename=str(RESULTS / "figures" / "fig3_cross_dataset.png"), width=900))
table("ablations_depth56")
display(Image(filename=str(RESULTS / "figures" / "fig4_ablations_depth56.png"), width=800))
""")
md("""
- The pattern holds on CIFAR-10, CIFAR-100 and SVHN. The plain network fails at depth 110 on every dataset
  (validation error 83 %, 96 % and 81 %), while ResNet-110 is the best or close to the best of its family.
- At depth 56, no single change rescues the plain network. GELU helps most, but it is still far from
  ResNet-56. The ablations are single seeds; differences smaller than about two seed standard deviations
  (plain 1.38, ResNet 0.38 points) are not meaningful.
- ResNet-56 hardly changes with Xavier or orthogonal initialisation, clipping or GELU. It is clearly worse with
  tanh, GroupNorm or LayerNorm, and without normalisation it diverged.

### 5.5 Context: other algorithms
""")
code(r"""
display(Image(filename=str(RESULTS / "figures" / "fig9_baselines.png"), width=900))
""")

md("""
## 6. The trained models

We load the six CIFAR-10 depth-study models (seed 0, 40 epochs) and classify the 5,000 validation images on
the CPU. The result must agree with what was logged on the GPU during training (`val_class_correct` of the
last epoch). If it does, this notebook and the demo are using the same models and preprocessing as training.
""")
code(r"""
models, preds = {}, {}
for net in ("plain", "ResNet"):
    for depth in (20, 56, 110):
        m = load_model(net, depth); models[(net, depth)] = m
        pred = np.concatenate([predict(m, x_val[i:i + 500]).argmax(1) for i in range(0, len(x_val), 500)])
        preds[(net, depth)] = pred
        tag = "res" if net == "ResNet" else "plain"
        run = f"cifar10-{tag}{depth}-bn-relu-he-lr0.1-e40-s0"
        logged = json.loads((RESULTS / "runs" / run / "result.json").read_text())["history"][-1]
        diff = int(np.abs(np.bincount(y_val[pred == y_val], minlength=10) - logged["val_class_correct"]).sum())
        print(f"{net:>6}-{depth:<3} validation error {100 * (pred != y_val).mean():5.2f} %  "
              f"(logged {logged['val_err']:5.2f} %)   per-class counts differ by {diff} image(s)")
""")
code(r"""
acc = {k: [100 * (v[y_val == c] == c).mean() for c in range(10)] for k, v in preds.items()}
fig, ax = plt.subplots(figsize=(11, 3.6))
w = 0.2
for j, (key, colour) in enumerate(((("plain", 56), "#f4a582"), (("plain", 110), ORANGE),
                                   (("ResNet", 56), "#92c5de"), (("ResNet", 110), BLUE))):
    ax.bar(np.arange(10) + (j - 1.5) * w, acc[key], w, color=colour, label=f"{key[0]}-{key[1]}")
ax.axhline(10, color="grey", lw=1, ls="--"); ax.text(9.6, 11.5, "chance", color="grey", ha="right", fontsize=9)
ax.set_xticks(range(10), CLASSES, fontsize=9); ax.set_ylabel("correct (%)"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
ax.set_title("Validation accuracy per class (CIFAR-10, 40 epochs, seed 0)"); ax.legend(ncol=4, fontsize=9)
plt.tight_layout(); plt.show()
""")
md("""
ResNet-110 is about as good as ResNet-56, whereas plain-110 is barely above chance. Its predictions are also
very unconfident, as the next cell shows: the same images, as seen by the 110-layer plain network and the
110-layer ResNet.
""")
code(r"""
idx = np.random.default_rng(1).choice(len(y_val), 8, replace=False)
fig, axes = plt.subplots(1, 8, figsize=(13, 2.9))
pp = predict(models[("plain", 110)], x_val[idx]); pr = predict(models[("ResNet", 110)], x_val[idx])
for ax, i, a, b in zip(axes, idx, pp, pr):
    ax.imshow(x_val[i].transpose(1, 2, 0)); ax.axis("off")
    ax.set_title(f"true: {CLASSES[y_val[i]]}\nplain: {CLASSES[a.argmax()]} {100 * a.max():.0f}%\n"
                 f"ResNet: {CLASSES[b.argmax()]} {100 * b.max():.0f}%", fontsize=8)
fig.suptitle("plain-110 vs ResNet-110 on validation images (prediction and confidence)", y=1.04)
plt.tight_layout(); plt.show()
""")

md("""
## 7. Conclusion

- **Paper finding, reproduced:** deeper plain networks have *higher training error* (degradation), and
  residual networks of the same depth and size do not.
- **Our extensions:** plain networks start to degrade between 20 and 32 layers on CIFAR-10 and fail at 110
  layers on all three datasets. No alternative fix we tried replaces the shortcut, and ResNets still need
  normalisation.
- **Gradients:** with BN, plain gradients at initialisation explode toward the input instead of vanishing.
  Later in training, the early layers of deep plain networks receive almost no gradient. ResNets keep every
  layer on a common gradient scale.
- **Interpretation (ours):** the identity shortcut keeps the backward signal well-conditioned at any depth, so
  all layers can be trained together. This agrees with the measurements, but it is not a controlled causal
  test.

**Limitations.** Most experiments used a 40-epoch schedule. Seeds are few: three for the main comparisons and
one for the ablations. The 1202-layer network was not run. The full list is in the report, Section 15.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
