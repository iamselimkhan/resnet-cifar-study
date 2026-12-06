# Project Log: Why Do Residual Networks Work?

**Started:** 6 December 2026
**Full title:** *Why Do Residual Networks Work? An Experimental Investigation of Network Degradation, Gradient Propagation, and Deep Neural Network Trainability*
**Foundational paper:** He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016 (arXiv:1512.03385)
**Datasets:** CIFAR-10, CIFAR-100, SVHN

This file records the setup conversation: what was decided, why, and what comes next.

---

## 1. Understanding of the project

The research question is **why depth makes plain networks harder to optimize, and what identity shortcuts change about that.** Image classification is only the testbed.

The teacher's 7 November clarification sets the standard: results do not have to beat the original paper. What counts is a **range of results with thorough analysis**.

### Teacher requirements and how we answer them

| # | Requirement | How we answer it |
|---|---|---|
| R1 | Depth at which plain nets start to fail | Plain vs residual depth sweep, plain side |
| R2 | How deep residual nets can go | Same sweep, residual side, pushed to the compute limit |
| R3 | Do results hold across datasets, and why or why not | Main comparison on CIFAR-10, CIFAR-100 and SVHN |
| R4 | Other fixes for vanishing/exploding gradients | Controlled ablations: normalization, initialization, clipping, activations |
| R5 | Per-layer gradient tracking with visualizations | Gradient instrumentation built into the trainer and checked separately |
| R6 | Three datasets | CIFAR-10, CIFAR-100, SVHN |

Also required: a faithful paper reproduction kept separate from the extensions; classical ML and other deep learning baselines; a Rosenblatt perceptron as a historical baseline (Rosenblatt did not invent ResNet).

---

## 2. Role of the original paper

### 2.1 The recipe to reproduce (CIFAR-10)

To be checked against the PDF before writing the config.

- **Data:** 45k/5k train/validation split; per-pixel mean subtraction; 4-pixel padding with a random 32×32 crop and horizontal flip.
- **Architecture:** depth L = 6n + 2; three stages of 16, 32 and 64 filters (feature maps 32, 16, 8); parameter-free zero-padding shortcuts ("option A"); BN after each conv; He initialization; no dropout.
- **Training:** SGD with momentum 0.9, weight decay 1e-4, batch size 128, learning rate 0.1, divided by 10 at 32k and 48k iterations, stopping at 64k (about 182 epochs).
- **ResNet-110:** warm up with learning rate 0.01 until training error drops below 80%, then 0.1.

**Published test errors (%):**

| Model | Params | Test error |
|---|---|---|
| ResNet-20 | 0.27M | 8.75 |
| ResNet-32 | 0.46M | 7.51 |
| ResNet-44 | 0.66M | 7.17 |
| ResNet-56 | 0.85M | 6.97 |
| ResNet-110 | 1.7M | 6.43 (best); 6.61 ± 0.16 (mean of 5 runs) |

### 2.2 The hypothesis to test
The paper argues that degradation in plain **BN** networks is *not* caused by vanishing gradients, because their backward signals stayed healthy. Our gradient tracking may confirm this. If it does, plain-56 gradients will look fine even though it trains worse than plain-20, and real vanishing will only show up in the no-normalization ablation. That would still be a valid finding to report.

Supplementary papers: *Identity Mappings in Deep Residual Networks* (arXiv:1603.05027) for signal propagation; *Residual Networks Behave Like Ensembles of Relatively Shallow Networks* (arXiv:1605.06431).

---

## 3. Design decisions

- **Fair parameter counts come almost for free.** With option-A shortcuts, plain-N and ResNet-N have identical parameter counts. The only difference is the `+ x`. Counts will be printed and checked against the paper.
- **The depth list fits 6n + 2 exactly:** 8, 14, 20, 32, 44, 56, 80, 110, 164, 218 (n = 1 to 36).
- **Naming:** "ResNet-164" in the Identity Mappings paper is a *bottleneck* network. Ours uses basic blocks, so we label it **"basic-164"**.
- **Fair hardware:** every matched pair runs on the same GPU type, recorded in each run's metadata.

---

## 4. Role of the three datasets

| Dataset | What it tests |
|---|---|
| CIFAR-10 | Main dataset and the paper's own benchmark. Used for reproduction and the full depth sweep |
| CIFAR-100 | Same images but 10× the classes and fewer images per class. Does a harder task change the critical depth or the gap between plain and residual? |
| SVHN | Different domain (real digits, 73,257 training images). Does degradation still appear? No horizontal flip; the "extra" split is not used (documented) |

---

## 5. Experiment roadmap

### Mandatory

| Phase | Work | Covers |
|---|---|---|
| 0 | Cloud setup (Modal), environment, GPU check | Part 13 |
| 1 | Paper study + maths: through residual blocks the Jacobian is a product of (I + ∂F/∂x) terms, vs a product of ∂F/∂x terms in plain nets | Understanding |
| 2 | Data pipeline: stratified splits, normalization statistics from training data only, saved split indices | R6, no leakage |
| 3 | One model builder with `residual=True/False`; parameter-count tests; gradient tracker tested on a small known network | Fairness, R5 |
| 4 | **Paper reproduction:** ResNet-20/32/44/56 on CIFAR-10, exact recipe | Paper comparison |
| 5 | **CIFAR-10 depth sweep:** plain vs residual from depth 8 upward | R1, R2 |
| 6 | **Gradient analysis:** per-layer L2 norm, mean/max absolute value, heatmaps, at initialization vs after training | R5 |
| 7 | **Cross-dataset:** depths 20/56/110 × plain/residual × 3 datasets × 3 fixed seeds | R3 |
| 8 | **Core ablations** (one factor at a time, one depth pair, CIFAR-10): BN vs GN vs none; He vs Xavier vs orthogonal init; clipping vs none; ReLU vs 1–2 alternatives | R4 |
| 9 | **Baselines:** perceptron, MLP, plain CNN, HOG + SVM / Random Forest / Decision Tree | Algorithm comparison |
| 10 | Figures, report, presentation | Parts 15–17 |

### Supplementary (if time and compute allow)
ResNet-110 reproduction (with warm-up), depths 164 and 218, full depth sweeps on CIFAR-100 and SVHN, LayerNorm, zero-initialized final BN scale in each block, learning-rate sweeps, small ViT, GUI demo.

### Compute strategy: three budgets
1. The **full paper recipe** only for the reproduction.
2. One fixed **shorter schedule** for the sweep and ablations, identical across plain and residual.
3. **3 seeds** only for the principal comparisons.

The report will state which budget each experiment used.

---

## 6. Compute platform

### Options considered
- **Kaggle:** free, two T4 GPUs, about 30 GPU-hours/week, 12-hour sessions.
- **Google Colab free tier:** unpredictable limits; fine for development only.
- **Modal (chosen):** serverless cloud GPUs driven from a local editor and terminal.

### Modal facts that matter (as of December 2026; check modal.com/pricing)
- Starter plan: no monthly fee plus $30/month free compute credits.
- T4 about $0.59/hour, L4 about $0.80/hour. CPU and memory are billed on top.
- **Academic credits** (up to $10k) exist for researchers. Worth applying.
- **Default function timeout is 5 minutes.** Always set `timeout=` (maximum 24 hours).
- GPU containers can be preempted, so **checkpoint and resume are mandatory**.
- Persist checkpoints and results on a **Modal Volume** and call `vol.commit()`.
- Launch long jobs with `modal run --detach` so they survive closing the laptop.
- Starter plan allows up to 10 GPUs at once, so many runs can go in parallel.

### Budget estimate (to be checked by timing)
Roughly 70–130 T4 GPU-hours in total, about **$45–$90**. Ways to reduce it:
1. Time one epoch of ResNet-20 and ResNet-110 before planning.
2. Load datasets fully onto the GPU and augment there.
3. Use mixed precision (AMP), unscaling gradients before recording gradient norms.
4. Set a spending limit in the Modal dashboard.

### Workflow
```
VS Code (laptop)                         Modal (cloud)
────────────────                         ─────────────
write/edit code         ── modal run ──►  container with pinned image + GPU
quick CPU smoke test                      trains, checkpoints every epoch
(tiny subset, 1 epoch)                    → Volume "resnet-research"
analysis + figures      ◄─ modal volume get ─  logs, metrics, checkpoints
report / GUI demo
```
Long jobs use `modal deploy` + `.spawn()` instead of `modal run`, so they keep running when the laptop sleeps (see section 9, Phase 2a).

---

## 7. Editor: VS Code instead of PyCharm
PyCharm was too heavy for the laptop (Dell Inspiron 3501, Windows), so we switched to VS Code.

- Extensions: **Python** and **Jupyter** (Microsoft); GitLens optional.
- **PyTorch is not installed locally.** All training runs on Modal.
- Later: exclude `data/`, `checkpoints/`, `runs/` and `.venv/` from VS Code indexing via `.vscode/settings.json`.

---

## 8. Files created so far

Folder: `Desktop\Selims DL project` (moved from `Documents\residual_research` on 6 December 2026; `.venv` rebuilt there with Python 3.12.10)

| File | Purpose |
|---|---|
| `gpu_check.py` | Starts a T4 container on Modal and prints Python, PyTorch, CUDA and GPU name/VRAM; runs a test matrix multiply |
| `requirements-local.txt` | Laptop packages (only `modal` for now) |
| `requirements.txt` | Training-container packages, pinned to the versions verified by the GPU check (torch 2.15.0, torchvision 0.29.2, numpy 2.4.6, pillow 13.0.0); scipy 1.17.1 added in Phase 2 (needed to read SVHN) |
| `experiments/download_datasets.py` | Downloads CIFAR-10, CIFAR-100 and SVHN into the Modal Volume, checks MD5 and image/label counts; commands `launch`, `status`, `collect` (see section 9) |
| `results/summaries/dataset_manifest.json` | Verified sizes, class counts and checks for every split, with the source URLs |

### Git and folder structure (6 December 2026)
Git repository initialised on branch `main` (not yet committed). Empty folders created, each holding a `.gitkeep` so git tracks it; code files are added one phase at a time.

| Folder | Will hold |
|---|---|
| `configs/` | YAML configs: paper reproduction, depth sweep, ablations |
| `models/` | Perceptron, MLP, plain/residual CNN builder, ViT |
| `datasets/` | Data loading, splits, normalization |
| `training/` | Trainer, checkpointing, metrics, gradient tracking |
| `experiments/` | Entry scripts that launch runs on Modal |
| `analysis/` | Scripts that turn logs into tables and figures |
| `tests/` | Parameter-count and gradient-tracker tests (Phase 3); added to the Part 14 layout |
| `notebooks/` | The explanatory research notebook |
| `results/figures`, `results/tables`, `results/summaries` | Final outputs, tracked in git |
| `reports/` | Report and presentation |

`data/`, `checkpoints/` and `runs/` are not created locally: datasets, checkpoints and raw run logs live on the Modal Volume and are git-ignored.
| `.gitignore` | Excludes `.venv`, datasets, checkpoints, runs and model weights |
| `README.md` | Project title and setup commands |
| `PROJECT_LOG.md` | This file |

---

## 9. Current status and next steps

**Status:** Phase 2a done: datasets downloaded and verified (6 December 2026, see below). Phase 0 GPU check **passed**.

**Local environment:**
- `.venv` built with **Python 3.12.10** (Python 3.15 is also installed but was avoided because it is too new for some dependencies; the laptop's Python does not need to match the container's).
- `modal` 1.7.0 installed; already signed in (profile `gaming-pranto47`), so `modal setup` was not needed.

**`modal run gpu_check.py` result (image built in 42 s):**

| Item | Value |
|---|---|
| Container Python | 3.11.12 |
| PyTorch | 2.15.0+cu132 |
| torchvision | 0.29.2 |
| CUDA | 13.2 |
| cuDNN wheel | nvidia-cudnn-cu13 9.26.0.51 |
| GPU | Tesla T4, 15.7 GB VRAM |
| 4096×4096 matmul | OK, finite |

The closing message "Timed out waiting for final app logs" is a harmless client message; the app completed.

**Still to do:**
- Select the `.venv` interpreter in VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter*.
- Set a spending limit in the Modal dashboard.

**Still to tell the supervisor:**
- [x] Output of `modal run gpu_check.py`
- [ ] Project deadline
- [ ] Number of group members

**After the GPU check passes:** pin package versions → set up GitHub repo and folder structure → download datasets into a Modal Volume → Phase 1 (paper study).

### Phase 2a: datasets downloaded and verified (6 December 2026)

**Result: all three datasets passed every check.** They are on the Modal Volume `resnet-research` under `data/cifar10`, `data/cifar100` and `data/svhn`. Summary in `results/summaries/dataset_manifest.json`.

| Dataset / split | Images (official) | Class counts (min-max) | Checks |
|---|---|---|---|
| CIFAR-10 train | 50,000 (50,000) | 5,000-5,000 | all PASS |
| CIFAR-10 test | 10,000 (10,000) | 1,000-1,000 | all PASS |
| CIFAR-100 train | 50,000 (50,000) | 500-500 | all PASS |
| CIFAR-100 test | 10,000 (10,000) | 100-100 | all PASS |
| SVHN train | 73,257 (73,257) | 4,659-13,861 | all PASS |
| SVHN test | 26,032 (26,032) | 1,595-5,099 | all PASS |

Checks: MD5 against torchvision's published checksum, count equals the official count, one label per image, images are uint8 32×32×3, labels in range, every class present.

**Note for later:** SVHN is **imbalanced** (the most common digit has about 3× as many training images as the rarest), unlike CIFAR, which is perfectly balanced. Accuracy alone can hide this, so SVHN results should also report per-class or balanced accuracy, and the train/validation split must be stratified.

**Sources:**
- SVHN came from the official Stanford server (`ufldl.stanford.edu/housenumbers`). The 531,131-image "extra" split was deliberately not used.
- CIFAR-10 and CIFAR-100 came from Hugging Face copies: `datasets/MIT-OL-AI-D/cifar-10-python` and `datasets/nakroy/cifar100-python`. The official Toronto server (`cs.toronto.edu/~kriz`) sends only about 30-60 KB/s, roughly an hour per file. The copies were accepted only because their MD5 equals the official checksum (`c58f3010…` for CIFAR-10, `eb9058c3…` for CIFAR-100), so they are byte-for-byte the official files; only the server differs.

**Every attempt, including the failed ones:**

| # | Launched (UTC) | How | Outcome | Cause |
|---|---|---|---|---|
| 1 | 16:59 | `modal run`, one function, torchvision's own downloader | **Cancelled** after 16 min, with CIFAR-10 31% done | Laptop went into Modern Standby at 23:14 local time and Windows turned off Wi-Fi at 23:14:41. Modal cancelled the job 79 s later (17:16:00 UTC) because the laptop client had disappeared. |
| 2 | 17:18 | `modal run --detach`, three datasets in parallel with `.map`, curl with resume | SVHN passed; **CIFAR cancelled** | A laptop-side error (`DeserializationError`): the result contained a PyTorch version object, which cannot be read without PyTorch on the laptop. The crash stopped the app and cancelled the CIFAR downloads. Fixed with `str(...)`. |
| 3 | 17:22 | Same as 2 | SVHN passed again (reused files); **CIFAR cancelled** | Laptop sleep again: Wi-Fi off at 23:23:24, cancellation 100 s later (17:25:04 UTC). Attempts 2 and 3 briefly overlapped, so both may have written the CIFAR partial files. |
| 4 | 17:35 | **`modal deploy` + `.spawn()`** (job owned by Modal, not the laptop); the partial CIFAR files were deleted first | Ran fine with the laptop disconnected; **cancelled by us** at 17:47 | Deliberately stopped to switch CIFAR to the faster Hugging Face copies. The partial files (42 MB each) were deleted. |
| 5 | 17:49 | Same as 4, CIFAR from Hugging Face | **All passed** in under a minute: CIFAR-10 170.5 MB in 0.3 min, CIFAR-100 169.0 MB in 0.1 min, SVHN files reused | n/a |

**Lesson (applies to all training runs):** a job started with `modal run`, even with `--detach`, is owned by the laptop. If the laptop sleeps (on battery after 3 minutes), Modal cancels the job. Long jobs are therefore installed with `modal deploy` and started with `.spawn()`, and their results are written to the Volume. The laptop can then sleep or be switched off.

**How to rerun the download:**
```
modal deploy experiments/download_datasets.py
python experiments/download_datasets.py launch cifar10 cifar100 svhn
python experiments/download_datasets.py status
python experiments/download_datasets.py collect
```

**Next:** Phase 2b, the train/validation split. This is stratified, with normalisation statistics computed from the training part only, and the split indices are saved with a fixed seed.

---

## 10. Working rules (from the master prompt)
- Work step by step; explain before implementing.
- Never invent results; inspect actual outputs.
- Fixed, preselected seeds; never chosen by looking at the test set.
- Validation set for model selection; test set only for final evaluation.
- Keep the paper reproduction separate from the extended experiments.
- Report every run, including failed ones, with documented reasons.
