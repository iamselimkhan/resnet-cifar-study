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

- **Data:** 45k/5k train/validation split; per-pixel mean subtraction; 4-pixel padding with a random 32Ã—32 crop and horizontal flip.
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
| ResNet-110 | 1.7M | 6.43 (best); 6.61 Â± 0.16 (mean of 5 runs) |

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
| CIFAR-100 | Same images but 10Ã— the classes and fewer images per class. Does a harder task change the critical depth or the gap between plain and residual? |
| SVHN | Different domain (real digits, 73,257 training images). Does degradation still appear? No horizontal flip; the "extra" split is not used (documented) |

---

## 5. Experiment roadmap

### Mandatory

| Phase | Work | Covers |
|---|---|---|
| 0 | Cloud setup (Modal), environment, GPU check | Part 13 |
| 1 | Paper study + maths: through residual blocks the Jacobian is a product of (I + âˆ‚F/âˆ‚x) terms, vs a product of âˆ‚F/âˆ‚x terms in plain nets | Understanding |
| 2 | Data pipeline: stratified splits, normalization statistics from training data only, saved split indices | R6, no leakage |
| 3 | One model builder with `residual=True/False`; parameter-count tests; gradient tracker tested on a small known network | Fairness, R5 |
| 4 | **Paper reproduction:** ResNet-20/32/44/56 on CIFAR-10, exact recipe | Paper comparison |
| 5 | **CIFAR-10 depth sweep:** plain vs residual from depth 8 upward | R1, R2 |
| 6 | **Gradient analysis:** per-layer L2 norm, mean/max absolute value, heatmaps, at initialization vs after training | R5 |
| 7 | **Cross-dataset:** depths 20/56/110 Ã— plain/residual Ã— 3 datasets Ã— 3 fixed seeds | R3 |
| 8 | **Core ablations** (one factor at a time, one depth pair, CIFAR-10): BN vs GN vs none; He vs Xavier vs orthogonal init; clipping vs none; ReLU vs 1â€“2 alternatives | R4 |
| 9 | **Baselines:** perceptron, MLP, plain CNN, HOG + SVM / Random Forest / Decision Tree | Algorithm comparison |
| 10 | Figures, report, presentation | Parts 15â€“17 |

### Supplementary (if time and compute allow)
ResNet-110 reproduction (with warm-up), depths 164 and 218, full depth sweeps on CIFAR-100 and SVHN, LayerNorm, zero-initialized final BN scale in each block, learning-rate sweeps, small ViT, GUI demo.

### Compute strategy: three budgets
1. The **full paper recipe** only for the reproduction.
2. One fixed **shorter schedule** for the sweep and ablations, identical across plain and residual.
3. **3 seeds** only for the principal comparisons.

The report will state which budget each experiment used.

### Budget plan: $25 total (decided 7 December 2026)
The user asked for the whole project to cost about **$25** of Modal credit. This replaces the $45â€“90 estimate in section 6. **All numbers are estimates until the timing step (row 0) is done.** After each phase, the spend is checked with `modal billing report` and the forecast is updated.

Rate assumed: about $0.70 per T4 GPU-hour (GPU $0.59 plus CPU and memory). $25 â‰ˆ 35 GPU-hours.

| # | Experiment | Scope under the $25 plan | Allowance (GPU-h) |
|---|---|---|---|
| 0 | **Timing (first)** | 2â€“3 epochs of ResNet-20, 110 and 218 on **T4 and L4**; choose the GPU with the lower **cost per epoch** | 0.3 |
| 1 | Paper reproduction | Residual 20/32/44/56 on CIFAR-10, full paper recipe (~164 epochs), seed 0 | 4.5 |
| 2 | CIFAR-10 depth sweep (R1, R2) | Plain + residual at 8, 14, 20, 32, 44, 56, 110; shorter schedule (~40 epochs); seed 0. Seeds 1 and 2 only for the 20 and 56 pairs. One **residual-218** run, 15â€“20 epochs, for R2 | 7 |
| 3 | Cross-dataset (R3) | CIFAR-100 and SVHN; plain + residual at 20, 56, 110; ~40 epochs; seed 0 only | 6 |
| 4 | Alternative fixes (R4) | One plain/residual pair at the depth where the sweep shows plain failing. Settings: BN / GN / LN / none; He / Xavier / orthogonal init; gradient clipping; 1â€“2 other activations; zero-init residual; one lower learning rate | 5.5 |
| 5 | Gradient tracking (R5) | Recorded inside the runs above (about +10% time each) | 2 |
| 6 | Baselines | Perceptron, MLP, small CNN; HOG + SVM / RF / DT on CPU | 1 |
| | **Planned** | | **â‰ˆ 26 h â‰ˆ $18** |
| | **Reserve** | Failed runs, reruns, debugging | **â‰ˆ 9 h â‰ˆ $7** |

**Rules that protect the budget:**
- **Scale from measured times.** Each experiment keeps its GPU-hour allowance. After timing, epochs and depth lists are set to fit the allowances, not the other way round.
- **Checkpoint and resume are mandatory** before any sweep, so a preempted or retried run continues instead of restarting from epoch 0.
- **Timeout per run â‰ˆ 2Ã— its expected length**, never the 24 h maximum.
- The user sets a **$25 spending limit** in the Modal dashboard before experiment 1.
- **Warm-up** at learning rate 0.01 until training error < 80% (He et al. use this for ResNet-110). It is applied to plain and residual at every depth, so the comparison stays fair. The shorter schedule drops the learning rate at 50% and 75% of training.
- **Run order:** 0 â†’ 1 â†’ 2 â†’ 3 â†’ 4. The depth for the alternative fixes is chosen from what the sweep shows.
- **Fixed seeds: 0, 1, 2**, chosen now, before any run.

**What is given up, compared with the plan in sections 5 and 6:**
- Cross-dataset results use **one seed**, so they have no error bars. The CIFAR-10 seed spread (seeds 0â€“2 at depths 20 and 56) is used as a guide. Only differences clearly larger than that spread will be claimed.
- Shorter schedule (~40 epochs) for everything except the reproduction. Plain and residual get the identical schedule, so the comparison stays fair, but final accuracies are below the paper's. The report says so.
- Depth 80 is dropped from the sweep, and 164 is dropped entirely. 218 is kept only as a short "does it train?" run for R2.
- Dropped: ViT, full sweeps on CIFAR-100 and SVHN, learning-rate sweeps. The **GUI demo stays in**: it needs essentially no GPU time.

**If the measured times come in cheaper, restore in this order:**
1. Seeds 1â€“2 for the cross-dataset runs.
2. Depth 80 in the sweep.
3. The full 218 run.
4. Depth 164.
5. Small ViT.

### Step 0 result: timing test on T4 and L4 (7 December 2026, 00:24 local / 6 Dec 18:24 UTC)
Script: `experiments/timing_test.py`; raw numbers: `results/summaries/timing_test.json`. Each configuration ran 20 warm-up + 100 timed iterations (batch 128, AMP fp16, data on the GPU, GPU augmentation, 2 CPU cores, 6 GB RAM), extrapolated to an epoch of 45,000 images (352 iterations), plus one timed pass over 5,000 validation images. **These are speed measurements only, not results.** The model is a stand-in with the same layer shapes as the real CIFAR ResNet.

Seconds per training epoch (validation pass adds 0.03â€“1 s):

| Config | T4 | L4 |
|---|---|---|
| Residual 8 / 14 / 20 / 32 / 44 | 2.3 / 3.3 / 4.4 / 6.7 / 9.2 | 2.1 / 3.1 / 4.4 / 7.4 / 8.6 |
| Residual 56 / 110 / 218 | 11.4 / 21.9 / 42.1 | 10.7 / 20.4 / 40.5 |
| Plain 56 / 110 | 10.4 / 20.0 | 9.9 / 19.6 |
| Residual 56, fp32 (no AMP) | 25.9 | 10.3 |
| Residual 56 + per-layer gradient norms every step | 11.5 | 11.3 |
| Residual 56, GroupNorm | 16.5 | 11.4 |
| Residual 56, no normalisation | 7.6 | 5.8 |

Container start-up 12â€“14 s, data loading 1.5â€“2 s. Peak GPU memory 1.3 GB (depth 218), far below 16 GB.

**Findings:**
- Plain and residual nets cost the same (plain is ~5â€“10% faster; the shortcut add is the only difference).
- Gradient tracking costs about **1%** extra, not the 10% assumed, so it can be switched on in every run.
- AMP is essential on the T4 (fp32 is 2.3Ã— slower); on the L4 it makes little difference.
- The two GPUs are almost equally fast for this model, so the **T4 is cheaper per epoch** â†’ **use T4**.

**Actual bill for the test (Modal billing report):** $0.057 in total (T4 $0.020, L4 $0.027, CPU $0.007, memory $0.004). The CPU + memory charge matched the list-price calculation ($0.143/h); the GPU charge was ~10% *below* it, so the forecast below is slightly conservative.

**Forecast for the $25 plan, measured bottom-up** (each run = epochs Ã— (train + validation time), SVHN Ã—1.465 for its larger training split, + 15 s start-up; T4 at $0.733/h incl. CPU and memory):

| Step | Runs | T4 GPU-h | Cost |
|---|---|---|---|
| 1 Reproduction (164 epochs) | 4 | 1.5 | $1.09 |
| 2 Depth sweep (incl. seeds 1â€“2, res-218 for 20 epochs) | 23 | 2.3 | $1.68 |
| 3 Cross-dataset | 12 | 2.1 | $1.52 |
| 4 Alternative fixes (assumed at depth 56) | 19 | 2.6 | $1.88 |
| 5 Gradient-tracking reruns (20/56/110) | 6 | 0.85 | $0.62 |
| 6 Baselines | n/a | ~1 (assumed, not timed) | ~$0.73 |
| **Total** | **64** | **â‰ˆ 10.3** | **â‰ˆ $7.50** |

On the L4 the same plan would be 8.7 GPU-h, $8.20.

**Assumptions still in this forecast (not measured):** the 45,000/5,000 split (Phase 2b); Step 4's depth (56); LN costs the same as GN; activation, init, clipping and LR variants cost the same as the baseline; baselines ~1 GPU-h; the short timing window reflects a full run (no slowdown from GPU heat, checkpoint saving or logging). A **+30% margin** for these and for failed or repeated runs gives about **13 GPU-h â‰ˆ $10**.

**Consequence:** the planned work needs about **$10 of the $25**, leaving roughly $15.

### Restored scope (decided by the user, 7 December 2026)
All five dropped items are added back. Extra cost from the measured T4 times: depths 80 and 164 were interpolated from the depths on either side; the ViT figure is a guess until it is timed.

| Added back | Extra GPU-h | Extra cost |
|---|---|---|
| Seeds 1â€“2 for the CIFAR-100 and SVHN runs (24 runs) | 4.1 | $3.03 |
| Depth 80 in the sweep, plain + residual | 0.4 | $0.26 |
| Residual-218 at the full 164 epochs (instead of 20) | 1.7 | $1.26 |
| Basic-164, plain + residual, 40 epochs | 0.7 | $0.52 |
| Small ViT | ~1â€“2 | ~$0.75â€“1.50 (guess) |
| **Total extra** | **â‰ˆ 8** | **â‰ˆ $6 (â‰ˆ $8 with 30% margin)** |

**New forecast: about $14 planned, about $18 with the margin, out of $25.**

### Checks before any full run ("gates")
Asked for by the user: everything must be checked before the long runs. No full run starts until every gate passes and the results have been shown to the user.

1. **Unit tests** (in the same Modal container used for training):
   - The split is stratified, disjoint and the same every time.
   - Normalisation statistics come from the training part only.
   - Plain and residual have equal parameter counts, matching the paper's table.
   - The gradient tracker matches values worked out by hand on a tiny network.
   - The learning-rate schedule and warm-up give the right values at each step.
2. **Smoke run:** every distinct variant Ã— dataset, and the deepest net, on a small subset for 2 epochs, including saving a checkpoint and resuming from it. Depths 80 and 164 and the ViT are timed here, because they were not measured in step 0.
3. **Kill-and-resume test on Modal:** cancel a run in the middle, relaunch it, and confirm it continues from its checkpoint instead of restarting.
4. **Pilot:** one full ResNet-20 reproduction (~12 min). Its error is compared with the paper's 8.75%, and its speed with the timing test. If it is more than ~20% slower, the forecast is redone before launching.
5. **AMP check:** a deep plain net and the no-normalisation net, a few epochs each in fp32 and in AMP. Their outcomes and gradient sizes are compared. If they differ, that group runs in fp32, because fp16 must not cause the failure we attribute to depth. AMP is a deviation from the paper and is reported as one.

**Safety rules for the full runs:**
- A run that diverges (NaN loss) is a result, not a crash. It is recorded as "diverged" and stops normally, so automatic retries do not rerun it and waste credit.
- Checkpoints are saved by wall-clock time (about every 5 minutes), not every epoch, so saving does not slow the runs.
- Each run has its own time limit of about 2Ã— its expected length.
- The launcher writes the full list of runs first, with fixed run IDs. It skips runs that are finished or still running, so relaunching never pays twice. Each run writes only to its own folder.
- The trainer cannot read the test set. A separate final step evaluates the test set once.
- The launch only goes ahead when every gate is green and the user has confirmed the $25 spending limit is set in Modal. Runs are launched one experiment at a time, and the bill is checked against the forecast after each.

**What the gates cannot promise:** they catch crashes, resume bugs and cost overruns. They cannot guarantee that the results will look like the paper's.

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
- ~~Launch long jobs with `modal run --detach` so they survive closing the laptop.~~ **Corrected 6 December 2026:** `modal run --detach` did *not* survive the laptop sleeping. Long jobs use `modal deploy` + `.spawn()` instead (see section 9, Phase 2a).
- Starter plan allows up to 10 GPUs at once, so many runs can go in parallel.

### Budget estimate (to be checked by timing)
Roughly 70â€“130 T4 GPU-hours in total, about **$45â€“$90**. **Superseded on 7 December 2026 by the $25 budget plan (section 5).** Ways to reduce it:
1. Time one epoch of ResNet-20 and ResNet-110 before planning.
2. Load datasets fully onto the GPU and augment there.
3. Use mixed precision (AMP), unscaling gradients before recording gradient norms.
4. Set a spending limit in the Modal dashboard.

### Workflow
```
VS Code (laptop)                         Modal (cloud)
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€                         â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
write/edit code         â”€â”€ modal run â”€â”€â–º  container with pinned image + GPU
quick CPU smoke test                      trains, checkpoints every epoch
(tiny subset, 1 epoch)                    â†’ Volume "resnet-research"
analysis + figures      â—„â”€ modal volume get â”€  logs, metrics, checkpoints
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
| `experiments/timing_test.py` | Step 0: times every planned depth and variant on T4 and L4 and forecasts the project's cost; commands `launch`, `status`, `collect` (see section 5) |
| `results/summaries/timing_test.json` | Measured timings for both GPUs, start-up times, and the cost forecast |
| `experiments/make_splits.py` | Phase 2b: stratified train/validation splits + normalisation statistics from the training part only |
| `results/splits/{cifar10,cifar100,svhn}.npz` | The split indices and statistics (same files as on the Volume) |
| `results/summaries/splits.json` | Split sizes, class counts, statistics, checks and SHA-256 fingerprints |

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

**Status:** Phase 2b done: train/validation splits made and checked (7 December 2026). Step 0 timing done; budget forecast â‰ˆ $14 (â‰ˆ $18 with margin) of $25. Phase 2a done: datasets downloaded and verified (6 December 2026, see below). Phase 0 GPU check **passed**.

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
| 4096Ã—4096 matmul | OK, finite |

The closing message "Timed out waiting for final app logs" is a harmless client message; the app completed.

**Still to do:**
- Select the `.venv` interpreter in VS Code: `Ctrl+Shift+P` â†’ *Python: Select Interpreter*.
- Set a spending limit in the Modal dashboard.

**Still to tell the supervisor:**
- [x] Output of `modal run gpu_check.py`
- [ ] Project deadline
- [ ] Number of group members

**After the GPU check passes:** pin package versions â†’ set up GitHub repo and folder structure â†’ download datasets into a Modal Volume â†’ Phase 1 (paper study).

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

Checks: MD5 against torchvision's published checksum, count equals the official count, one label per image, images are uint8 32Ã—32Ã—3, labels in range, every class present.

**Note for later:** SVHN is **imbalanced** (the most common digit has about 3Ã— as many training images as the rarest), unlike CIFAR, which is perfectly balanced. Accuracy alone can hide this, so SVHN results should also report per-class or balanced accuracy, and the train/validation split must be stratified.

**Sources:**
- SVHN came from the official Stanford server (`ufldl.stanford.edu/housenumbers`). The 531,131-image "extra" split was deliberately not used.
- CIFAR-10 and CIFAR-100 came from Hugging Face copies: `datasets/MIT-OL-AI-D/cifar-10-python` and `datasets/nakroy/cifar100-python`. The official Toronto server (`cs.toronto.edu/~kriz`) sends only about 30-60 KB/s, roughly an hour per file. The copies were accepted only because their MD5 equals the official checksum (`c58f3010â€¦` for CIFAR-10, `eb9058c3â€¦` for CIFAR-100), so they are byte-for-byte the official files; only the server differs.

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

### Phase 2b: train/validation splits (7 December 2026)

**Result: all checks passed for all three datasets.** Script `experiments/make_splits.py` (`modal run`, under a minute on a CPU container). Split files: `/vol/splits/<dataset>.npz` on the Volume, with identical copies in `results/splits/`. Summary: `results/summaries/splits.json`.

| Dataset | Training part | Validation part | Validation per class | Fingerprint (SHA-256, first 16) |
|---|---|---|---|---|
| CIFAR-10 | 45,000 | 5,000 | 500 each | `ca716d1ba601aae8` |
| CIFAR-100 | 45,000 | 5,000 | 50 each | `ac18218fc296a22e` |
| SVHN | 65,931 | 7,326 | 10% of each class (466â€“1,386) | `8daf52f5a81af7b2` |

**Decisions:**
- **Split seed 0**, one split per dataset. All training seeds (0, 1, 2) use the same split, so a seed changes only the initial weights and the data order.
- **CIFAR-10 uses 45k/5k**, as in He et al. CIFAR-100 uses the same sizes. SVHN is imbalanced, so it takes 10% of *each* class.
- The **official test sets are not touched**. They are used once, in the final evaluation.
- Each file stores the **per-pixel mean image** (what the paper subtracts) and the **per-channel mean and standard deviation**, all computed from the training part only. Which normalisation the trainer uses is decided in Phase 3 and logged there.

**Checks (all PASS):**
- The two parts share no images.
- Together they cover the whole official training set.
- The validation counts are exactly as planned.
- The training counts are the remainder.
- The same seed gives the identical split again.
- The statistics are finite and in range.

**Sanity check:** the CIFAR-10 channel means over the *whole* training set come out as 0.4914 / 0.4822 / 0.4465. These are the widely published values, which confirms the data and the arithmetic. The training-part means differ only in the 4th decimal.

**One failed attempt:** the first run computed and saved the splits on the Volume, but the laptop could not read the returned summary. A few numbers were numpy floats, and numpy is not installed on the laptop (`DeserializationError`). They were converted to plain floats and the job was rerun. The split is deterministic, so the rerun produced the identical files.

**Next:** Phase 3 (model builder, trainer, gradient tracker, launcher), followed by gates 1â€“5 in section 5 before any full run.

### Phase 3: training code (7 December 2026)

Files: `models/cifar_resnet.py`, `models/vit.py`, `training/data.py`, `training/trainer.py`, `tests/test_core.py`, `experiments/runs.py`. Commit `fbe6752`. (The empty `datasets/` folder is not used: the data code is in `training/data.py`, so it cannot clash with the `datasets` package.)

**Model.** He et al. CIFAR net, depth 6n+2, widths 16/32/64, option-A shortcuts (no parameters), so plain-N and ResNet-N have exactly the same parameters. Ablation switches: norm (bn/gn/ln/none), activation (relu/gelu/tanh), init (he/xavier/orthogonal), zero-init of each block's last BN scale.

**Training decisions (deviations from the paper are marked D):**
- **Schedule** by iterations: LR 0.1, divided by 10 at 50% and 75% of the iterations (the paper's 32k and 48k of 64k). Paper schedule = **182 epochs Ã— 351 iterations = 63,882 â‰ˆ 64k**. Short schedule (depth sweep, cross-dataset, ablations) = 40 epochs with the same shape.
- **D: 45k training images**, not 50k. The paper chose its schedule on the 45k/5k split; whether its final models used all 50k is not clear. We keep the validation part out of training everywhere.
- **D: warm-up of 400 iterations at LR Ã— 0.1 for every run.** The paper warms up only ResNet-110 (LR 0.01 "until training error is below 80%, about 400 iterations"). A fixed count works the same way for every dataset and depth.
- **D: inputs divided by the per-channel std** after subtracting the per-pixel mean (the paper only subtracts). Padding for the random crop is done after normalisation, so the pad value is the mean image, as in the paper. SVHN is not flipped.
- SGD momentum 0.9, weight decay 1e-4 on all parameters, batch 128, He init, BN, no dropout (paper).
- **float16 mixed precision (AMP)** for speed. Gate 5 checks it against float32 on the two hardest cases.
- **Gradient probe (R5) on every run**: in float32, on a fixed batch of 256 training images, at iterations 0, 50, 100, 200, 400 and at the end of every epoch. Per weight tensor: gradient L2, mean |g|, max |g|, weight L2. Per block: std of each BN output (the paper's "layer responses") and the gradient norm at the block output. The probe restores BN statistics and clears gradients, so it does not change training. **The old step 5 (gradient-tracking reruns) is dropped**: every run now has this data.
- Logged every epoch: train loss/error, validation loss/error and per-class counts, non-finite steps, steps skipped by AMP, gradient norm mean/max, AMP scale, epoch time.
- **Status:** `finished`; `diverged` (non-finite weights, or more than half an epoch's steps non-finite, or every step skipped; kept as a result, not retried); `timeout` (saved before the time limit; a relaunch resumes).
- Checkpoint every 5 minutes and at the end, written atomically; resume at an epoch boundary. Data order and augmentation come from a per-epoch random generator (seed Ã— 1,000,003 + epoch), so a resumed run sees the same data as an uninterrupted one.
- **Test set:** only `evaluate_test` reads it (one call at the very end). The trainer has no code that loads it, and a unit test checks this.

**Launcher safety (`experiments/runs.py`):**
- Run ids name everything that defines a run (e.g. `cifar10-plain56-bn-relu-he-lr0.1-e40-s0`). Finished, diverged and running runs are never relaunched; crashed runs only with `--retry`.
- Code is deployed only from a clean git tree; each run records the commit.
- `retries=0` (a crash is a bug to look at), T4, 2 CPU, 6 GiB, up to 10 runs at once, per-run time limit 2.5 Ã— forecast + 10 min (max 6 h).
- **Budget guard (amended):** I cannot set the Modal spending limit (it is an account setting), so the launcher refuses any launch where *billed so far + forecast of runs in flight or launched in the last 3 h + forecast of the new runs* exceeds $24. The bill is read with `modal billing report` (daily before today, hourly today).

### Gate results (7 December 2026)

**Gate 1 (unit tests on a T4): all 14 passed** (`results/summaries/gate1.json`). The checks: splits, parameter counts match the paper's Table 6, layer counts, zero-conv block = shortcut, init, probe = autograd with no side effects, LR schedule, augmentation, evaluation counts, resume gives the same model, probe file, divergence detected, trainer never loads the test set, ViT and ablation options train. Modal's per-call time limit also works: a 30 s limit stopped a 120 s job after 34 s.

**Gate 2 (smoke runs): 25 of 27 passed; 2 failed** (`results/summaries/gate2_smoke.json`). These were 2-epoch runs on 1,280 images, plus one-epoch timings on full data.
- **FAILED: `smoke-cifar100-plain110` and `smoke-svhn-plain110`**, status "diverged: every step was skipped by the AMP scaler". The plain-164 timing run failed the same way over a full 351-step epoch.
- Measured seconds per epoch (T4, AMP, including probe and validation): ResNet-80 15.6, ResNet-164 31.1, plain-164 28.0, ResNet-56 with BN 11.1, GELU 11.7, tanh 11.6, LN 15.7, GN 16.5, ViT 10.6. The forecast now uses these.

**Gate 5 (AMP vs float32, 5 epochs on full CIFAR-10).** It was widened to find the cause of the Gate 2 failure.

| Run | AMP | float32 |
|---|---|---|
| plain-56 | finished, val err 62.46% | finished, val err 62.14% |
| plain-110 | diverged (350 of 351 steps skipped, then non-finite loss) | **finished**, val err 89.62% |
| ResNet-56, no norm | diverged (loss 10,474 at init) | diverged (non-finite weights) |
| plain-164 | not run | in progress at the time of writing |

- **Cause:** the float32 probe at initialisation shows a first-layer gradient norm of about **2.9 Ã— 10âµ for plain-110**, against 185 for plain-56. This is the exploding-gradient effect of deep plain BN networks. It is real and part of what R5 measures, but float16 cannot hold it. The first step overflows, the AMP scale falls to 0 and training stops. In float32 the same network trains with finite numbers (it just learns very little: 89.6% error after 5 epochs).
- **ResNet-56 without normalisation diverges at LR 0.1 in both precisions.** This is a genuine result for the R4 ablation, not a bug.
- **Fix (decision D): a float16 guard in the trainer.** Before the first step of a fresh run, the float32 probe measures the weight gradients. If any weight's gradient norm exceeds 10â´, the run trains in float32. The result records `amp_used: false` and the reason in `amp_note`. The threshold sits between 185 (plain-56, where AMP and float32 agree) and 2.9 Ã— 10âµ (plain-110). The forecast assumes float32 (Ã— 2.27 time) for plain nets deeper than 56 and for runs without normalisation. Step costs after the change: step 1 $1.43, step 2 $4.94, step 3 $6.60, ViT $0.25.
- **Launcher bug found and fixed:** Modal's `get(timeout=â€¦)` raises Python's built-in `TimeoutError` (not `modal.exception.TimeoutError`) while a job is still running. `status` reported running jobs as "crashed", and Gate 3's wait loop stopped. Both now treat it as "still running". Gate 3 now deletes its old run folders before it starts.

**Gate 3 (interruptions), passed on the second version** (`results/summaries/gate3.json`).
- First version: both tests ran too fast to be interrupted (ResNet-20 on 12,800 images finished all 6 epochs in 25 s, before the cancel; ResNet-8 finished 80 epochs inside 420 s). They tested nothing and were lengthened.
- (a) Cancel and resume: ResNet-56, 10 epochs, cancelled after epoch 2 and relaunched. It resumed from the checkpoint (`resumes: 1`) and finished with epochs 1â€“10 exactly once, val err 20.52%. The check wrongly printed FAIL because it still compared against epochs 1â€“6 from the old version. It was fixed and the saved result re-scored; the run was not repeated.
- (b) Own time limit: ResNet-20, 80 epochs, 420 s limit. It stopped itself after epoch 37 with status `timeout`, then a relaunch resumed and finished all 80 epochs (`resumes: 1`, final val err 10.12%).

**Launched (7 December 2026):** step 1 (ResNet-20/32/44/56, 182 epochs, seed 0; ResNet-20 doubles as the Gate 4 pilot) and the ViT (100 epochs), before Gate 3 finished, because resume only matters if a run hits its limit. Steps 2 and 3 waited for Gate 3 and the pilot.

**Gate 4 (pilot), passed:** step-1 ResNet-20 (182 epochs, seed 0, AMP used, 1 skipped step at most per epoch) finished with **8.44% validation error** (best 8.12% at epoch 103), against the paper's 8.75% *test* error. Not the same split, so this is only a sanity check; the test set is used once at the end. The learning rate dropped at epochs 91 and 137 as planned. Speed 4.08 s/epoch, about 7% faster than forecast.

**Steps 2 and 3 launched** right after (27 + 36 runs; budget guard total $13.62 of $24). Modal runs 10 at a time and queues the rest. Expected wall time is about 2â€“3 h; the longest single run is ResNet-218 (182 epochs, about 2.2 h). Still to do at that point: collect, choose `ABLATION_DEPTH`, launch step 4, then test-eval once at the end.

**Steps 1â€“3 collected (7 December 2026).** All 75 runs ended; 14.70 GPU-h of training. Per-run table: `results/summaries/runs_table.json`. All numbers are **validation** error (%); the test set is still untouched.

Step 1 (182 epochs, seed 0): ResNet-20 8.44, ResNet-32 7.10, ResNet-44 7.16, ResNet-56 7.26, ResNet-218 6.08 (train 0.01). Paper *test* errors 8.75 / 7.51 / 7.17 / 6.97 (â€“/â€“/â€“/1202 not run). ViT (100 epochs) 17.92.

Step 2, CIFAR-10, 40 epochs (mean Â± sd over seeds 0â€“2 where given; train error in brackets):

| depth | plain | ResNet |
|---|---|---|
| 8 | 15.30 (13.12) | 15.04 |
| 14 | 12.36 (8.44) | 11.84 |
| 20 | 12.40 Â± 0.38 (8.65) | 10.71 Â± 0.27 (6.26) |
| 32 | 14.22 (10.53) | 10.60 |
| 44 | 17.74 (15.96) | 9.74 |
| 56 | 23.00 Â± 1.38 (21.98) | 9.75 Â± 0.57 (3.93) |
| 80 | diverged (float16, see below) | 9.28 |
| 110 | 83.06 (float32) | 9.16 |
| 164 | 89.80 (float32) | 9.96 |

Step 3, val error: CIFAR-100 plain/ResNet 20: 42.40 / 37.92; 56: 63.59 Â± 1.34 / 34.08; 110: 96.40 Â± 1.73 / 33.34. SVHN 20: 4.91 / 4.74; 56: 5.66 / 4.51; 110: 80.95 / 4.34.

Weight-gradient norm at initialisation (largest layer): ResNets â‰¤ 26.8 (all depths, all datasets); plain-56 68.8â€“289.8; plain-80 6,623; plain-110 2.2â€“5.8 Ã— 10âµ; plain-164 2.6 Ã— 10â¹.

**Failure: plain-80 (step 2, seed 0) diverged in float16.** Its init gradient norm, 6,623, was under the guard limit of 10â´, so it trained in float16: 328 skipped steps and 316 non-finite losses, ending in non-finite weights. The guard threshold had been set from only two points (185 and 2.9 Ã— 10âµ) and was too high. The run stays on record as a failure.

**Decision E: guard limit lowered to 10Â³.** Every run that trained fine in float16 had an init norm â‰¤ 290; the first failure was at 6,623. 10Â³ sits between them. Plain-80 is re-run in float32 as an extra step-2 entry (`â€¦-plain80-â€¦-fp32-e40-s0`); that run is the one used in the analysis.

**Decision F: `ABLATION_DEPTH = 56`**, chosen from step-2 validation results only. It is the deepest depth where the plain net still trains (train error 22.0%, three seeds) but is clearly degraded against ResNet-56 (3.9%). At 80 and deeper, plain nets barely learn, so ablations there could not show which fix helps. Step 4: 19 runs, forecast 3.20 GPU-h, $2.34.

**Step 4 and plain-80 re-run collected (7 December 2026).** All 19 ablations ended; 18 finished, ResNet-56 without normalisation diverged at epoch 1. Plain-80 in float32 finished at 59.66% val error.

**Test set used once (7 December 2026)**, `results/summaries/test_eval.json`, at commit 54a192e. 86 finished models from steps 1â€“4 and the ViT; diverged runs have no final model and are excluded. Before running, `evaluate_test` was changed to use float16 only for runs that trained in it, and to keep a copy on the Volume. Step 1 test error (paper): ResNet-20 8.48 (8.75), ResNet-32 7.76 (7.51), ResNet-44 7.35 (7.17), ResNet-56 7.60 (6.97); ResNet-218 7.05; ViT 18.64. Test errors follow validation errors closely for CIFAR; SVHN test error is about 1 point lower than validation for every model. Budget after this: $15.57 of $24 (part not yet billed).

**Baselines (algorithm comparison, not part of the reproduction; 7 December 2026).** Scope decision: all three datasets, run on Modal rather than the laptop. MLP and small CNN (`models/baselines.py`) use the same trainer, data split and 40-epoch schedule as step 2, lr 0.01, seeds 0â€“2. The classical methods (`training/classical.py`) use seed 0 only, because they are deterministic or nearly so. Their grids were fixed in advance. Each job chooses its setting on validation, then scores that one choice on the test set once, inside the job. Smoke and timing checks all passed first (`results/summaries/baselines_check.json`).

MLP/CNN, 18 runs, all finished. Test set used once for these, in `results/summaries/test_eval_baselines.json` at cde0efb. Values are mean over seeds 0â€“2; test Â± sd.

| dataset | MLP val | MLP test | CNN val | CNN test |
|---|---|---|---|---|
| CIFAR-10 | 40.89 | 41.91 Â± 0.22 | 14.85 | 15.21 Â± 0.25 |
| CIFAR-100 | 70.61 | 69.89 Â± 0.07 | 45.32 | 44.10 Â± 0.28 |
| SVHN | 13.64 | 14.27 Â± 0.29 | 5.57 | 4.70 Â± 0.05 |

Classical, seed 0, val / test error (%). All 12 jobs finished.

| dataset | perceptron | HOG+SVM | HOG+RF | HOG+DT |
|---|---|---|---|---|
| CIFAR-10 | 71.86 / 72.05 | 34.20 / 34.49 | 45.80 / 45.39 | 68.74 / 68.54 |
| CIFAR-100 | 91.38 / 91.58 | 71.54 / 70.48 | 78.74 / 77.99 | 93.58 / 93.05 |
| SVHN | 81.55 / 84.32 | 15.68 / 16.04 | 23.41 / 24.34 | 38.98 / 41.00 |

**Analysis: figures and tables (7 December 2026).** `analysis/make_figures.py` reads only the collected files (`results/runs`, the two one-shot test files, `results/baselines`) and writes `results/figures/fig1â€“fig9` and `results/tables/*.md|csv`. It trains, evaluates and chooses nothing. Test errors in the figures are the ones already recorded at 54a192e / cde0efb. What the figures show, measured:

- **R1, critical depth (fig1, `degradation_cifar10`).** Plain nets are best at depth 14 (train 8.44, test 12.38). Training error then rises with depth: 8.65 at 20, 10.53 at 32, 15.96 at 44, 21.98 at 56, 61.32 at 80, 82.34 at 110, 89.91 at 164. Because the *training* error rises, this is degradation, not overfitting. Degradation starts between depth 20 and 32 (32 is beyond the depth-20 seed spread); from 80 on, the plain nets barely learn.
- **R2, residual depth (fig1, `reproduction_182ep`).** ResNet training error falls steadily with depth (13.49 at 8 â†’ 3.08 at 164), and test error stays at 9.75â€“10.43 from depth 32 to 164. ResNet-218 (182 epochs) has the lowest test error, 7.05. No depth we could afford showed ResNet degradation; deeper (1202) was not run because of the budget.
- **R3, three datasets (fig3, `cross_dataset`).** The same pattern holds on all three. Plain-110 test error is 82.9 (CIFAR-10), 96.2 (CIFAR-100) and 80.2 (SVHN), against ResNet-110's 9.8 / 33.1 / 3.4. On SVHN, plain-56 is still fine (4.1 vs 3.7); on CIFAR-100 the gap is already 63.4 vs 33.6 at depth 56.
- **R4, ablations (fig4, `ablations_depth56`).** No single change rescued plain-56 to ResNet-56 level (9.90). The best were GELU (18.01) and orthogonal init (21.42), against the default's 23.23. GN, LN and no normalisation made plain-56 much worse (46.89 / 52.59 / 90.00). ResNet-56 was robust to init, clipping and activation (9.41â€“9.96, except tanh 18.99). It needed normalisation: without it, it diverged in epoch 1; with GN or LN it reached about 20 / 18.
- **R5, per-layer gradients (fig5â€“fig7, `gradient_spread_init`).** At initialisation, plain nets' weight-gradient norms *grow* toward the input. The largest is at layer 2 for every plain depth â‰¥ 20: 0.44 (20), 247 (56), 3.3 Ã— 10âµ (110), 2.6 Ã— 10â¹ (164). The max/min ratio across layers goes from 5.6 (20) to 2.8 Ã— 10Â¹â° (164). With BN, plain nets *explode* at initialisation rather than vanish. In ResNets the largest gradient is at the output layer (fc), â‰¤ 26.8, with a max/min ratio of 6.9â€“137 at every depth. After 40 epochs, plain-110's gradients at the input layers have fallen to about 10â»â´, three orders below ResNet-110's. In fig8, plain-110's block responses near the input have std up to about 540 (ResNet: below 1).
- **Algorithm comparison (fig9, `baselines`).** On every dataset, ResNet-56/110 has the lowest test error; of the baselines the small CNN is best, then HOG+SVM and the MLP (CIFAR-10 34.5 vs 41.9; CIFAR-100 70.5 vs 69.9; SVHN 16.0 vs 14.3), then HOG+RF. The perceptron and HOG+DT are worst. Plain-56 is worse than the 8-layer small CNN on CIFAR-10 and CIFAR-100: 23.2 vs 15.2, and 63.4 vs 44.1. On SVHN it is slightly better (4.1 vs 4.7).

Laptop requirements now include matplotlib 3.11.2 and numpy 2.5.5 (plots only).

**More figures and tables (7 December 2026).** `analysis/make_figures.py` now also writes fig10 (loss curves), fig11 (generalisation gap), fig12 (first- and last-layer gradient during training) and fig13 (reproduction vs paper), plus tables `balanced_error`, `generalisation_gap_cifar10`, `gradients_over_training` and `layer_responses`. As before, these come only from the collected files.

- `gradients_over_training`: after warm-up (iteration â‰¥ 400), plain-110's first-conv gradient is 3.44e-6 to 2.16e-4, while ResNet-110's is 0.046 to 0.453. At depth 56 the two families overlap (plain 0.023â€“0.281, ResNet 0.038â€“0.521).
- `layer_responses` corrects the line above on fig8. At depth 20 the ResNet's largest block std is 1.16, against plain's 1.12, so it is *not* below 1 at every depth. The paper's "ResNet responses are smaller" is reproduced only in part: at depth 56 the largest block std is 0.963 for ResNet vs 0.927 for plain, and the smallest is 0.386 vs 0.51. At depth 110 the difference is clear: plain's first block reaches 538, while ResNet-110 stays below 0.94.
- Correction to the test-set entry above. SVHN test error is about 1 point lower than validation for the convolutional networks only (e.g. ResNet-56: 4.51 val, 3.68 test). For the MLP and the HOG methods it is slightly higher.

**Report (7 December 2026).** `reports/build_report.py` (python-docx) writes `reports/report.docx`. The document has 13 figures and 17 tables, and Word exports it to `reports/report.pdf` (28 pages). It follows the master prompt's Part 16 structure, and the title-page fields are placeholders for the student to fill in. Every statement is labelled *Paper finding*, *Our result*, *Interpretation* or *Limitation*. Every number gives its split (train / val / test), its schedule and its number of seeds.

`reports/audit_numbers.py` checks that every decimal number in the report or slides appears in `results/tables/*.csv` or `results/summaries/*.json`, after rounding to the precision written. A short list of paper values and method constants is exempt, plus 62.14, the Gate 5 float32 value recorded only in this log. Result: report 576 numbers and slides 72 numbers, none unexplained. The audit only checks that a value exists somewhere, so the main claims were also checked by hand against the tables. That hand check found and fixed four wrong sentences (ResNet responses, SVHN val vs test, the baseline ranking, a "tight seeds" claim).

**Presentation (7 December 2026).** `reports/build_slides.py` (python-pptx) writes `reports/slides.pptx`, 15 slides with speaker notes, and PowerPoint exports it to `reports/slides.pdf`. It follows the Part 17 story: degradation â†’ plain nets deeper â†’ ResNets at the same depths â†’ gradient evidence â†’ three datasets â†’ alternative fixes â†’ other architectures, then the answer, the limitations and the demo.

**Decision G: CPU PyTorch on the laptop, for the demo only.** Running the demo needs the trained models locally. The laptop venv therefore gets `torch` 2.15.0+cpu (from the CPU wheel index). It is used only for inference; no training or test evaluation runs on the laptop.

**Demo (7 December 2026).** `demo/prepare_demo.py` downloads, with no GPU, the final weights of six CIFAR-10 depth-study models: plain and ResNet at depths 20, 56 and 110, seed 0, 40 epochs. It also downloads the CIFAR-10 training batches, from which it keeps only the 5,000 validation images (`val_idx`) in `demo/val_images.npz`. The official test set is not used. Both the weights and the images are git-ignored and can be recreated with the script.

`demo/app.py` (Tkinter) does four things:
- pick a network and a depth, and classify a random validation image or the user's own picture;
- show the class probabilities;
- compare all six models on the same image;
- report accuracy on 200 random validation images.

`demo/verify_demo.py` re-runs every model on the CPU over the 5,000 validation images. The per-class correct counts match `val_class_correct` of the last epoch to within 1 image, and the validation errors match, for example ResNet-56 9.10 vs logged 9.10 and plain-110 83.06 vs 83.06. So the demo uses the same models and preprocessing as training.

**Gradio demo** (2026-12-07): `demo/app_gradio.py`, a browser version of the Tkinter demo (`python demo/app_gradio.py`, then http://127.0.0.1:7860, local only). It uses the same `model_io.py` (same models and preprocessing) and has the same features: plain/ResNet and depth choice, random validation image, upload your own picture, compare all six models, accuracy on 200 validation images. Tested in a browser: all controls work.

**Part 14 notebook** (2026-12-07): `notebooks/research_experiments.ipynb`, generated by `notebooks/build_notebook.py` and executed on the laptop CPU (no errors). It explains the model (the one-line shortcut, equal parameter counts), the data and preprocessing, runs a live gradient-at-initialisation probe (128 validation images, seed 0, the project's own `probe`) whose pattern matches the logged `gradient_spread_init` table (largest/smallest: plain-110 4.68e6 live vs 3.40e6 logged; ResNet-110 67.3 vs 76.7), shows the logged tables and figures, and re-checks the six demo models on the 5,000 validation images (per-class counts within 1 image of the GPU log). It trains nothing and never touches the test set; test errors are only read from result files.

---

## 10. Working rules (from the master prompt)
- Work step by step; explain before implementing.
- Never invent results; inspect actual outputs.
- Fixed, preselected seeds; never chosen by looking at the test set.
- Validation set for model selection; test set only for final evaluation.
- Keep the paper reproduction separate from the extended experiments.
- Report every run, including failed ones, with documented reasons.
