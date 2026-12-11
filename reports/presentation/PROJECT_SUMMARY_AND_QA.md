# Project Summary and Question Bank: "Why Do Residual Networks Work?"

**Contents**
1. Short version: what we did, in a few sentences
2. Long version: what we did, in detail
3. The most important questions the teacher might ask, with answers
4. Questions slide by slide, with answers (slides 1–33)

All numbers come from our result tables (`results/tables/`) and the project log.

---

# Part 1: Short version

We studied **why residual networks (ResNets) work**, based on He et al. (2016).

- **Models and data:** we built plain convolutional networks and ResNets that are identical except for the "+ x" shortcut and have the same number of parameters. We trained them at depths from 8 to 218 layers on **three datasets: CIFAR-10, CIFAR-100 and SVHN**. In total, **86 deep models** were scored once on the test sets.
- **Reproduction:** we reproduced the paper's CIFAR-10 results to within 0.63 percentage points.
- **Degradation:** plain networks start to get worse between 20 and 32 layers, and fail completely by 110 layers on all three datasets. ResNets keep improving up to 164 layers.
- **Why:** by measuring the gradient of every layer, we found that in plain networks with Batch Normalisation the gradients do not vanish but **explode** towards the input, spreading over about ten orders of magnitude. ResNets keep every layer's gradient on a similar scale.
- **Alternatives:** 19 one-change experiments (normalisation, initialisation, activation, clipping, learning rate) found no alternative that brought plain-56 close to ResNet-56.
- **Comparisons:** we compared everything with 8 other methods: a perceptron, HOG features with an SVM, a random forest and a decision tree, an MLP, a small CNN and a Vision Transformer.
- **Cost:** the whole project ran on a cloud T4 GPU for about $15.6.

---

# Part 2: Long version

## 2.1 The question

He et al. (2016) showed that very deep plain networks have a **higher training error** than shallower ones. This is the **degradation problem**. They also showed that adding identity shortcuts (ResNets) removes it. The paper shows **that** shortcuts work but does not fully explain **why**. It argues that vanishing gradients are not the cause and leaves the real cause open.

Our teacher set six research questions:

| | Question |
|---|---|
| R1 | At what depth do plain networks start to fail? |
| R2 | How deep can ResNets go and still improve? |
| R3 | Do the results hold across datasets, and why or why not? |
| R4 | Can normalisation, initialisation, clipping or activation functions fix plain networks? |
| R5 | Track and visualise per-layer gradients during training. |
| R6 | Use three datasets: CIFAR-10, CIFAR-100 and SVHN. |

We also had to keep a faithful reproduction of the paper separate from our extensions, and compare with classical machine learning and other deep-learning models.

## 2.2 Datasets (3)

| Dataset | Content | Classes | Official train / test | Our train / validation |
|---|---|---|---|---|
| CIFAR-10 | 32×32 colour photos of objects | 10 | 50,000 / 10,000 | 45,000 / 5,000 |
| CIFAR-100 | same kind of photos, finer classes | 100 | 50,000 / 10,000 | 45,000 / 5,000 |
| SVHN | house-number digits from Street View | 10 | 73,257 / 26,032 | 65,931 / 7,326 |

How we prepared the data:
- Every file was checked with MD5 checksums and image counts.
- **Validation sets** were cut from the training sets. They are stratified (every class keeps its share) and fixed with seed 0 for every run. CIFAR uses 500 images per class for CIFAR-10 and 50 per class for CIFAR-100. SVHN uses 10% of each class.
- Normalisation statistics (per-channel mean image and standard deviation) come from the **training part only**.
- Augmentation is 4-pixel padding, a random 32×32 crop and a horizontal flip. SVHN is not flipped, because a flipped digit can change meaning. SVHN's 531k "extra" images were not used.
- **Every decision was made on validation data. The official test sets were used once, at the end**, for 86 finished models.

## 2.3 Models

**Main models: plain networks and ResNets.**
- **One builder:** `CifarResNet(depth, residual=True/False)`. Both families share the stem, layers, initialisation and training code. The only difference is the shortcut.
- **Architecture:** a 3×3 conv stem with 16 filters, then three stages of n blocks with 16, 32 and 64 filters at 32×32, 16×16 and 8×8. Each block has two 3×3 convs with BatchNorm and ReLU. The head is global average pooling and a fully connected layer. Depth = 6n + 2.
- **Depths trained:** 8, 14, 20, 32, 44, 56, 80, 110 and 164 for both families, plus **ResNet-218** (ResNet only). That is **10 depths**.
- **Option-A shortcuts:** identity, and when the size halves, subsample by 2 and zero-pad the new channels. These have no weights, so plain-N and ResNet-N have **exactly the same parameters**: 0.27M (depth 20), 0.85M (56) and 1.7M (110), matching the paper's table.

**Baselines (8 other methods)**

| Method | Details |
|---|---|
| Perceptron | Rosenblatt's rule (scikit-learn), one-vs-rest, on raw normalised pixels; number of epochs (≤ 50) chosen on validation |
| HOG + SVM | HOG features (9 orientations, 8×8 cells, 2×2 blocks, 324 numbers per image); RBF-kernel SVM, C chosen on validation |
| HOG + random forest | 300 trees; minimum leaf size chosen on validation |
| HOG + decision tree | one tree; maximum depth chosen on validation |
| MLP | 3072 → 1024 → 512 → classes, ReLU; 40 epochs, learning rate 0.01, 3 seeds |
| Small CNN | 6 conv + 2 linear layers, three stages of 32/64/128 filters with max-pooling, no shortcuts, no BatchNorm; 40 epochs, learning rate 0.01, 3 seeds |
| Vision Transformer (ViT) | 4×4 patches (64 tokens + class token), 6 transformer blocks, width 192, 3 heads; AdamW, learning rate 10⁻³, cosine schedule, 100 epochs; CIFAR-10 only |

So, counting the plain network and ResNet, we compared **9 kinds of model**. Altogether: 86 deep models scored on test, plus 18 MLP/small-CNN runs and 12 classical jobs (4 classical methods × 3 datasets).

## 2.4 Training

**The paper's recipe:**
- SGD, momentum 0.9, weight decay 10⁻⁴.
- Batch 128, learning rate 0.1, divided by 10 at 50% and 75% of training.
- He initialisation, BatchNorm, no dropout.
- A 400-iteration warm-up at learning rate 0.01, for every run.
- Mixed precision (float16) with an automatic float32 guard.

**Three budgets:**
1. **Full 182 epochs** (≈ 64k iterations, exactly the paper's schedule) for the reproduction: ResNet-20, 32, 44, 56 and 218.
2. **40 epochs**, the same schedule shape, for the depth sweep, the cross-dataset study and the ablations. It is identical for both families, so the comparison is fair.
3. **Three seeds (0, 1, 2)**, fixed in advance, for the main comparisons: depths 20 and 56 on CIFAR-10, and every cross-dataset run except CIFAR-10 at depth 110.

**Documented deviations from the paper:** 45k training images, warm-up for every run, inputs divided by the channel standard deviation, and float16.

## 2.5 The five experiments

| Step | Experiment | What it answers |
|---|---|---|
| 1 | Paper reproduction: ResNet-20/32/44/56 + ResNet-218, CIFAR-10, 182 epochs | Is our set-up faithful? |
| 2 | Depth sweep: plain + ResNet at 8 → 164 layers, CIFAR-10, 40 epochs | R1, R2, R5 |
| 3 | Cross-dataset: plain + ResNet at 20/56/110 on CIFAR-100 and SVHN, 3 seeds | R3, R6 |
| 4 | 19 one-factor ablations at depth 56 | R4 |
| 5 | Baselines on all 3 datasets, plus the ViT | algorithm comparison |

## 2.6 Gradient measurement (R5)

A **gradient probe** runs inside every training run. It probes densely in the first 400 iterations (iterations 0, 50, 100, 200 and 400), then once per epoch. It always uses the same 256 training images, in float32, and restores the BatchNorm statistics afterwards, so it does not affect training. It records:
- the **weight-gradient norm ‖∂L/∂W‖** of every conv and FC layer;
- the **activation-gradient norm ‖∂L/∂x‖** at every block output;
- the standard deviation of every BN output (the "layer responses").

A unit test checks the probe against PyTorch autograd. The activation gradients at initialisation were re-measured on CPU (`analysis/block_grad_init.py`) by rebuilding the same initial networks. The rebuilt weight gradients match the logged GPU runs (ResNets exactly, plain networks within 9%).

## 2.7 Infrastructure and safety

We wrote code on a laptop (VS Code) and ran jobs on **Modal** cloud GPUs (**NVIDIA T4**, chosen by measured cost per epoch). Jobs were deployed so they belong to the cloud. Checkpoints were written atomically every 5 minutes, so a run can resume.

**Five safety gates before any long run:**
1. 14/14 unit tests.
2. 25/27 smoke runs; the 2 failures exposed float16 overflow.
3. A kill-and-resume test.
4. A pilot ResNet-20 at 8.44% validation error, as a rough check.
5. AMP vs float32, which led to the guard.

**Cost:** 75 runs in steps 1–3 used **14.7 GPU-hours**. The whole project cost about **$15.6** of a self-imposed $24 cap.

## 2.8 Results

**Reproduction (CIFAR-10 test error, ours vs paper):**

| Network | Ours | Paper |
|---|---|---|
| ResNet-20 | 8.48 | 8.75 |
| ResNet-32 | 7.76 | 7.51 |
| ResNet-44 | 7.35 | 7.17 |
| ResNet-56 | 7.60 | 6.97 |

All are within 0.63 points. ResNet-218: 0.01% training error, 7.05% test error.

**R1 (plain degradation), CIFAR-10, 40 epochs.** Plain training error by depth:

| Depth | 8 | 14 | 20 | 32 | 44 | 56 | 80 | 110 | 164 |
|---|---|---|---|---|---|---|---|---|---|
| Train error (%) | 13.12 | 8.44 | 8.65 | 10.53 | 15.96 | 21.98 | 61.32 | 82.34 | 89.91 |

Chance is 90%. The rise begins **between the tested depths 20 and 32**: an observed transition, not a precise critical depth.

**R2 (ResNet depth).** Training error falls from 13.49% (depth 8) to 3.08% (depth 164). Test error flattens at about 10% from depth 32, because the train–test gap grows from 4.45 to 6.88 points.

**R5 (gradients):**
- At initialisation, plain weight gradients **explode towards the input**. The maximum is 247 at plain-56, 3.3×10⁵ at plain-110 and 2.6×10⁹ at plain-164; every ResNet stays ≤ 26.8.
- The spread (largest ÷ smallest) reaches 2.8×10¹⁰ for weight gradients and 9.7×10¹⁰ for activation gradients in plain-164. ResNets stay between 1.5× and 137×.
- During training, plain-110's first-layer weight gradient collapses to 3.4×10⁻⁶ – 2.2×10⁻⁴, about 1,000× below ResNet-110 (0.046–0.45).

**R3 (three datasets), test error at depths 20 / 56 / 110:**

| Dataset | Plain | ResNet |
|---|---|---|
| CIFAR-10 | 12.92 / 23.23 / 82.93 | 10.88 / 9.90 / 9.75 |
| CIFAR-100 | 41.48 / 63.43 / 96.21 | 37.59 / 33.60 / 33.07 |
| SVHN | 3.74 / 4.14 / 80.20 | 3.88 / 3.68 / 3.40 |

SVHN balanced error: plain-110 89.8%, ResNet-110 3.57%.

**R4 (alternatives), plain-56 test error.** The default is 23.23%. With one change each:

| Change | Plain-56 |
|---|---|
| GELU | 18.01 |
| Orthogonal init | 21.42 |
| Clipping | 29.25 |
| Xavier init | 31.69 |
| Learning rate 0.01 | 32.60 |
| tanh | 33.30 |
| GroupNorm | 46.89 |
| LayerNorm | 52.59 |
| No norm | 90.00 |

ResNet-56 stays at 9.4–10% for most changes. None of the alternatives matched ResNet-56's 9.90%.

**Baselines, CIFAR-10 test error:** perceptron 72.05, HOG+DT 68.54, HOG+RF 45.39, MLP 41.91, HOG+SVM 34.49, plain-56 23.23, small CNN 15.21, ResNet-56 9.90, ResNet-110 9.75, ViT 18.64.

## 2.9 Conclusion

**Depth is not the problem; a badly conditioned backward signal is.** In a deep plain network, the gradient is a product of many Jacobians. With BatchNorm, it grows by roughly 10–15% per layer towards the input, so after 100+ layers the layers' gradients differ by billions. Then no single learning rate can train all layers together, and the early layers effectively stop learning. The identity shortcut adds a direct path (I + Jacobian), which keeps every layer's gradient on a common scale.

Our evidence for this is correlational and strong. The activation gradients were measured at initialisation only.

---

# Part 3: The most important questions (likely from any slide)

**Q1. In one sentence, why do residual networks work?**
Because the identity shortcut keeps every layer's gradient on a similar scale. In a plain network the backward signal is a product of Jacobians, which becomes badly scaled with depth; in a ResNet each factor is (I + Jacobian), so there is always a direct path. All layers can then learn together with one learning rate.

**Q2. What is the degradation problem, and how is it different from overfitting?**
Degradation means a deeper plain network has **higher training error** than a shallower one. Overfitting means low training error but high test error. We saw training error itself rise: 8.65% at plain-20 against 21.98% at plain-56. So it is an optimisation problem, not overfitting.

**Q3. The paper says degradation is not caused by vanishing gradients. What did you find?**
We agree the gradients do not vanish at initialisation, but they are not healthy either. With BatchNorm, plain-net gradients **explode towards the input**, by up to 2.6×10⁹ in plain-164. Later in training, the first layers' gradients collapse. So we "refine" the paper: the cause is a badly scaled (ill-conditioned) gradient, in both directions.

**Q4. Why do gradients explode in a plain network with BatchNorm?**
At initialisation each BN + ReLU layer multiplies the backward gradient by a factor slightly larger than 1. Yang et al. (2019) proved this with mean-field theory. As a rough estimate from our data, plain-164's 2.6×10⁹ spread over about 160 layers is about ×1.15 per layer. Small factors multiplied many times give exponential growth.

**Q5. Why is exploding or uneven gradient a problem if BN keeps activations normal?**
SGD uses one learning rate for all layers. If the early layers' gradients are 10⁵ times larger than the late layers', no learning rate suits both. Either the early layers jump wildly or the late layers barely move. Training then settles into a poor solution, and the first layers' gradients collapse.

**Q6. How did you make sure the plain vs ResNet comparison is fair?**
- The same builder with one flag.
- The same layers, initialisation, data, augmentation, schedule and seeds.
- **Exactly the same number of parameters**, because option-A shortcuts have no weights.

So the only difference is "+ x".

**Q7. Why did you train for 40 epochs instead of the paper's 182?**
Budget: the full recipe for every experiment would cost several times our $25. We used the full 182 epochs for the reproduction, and a 40-epoch version of the same schedule elsewhere. It is identical for both families, so comparisons stay fair; only the absolute errors are higher than the paper's.

**Q8. How close is your reproduction, and why is it not identical?**
Within 0.63 points at every depth (e.g. ResNet-20: 8.48 vs 8.75). The differences come from one seed, 45k training images, warm-up on every run, std normalisation and float16. Our ResNet-56 alone varies by a 0.38 standard deviation between seeds.

**Q9. How reliable are your results? How many seeds?**
- Three seeds for the main comparisons: CIFAR-10 depths 20 and 56, and all cross-dataset runs except CIFAR-10 depth 110.
- One seed for the other depths, the reproduction and the ablations.

We report standard deviations, for example plain-56 ± 1.38 and ResNet-56 ± 0.38, and we avoid claims smaller than the seed noise.

**Q10. How did you protect the test set?**
All choices were made on a validation split cut from the training data. The trainer cannot load the test set (a unit test checks this). Each finished model was scored on the test set **once**, at the end, and a baseline refuses to be re-scored.

**Q11. How many datasets and models did you use?**
- **3 datasets:** CIFAR-10, CIFAR-100 and SVHN.
- **9 kinds of model:** plain CNN, ResNet, perceptron, HOG+SVM, HOG+random forest, HOG+decision tree, MLP, small CNN and Vision Transformer.
- **10 depths:** 8–164, plus ResNet-218.
- **86 deep models** scored on test, plus 18 MLP/small-CNN runs and 12 classical jobs.

**Q12. What is the difference between weight gradients and activation gradients?**
- The activation gradient ∂L/∂x is the gradient with respect to a layer's output. It is what the chain-rule formula is about.
- The weight gradient ∂L/∂W is what the optimiser uses. It combines ∂L/∂x with the layer's input.

They are related but not interchangeable, so we measured both. Both explode in plain networks.

**Q13. Can other techniques replace shortcuts?**
Not in our tests. At depth 56, the best alternative (GELU) brought plain-56 only from 23.23% to 18.01%, against ResNet-56's 9.90%. This was one setting and one seed each, so tuning might change individual results.

**Q14. Is your gradient evidence a proof of cause?**
No, it is correlational: the gradient pattern goes together with the failure at every depth and dataset. A causal test would change only the gradient scaling, for example with per-layer learning rates, and see whether plain networks recover. That is future work.

**Q15. What was your biggest technical challenge?**
float16 overflow. Plain-110's gradient (≈ 3×10⁵) overflowed float16 and killed runs. We added a guard that measures the first gradient in float32 and trains in float32 if it is too large. We confirmed plain-110 also fails in float32, so the failure is real. Our first threshold (10⁴) was too high and plain-80 diverged, so we lowered it to 10³ and re-ran.

**Q16. What would you do with more time or money?**
- Run the full 182-epoch recipe for every depth, with more seeds.
- Test depths between 20 and 32.
- Try ResNet-1202.
- Tune the ablations (especially lower learning rates without normalisation).
- Export activation gradients during training.
- Run a causal test with per-layer learning rates.

**Q17. What was the most surprising result?**
That plain-net gradients **explode** rather than vanish, and by ten orders of magnitude, even with BatchNorm. Also, plain-56 is worse than an 8-layer small CNN, so the extra depth actually hurt.

---

# Part 4: Questions slide by slide

## Slide 1: Cover

**Q: Which paper is the project based on?**
He, Zhang, Ren and Sun (2016), *Deep Residual Learning for Image Recognition*, CVPR. We reproduce its CIFAR-10 experiment and then investigate why shortcuts work.

**Q: What does the small diagram on the right show?**
A residual block: three conv + BN + ReLU layers with a "+ x" shortcut adding the input back. That shortcut is the only difference between our two model families.

## Slide 2: Work distribution

**Q: How did you divide the work?**
- **Khan Md Selim:** planning and budget, theory, cloud set-up, the model/trainer/gradient-probe code, the reproduction, the depth sweep, the gradient analysis and the presentation.
- **Ali Md Rahmat:** data and splits, tests and safety gates, the cross-dataset study, the ablations, the baselines, the figures and number audit, the report and the demo.

Each did 50%, and we reviewed each other's work.

**Q: How did you coordinate?**
Through one shared code base and project log. Every run is identified by an id that contains all its settings, so both of us could check any result.

## Slide 3: Roadmap

**Q: What does the colour key mean?**
Orange is always a plain network and blue is always a ResNet, on every chart.

## Slide 4: In theory, a deeper network should never be worse

**Q: Explain the construction argument.**
Copy a trained shallow network's layers into a deeper network and set every extra layer to the identity. The deeper network then computes exactly the same function. So the deeper network's best solution can never be worse, and if it trains worse, the optimiser failed to find a solution that exists.

**Q: Then why can't SGD simply find the identity layers?**
A plain block must produce the identity through convolutions, BatchNorm and ReLU, which is a hard target. Our gradient results show the backward signal in deep plain stacks is badly scaled, which makes such solutions hard to reach.

## Slide 5: In practice, deeper plain networks train worse

**Q: Where do 8.65% and 21.98% come from?**
Our own runs: CIFAR-10, 40 epochs, the mean of seeds 0, 1 and 2, measured as error on the 45,000 training images at the end of training.

**Q: How do you know it is not overfitting?**
Overfitting would show low training error. Here training error rises with depth: plain-56's training error (21.98%) is almost equal to its test error (23.23%).

**Q: How do you know it is not lack of capacity?**
Plain-56 has more parameters (0.85M) than plain-20 (0.27M) and can represent everything plain-20 can, by the construction argument.

## Slide 6: The residual idea

**Q: What does the residual block learn?**
The correction F(x) = H(x) − x instead of the full mapping H(x). If a block is not needed, its weights can go to zero and the block becomes the identity.

**Q: Does the shortcut add parameters or computation?**
No parameters (option A); only one element-wise addition per block.

**Q: What happens when the number of channels changes?**
At the start of stages 2 and 3, the image size halves and the channels double. The shortcut subsamples by 2 and pads the new channels with zeros (option A), so it still has no weights.

## Slide 7: Why the shortcut should help the backward signal

**Q: Explain the two formulas.**
- **Plain:** ∂L/∂x₀ = ∂L/∂x_L · ∏ ∂Fᵢ/∂x. This is a product of L Jacobians, so a typical factor a bit above or below 1 makes the gradient explode or vanish exponentially.
- **ResNet:** the product is ∏ (I + ∂Fᵢ/∂x). Expanding it gives a direct term ∂L/∂x_L that reaches every layer unchanged, plus many shorter paths (Veit et al., 2016).

**Q: What is a Jacobian here?**
The matrix of partial derivatives of a block's output with respect to its input: how much each output changes when each input changes.

**Q: How did you test this theory?**
With the gradient probe (slide 12), which records both weight gradients and activation gradients for every layer, and compares their spread across layers for plain networks and ResNets at every depth (slides 18–20).

## Slide 8: Six research questions

**Q: Which experiment answers which question?**
- R1 and R2: the depth sweep (slides 16–17).
- R5: the gradient probe (slides 18–20).
- R3 and R6: the cross-dataset study (slides 21–22).
- R4: the ablations (slides 23–24).
- The reproduction (slide 15) is kept separate from these extensions.

## Slide 9: Three datasets, one clean protocol

**Q: How did you create the validation set?**
A stratified split of each official training set with a fixed seed (0): 5,000 images for CIFAR-10 and CIFAR-100, and 10% of each class (7,326) for SVHN. The split is saved in a file and reused by every run.

**Q: Why compute normalisation statistics from the training part only?**
Using validation or test images would leak information about them into training.

**Q: Why no flips for SVHN?**
Flipping a digit can change it or make it unreadable.

**Q: Why these three datasets?**
- CIFAR-10 is the paper's benchmark.
- CIFAR-100 is harder: 100 classes and only 450 training images per class.
- SVHN is a different domain (real digit photos) and is imbalanced.

Together they test whether the result generalises.

**Q: How did you check the downloads?**
MD5 checksums against the official values, plus image counts per file.

## Slide 10: One builder, two families

**Q: How is depth calculated?**
Depth = 6n + 2: three stages of n blocks with 2 conv layers each, plus the stem conv and the final FC layer. For example, n = 9 gives 56 layers.

**Q: How did you make sure both families have the same parameters?**
Option-A shortcuts have no weights, so the parameter count is identical. We checked 0.27M, 0.85M and 1.7M against the paper's table in a unit test.

**Q: Is your 164-layer network the paper's ResNet-164?**
No. Ours uses the same basic blocks (basic-164); the paper's ResNet-164 uses bottleneck blocks.

**Q: Why is ResNet-218 ResNet-only?**
It was an extra full-length (182-epoch) run to see how deep ResNets can go. A plain-218 would only repeat the plain-164 failure (89.9%, chance level) and would cost budget.

## Slide 11: Training recipe and budgets

**Q: Why warm-up for every run?**
The paper used a learning-rate warm-up (0.01 for about 400 iterations) for ResNet-110. We applied it to every run so that plain networks and ResNets get identical treatment.

**Q: Why mixed precision (float16)?**
It makes training faster and cheaper on the T4. A guard switches to float32 when a network's initial gradient is too large for float16 (slide 29).

**Q: Why three seeds?**
To measure random variation. We report the mean ± standard deviation, so we can tell a real difference (plain-56 vs ResNet-56: 23.23 ± 1.38 vs 9.90 ± 0.38) from noise.

**Q: Why use the validation set for selection?**
So the test set stays unseen until the final, single evaluation.

## Slide 12: The gradient probe

**Q: How does the probe work?**
At chosen iterations, it takes a fixed batch of 256 training images and runs a forward and backward pass in float32. It records ‖∂L/∂W‖ for every layer, ‖∂L/∂x‖ at every block output, and the std of each BN output. It then restores the BN running statistics and clears the gradients, so training continues unchanged.

**Q: Why a fixed batch?**
So that changes over time come from the network, not from different images.

**Q: Why probe densely at the start?**
Gradients change fastest in the first few hundred iterations (during warm-up), so we probe at iterations 0, 50, 100, 200 and 400, then once per epoch.

**Q: How did you verify it?**
- A unit test compares the probe with PyTorch autograd on a tiny network worked out by hand.
- For the activation gradients at initialisation, we rebuilt the networks on CPU with the same seed and images; the weight gradients matched the logged runs.

## Slide 13: Cloud pipeline and safety gates

**Q: Why Modal and a T4 GPU?**
We timed ResNet-20, 110 and 218 on two GPUs, T4 and L4, for 2–3 epochs each. The whole test cost about 6 cents. The T4 had the lower cost per epoch with mixed precision (about $0.59/h vs $0.80/h), so we used it.

**Q: What happens if a run crashes?**
Checkpoints are saved every 5 minutes with an atomic write (written to a temporary file and then renamed), so a run resumes from the last checkpoint. Gate 3 tested this, and no epoch was repeated.

**Q: What did the 2 failed smoke runs show?**
Plain-110 in float16 overflowed, because its initial gradient (≈ 3×10⁵) is above float16's range. This led to the float32 guard.

**Q: Why is the 8.44% pilot only a rough check?**
It is **validation** error on our split, while the paper's 8.75% is **test** error. The fair test-to-test comparison is on slide 15 (8.48 vs 8.75).

## Slide 14: What we ran, and what it cost

**Q: How many models did you train?**
86 deep models were scored on the test set, from steps 1–4 and the ViT. Diverged runs have no final model, so they are excluded but recorded. Another 18 MLP/small-CNN runs and 12 classical jobs also finished.

**Q: How did you control the budget?**
We timed every configuration first, used the 40-epoch schedule, and made the launcher refuse any plan over $24. The total was about $15.6, and 14.7 GPU-hours for the 75 runs of steps 1–3.

**Q: What happened to failed runs?**
They were recorded as results, never silently retried: for example, plain-80 in float16 and ResNet-56 without normalisation.

## Slide 15: Paper reproduction

**Q: How did you reproduce the paper?**
We used the paper's exact recipe: 182 epochs (about 64k iterations), SGD 0.1 with drops at 50% and 75%, augmentation, He init and BN. We trained ResNet-20/32/44/56 on CIFAR-10 and scored each once on the official test set.

**Q: Why is ResNet-56 0.63 points worse than the paper?**
It is one seed, and seed variation is of that size (sd 0.38 for our 40-epoch ResNet-56). There are also the known set-up differences: 45k images, warm-up, std normalisation and float16.

**Q: What does ResNet-218 show?**
That a 218-layer ResNet trains almost perfectly (0.01% training error, 7.05% test error) with the same 182-epoch budget.

## Slide 16: R1, critical depth

**Q: How did you find where plain networks start to fail?**
We trained plain networks at 9 depths (8 to 164) with the same 40-epoch schedule and compared **training** error. It is lowest at depths 14 and 20 (≈ 8.5%) and first rises at depth 32 (10.53%).

**Q: Why not say "the critical depth is 32"?**
We did not test depths between 20 and 32, and depth 32 has only one seed. So we report an observed transition between tested depths.

**Q: Why is depth 8 worse than depth 14?**
Depth 8 is too small and underfits. That is the normal capacity effect, before degradation starts.

**Q: What does 89.91% at depth 164 mean?**
With 10 classes, random guessing gives 90% error, so plain-164 learned essentially nothing.

## Slide 17: R2, residual depth

**Q: How deep can ResNets go?**
In our matched sweep, training error falls all the way to 164 layers (13.49% → 3.08%). The separate ResNet-218 reached 0.01% training error.

**Q: Why doesn't ResNet test error keep falling?**
At 40 epochs, test error flattens at about 10% from depth 32. Deeper ResNets fit the training data better, but the train–test gap grows from 4.45 points at depth 20 to 6.88 at depth 164. That is generalisation, a separate issue from optimisation; longer training and stronger regularisation help it in the paper.

**Q: Why can't ResNet-218 prove depth helps?**
It had 182 epochs while the sweep had 40, and no plain-218 was trained. So its better result mixes depth with extra training.

## Slide 18: Plain-net weight gradients explode

**Q: How do you read this figure?**
- The x-axis is the layer index, with the input on the left.
- The y-axis is ‖∂L/∂W‖ on a log scale.
- The columns are depths 20, 56 and 110.
- The top row is at initialisation and the bottom row is after 40 epochs.

**Q: Why does the gradient peak at layer 2 and not layer 1?**
Layer 1 is the stem, which sees the raw image; layer 2 is the first conv inside the first block. The backward signal grows through the BN layers all the way to the start. But a weight gradient also depends on that layer's input, and the stem's input is the normalised image rather than a block activation. That is most likely why the stem's weight gradient is a little lower. The peak is at layer 2 in every plain network of depth 20 or more.

**Q: How large is the explosion?**
The maximum is 247 at plain-56, 3.3×10⁵ at plain-110 and 2.6×10⁹ at plain-164. No ResNet exceeds 26.8 at any depth.

**Q: What does the bottom row show?**
After training, plain-110's first-layer gradients are about 10⁻⁴, three orders below ResNet-110. The early layers have stopped learning.

## Slide 19: Activation gradients

**Q: Why add activation gradients?**
The theory (slide 7) is about ∂L/∂x, but most of our data is ∂L/∂W. A weight gradient could be large because of the layer's input rather than the backward signal. Measuring ∂L/∂x directly checks that the backward signal itself explodes.

**Q: How did you measure them?**
We rebuilt the initial networks on CPU with the same seed (0), the same 256 training images and the same normalisation, and ran the project's probe (`analysis/block_grad_init.py`). To confirm the rebuild is identical, we compared its weight gradients with the logged GPU runs: exact for ResNets, within 9% for plain networks. Deep plain networks amplify tiny floating-point differences.

**Q: What is "spread"?**
The largest value divided by the smallest across layers or blocks. 1 means perfectly even.
- **Plain-164:** 2.8×10¹⁰ for weight gradients and 9.7×10¹⁰ for activation gradients.
- **ResNets:** 1.5–74× for activation gradients and about 7–137× for weight gradients.

**Q: Why only at initialisation?**
The cloud runs recorded activation gradients during training, but those values were not exported. So the training-time claims use weight gradients only.

## Slide 20: First-layer gradients collapse

**Q: Where do these ranges come from?**
From the probe's records of the first conv layer, after the warm-up (iteration ≥ 400), over the whole 40-epoch run:
- **Plain-110:** 3.4×10⁻⁶ to 2.2×10⁻⁴.
- **ResNet-110:** 0.046 to 0.45, about 1,000× larger.

**Q: Why do they overlap at depth 56?**
Plain-56 still learns, just worse (22% training error). The collapse is the extreme case of a very deep plain network.

**Q: Is the collapse the cause of failure?**
It is consistent with it, but this is correlational evidence.

## Slide 21: R3, three datasets

**Q: How did you run the cross-dataset study?**
Plain networks and ResNets at depths 20, 56 and 110, 40 epochs, three seeds each, on CIFAR-100 and SVHN, with the same code and recipe. The CIFAR-10 numbers come from the depth sweep, and CIFAR-10 depth 110 has one seed.

**Q: Why is plain slightly better than ResNet at depth 20 on SVHN (3.74 vs 3.88)?**
At small depth there is no degradation, so shortcuts give no advantage. The difference is also within about one standard deviation.

**Q: What does 96.21% on CIFAR-100 mean?**
With 100 classes, chance is 99% error, so plain-110 is close to guessing.

## Slide 22: Why the datasets differ

**Q: Why does CIFAR-100 show the problem earliest?**
It is the hardest to fit: 100 classes with only 450 training images each. Even ResNet-110 keeps 14.2% training error. Any optimisation handicap shows up as lost accuracy immediately: at depth 56, plain is at 63.43% against ResNet's 33.60%.

**Q: Why does SVHN show it latest?**
It is easier, with 65,931 training images and simple digits. Plain-20 reaches 1.28% training error and plain-56 3.08%, so it only collapses at 110.

**Q: What is balanced error, and why use it?**
The average of the per-class error rates. SVHN is imbalanced (≈ 3× between the most and least common digit), so a model that predicts mostly common digits can look better than it is. Plain-110 has 80.2% test error but 89.8% balanced error, close to chance.

## Slide 23: R4, alternative fixes

**Q: How did you run the ablations?**
At depth 56 on CIFAR-10 with the 40-epoch recipe, we changed **one factor at a time** from the default (BN, ReLU, He init, LR 0.1):
- **Normalisation:** GroupNorm, LayerNorm or none.
- **Initialisation:** Xavier or orthogonal.
- **Gradient clipping:** at norm 1.0.
- **Activation:** GELU or tanh.
- **Learning rate:** 0.01.
- **Zero-init of the last BN in each block:** ResNet only.

That is 9 changes for plain networks and 10 for ResNets: 19 runs, one seed each.

**Q: Why only one seed?**
Budget. That is why we show the default's seed noise (plain sd 1.38, ResNet sd 0.38) to judge differences.

**Q: What happened without normalisation?**
Plain-56 stayed at 90% (chance). ResNet-56 diverged in the first epoch at LR 0.1, and we did not try lower learning rates.

## Slide 24: What the alternatives did and did not show

**Q: Why did GELU and orthogonal init help plain-56?**
- GELU is smooth and passes some negative values, so fewer gradients are cut to zero.
- Orthogonal initialisation preserves vector length through each layer (Saxe et al., 2014), so the signal is better conditioned at the start.

Both close less than half of the gap.

**Q: Why did gradient clipping and a lower learning rate hurt?**
They shrink every step equally. Learning slows down, but the large difference in gradient scale between layers stays.

**Q: Why did GroupNorm and LayerNorm do so badly?**
They probably need different hyperparameters, and we used one untuned setting. Our conclusion is only about the tested settings.

**Q: Does this show ResNets need BatchNorm?**
No. ResNet-56 without normalisation diverged at LR 0.1, but we never tried lower learning rates, so we cannot claim that.

## Slide 25: Algorithm comparison

**Q: How did you train the classical models?**
- Same data splits.
- Settings fixed in advance, with one choice per model (C for the SVM, leaf size for the random forest, tree depth, perceptron epochs) made on validation.
- Scored on test once.

The perceptron works on raw normalised pixels. The others use HOG features: 324 numbers per image describing edge directions in 8×8-pixel cells.

**Q: How were the MLP and the small CNN trained?**
With the same trainer, data pipeline and 40-epoch schedule as the ResNets, but learning rate 0.01, because they have no BatchNorm and 0.1 is too large for them. Three seeds each.

**Q: Why is plain-56 worse than the small 8-layer CNN?**
Degradation: plain-56 at 23.23% against the small CNN at 15.21%. The extra 48 layers made optimisation harder instead of helping.

**Q: Why does the ViT overfit?**
Transformers have no built-in assumptions about images (no convolutions or locality), so they need much more data. Trained from scratch on 45,000 images for 100 epochs (AdamW, cosine schedule), it reached 0.07% training error but 18.64% test error.

**Q: Which model is best?**
ResNet-110: 9.75% on CIFAR-10, 33.07% on CIFAR-100 and 3.40% on SVHN.

## Slide 26: Live demonstration

**Q: How does the demo work?**
It loads our trained plain and ResNet models (depths 20, 56 and 110). You pick or upload an image, and it shows the class probabilities from one model, or from all six side by side. We provide a Gradio app (`demo/app_gradio.py`) and a simple app (`demo/app.py`).

**Q: How do you know the demo models are the same as in training?**
We re-ran all 5,000 validation images on CPU. Per-class counts are within one image of the GPU logs, and the error rates match exactly (ResNet-56 9.10%, plain-110 83.06%).

**Q: Does the demo use the test set?**
No. It uses validation images only, or your own uploads.

## Slide 27: So why do residual networks work?

**Q: Summarise the causal chain.**
- **Plain network:** a product of Jacobians, gradients spread over about 10 orders of magnitude at initialisation, then first-layer gradients collapse, the early layers stop learning, and training error rises.
- **ResNet:** a product of (I + Jacobian), all layers within about 2 orders of magnitude, every layer keeps learning, and training error falls with depth.

**Q: What is meant by "badly conditioned"?**
The gradients of different layers have wildly different sizes, so one learning rate cannot suit all of them. Good conditioning means all layers have gradients of a similar scale.

**Q: How could you prove causation?**
Change only the gradient scaling in a plain network, for example with per-layer learning rates that equalise the updates, and check whether degradation disappears. This is future work.

## Slide 28: Paper vs our findings

**Q: Which of the paper's claims did you confirm?**
- Deeper plain networks degrade.
- Shortcuts fix it.
- The CIFAR-10 error levels (within 0.63 points).

**Q: What did you refine?**
The "not vanishing gradients" claim. True at initialisation, but the gradients explode instead, and later the first layer's gradients collapse.

**Q: What did "partly" mean for the layer responses?**
The paper says ResNet layer responses (BN output std) are generally smaller. We saw this clearly at depth 110 (plain-110's first block reaches std 538, ResNet-110 stays below 0.94). At depths 20 and 56 the difference is small; at depth 20 ResNet's largest is even slightly higher (1.16 vs 1.12).

**Q: What is new in your work?**
- The observed transition between 20 and 32 layers.
- Results on CIFAR-100 and SVHN.
- The alternative-fix ablations.
- Direct activation-gradient measurement.
- The baseline comparison.

## Slide 29: Challenges

**Q: Explain the float16 problem.**
float16 can only store numbers up to about 65,504. Plain-110's initial gradient (≈ 2.9×10⁵) is larger, so it overflowed and training died. Our guard computes the first gradient in float32, and if it exceeds a threshold, the whole run trains in float32.

**Q: Did float16 cause the plain-110 failure?**
No. We trained plain-110 in float32 too (Gate 5), and it still failed (89.62% validation error after 5 epochs).

**Q: What went wrong with the threshold?**
We first set it to 10⁴, from only two data points. Plain-80's gradient (6,623) was below it, so it ran in float16 and diverged. We lowered the threshold to 10³ and re-ran plain-80 in float32 (59.66% validation error). We kept the failed run on record.

**Q: How did the laptop affect cloud jobs?**
At first the jobs were tied to the laptop session. When Windows turned off Wi-Fi during sleep, two downloads were cancelled. We switched to `modal deploy` + spawn, so the jobs belong to the cloud.

## Slide 30: Limitations and lessons

**Q: What is the biggest limitation?**
- The 40-epoch schedule and few seeds outside the main comparisons.
- The ablations are one untuned setting each.
- The gradient evidence is correlational, with activation gradients at initialisation only.

**Q: Does mixing float16 and float32 bias the results?**
Plain-80, 110 and 164 were trained in float32 and the others in float16. Gate 5 showed that plain-56 agrees between the two precisions (62.46 vs 62.14% validation error after 5 epochs), and that plain-110 fails in both. So precision does not explain the results.

**Q: What is the most useful lesson?**
Test cheaply before spending. A 6-cent timing test set the budget, and the smoke runs found the float16 problem before the expensive runs did.

**Q: What is the audit script?**
A script that checks every number in our slides and report against the result tables, so no number is typed wrong.

## Slide 31: Conclusion

**Q: What are the key takeaways?**
1. Plain networks degrade early: between tested depths 20 and 32 on CIFAR-10, and they fail at 110 on all datasets.
2. ResNets turn depth into an asset: with the same parameters, training error falls up to 164 layers.
3. Plain gradients explode toward the input (with BN), and later the first-layer gradients collapse.
4. No tested alternative matched ResNet-56.
5. Our reproduction is close to the paper (≤ 0.63 points), and every run is logged.

**Q: What is your final answer?**
Depth was never the enemy; a badly conditioned backward signal was. One "+ x" fixes the conditioning, and depth becomes an asset.

## Slide 32: References

**Q: Which references are most important?**
- He et al. (2016a): the original ResNet paper.
- He et al. (2016b): identity mappings.
- Veit et al. (2016): ResNets as collections of paths.
- Balduzzi et al. (2017): shattered gradients.
- Yang et al. (2019): BN causes gradient explosion in plain networks.
- Ioffe & Szegedy (2015): BatchNorm.
- Glorot & Bengio (2010) and He et al. (2015): initialisation.

## Slide 33: Thank You

*(End of the talk. Invite questions.)*
