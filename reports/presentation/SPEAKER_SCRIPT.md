# Speaker Script: "Why Do Residual Networks Work?"

**Length:** about 3,600 words, so roughly 22–24 minutes at a normal speaking pace. Rehearse once with a timer: if you finish under 22 minutes, add the live demo on slide 26 (+1.5 min); if you go over 24, skip it.

**How to read this script**
- Each heading gives the **slide number**, the slide title, the target time, and the clock time by which you should finish that slide.
- *[Italic text in square brackets]* is a stage direction. Do not read it aloud.
- Each slide's text already answers the questions a teacher is most likely to ask about that slide.
- **Running late?** Shorten slides 13, 14 and 29 to their first sentence or two.

---

## Slide 1: Cover (≈ 35 s · finish at 0:35)

Good morning, Teacher Zhou Yujue, and everyone. I am Khan Md Selim, student ID 20243120089, the group leader. My partner is Ali Md Rahmat, 20243120061.

Our project asks one question: why do residual networks work? It is based on the 2016 CVPR paper by He, Zhang, Ren and Sun. That paper showed **that** ResNets work; we tried to measure **why**. Why do deep plain networks get worse, and what does the "+ x" shortcut, shown on the right, change inside the network? We tested this on CIFAR-10, CIFAR-100 and SVHN.

One rule for the whole talk: **orange always means a plain network, and blue means a ResNet.**

## Slide 2: Project Work Distribution (≈ 35 s · finish at 1:10)

We split the work exactly 50/50.

**My half:** the research plan and the $25 budget; the theory and gradient mathematics; the Modal cloud set-up; the core code, meaning the model builder, the trainer and the gradient probe; the paper reproduction, the depth sweep and the gradient analysis; and this presentation.

**Ali's half:** the datasets and splits; the unit tests and safety gates; the cross-dataset study; the alternative-fix experiments; all baseline models; the figures and the number check; the written report; and the demo.

We reviewed each other's work: 100 percent in total.

## Slide 3: Roadmap (≈ 15 s · finish at 1:25)

The talk has five parts: the puzzle, our method, the results by research question, an honest section on problems and limitations, and finally our answer.

## Slide 4: In theory, a deeper network should never be worse (≈ 40 s · finish at 2:05)

*[Point to the diagram.]* Take a trained shallow network and copy its layers into a deeper one. Then make every extra layer the **identity**, which means it just passes its input through. The deeper network now computes exactly the same function.

So a deeper network's best solution is always at least as good as a shallower one's, and its training error should never be higher. If a deeper network does train worse, the good solution exists but the optimiser cannot find it. Why it cannot is the puzzle behind this project.

## Slide 5: In practice, deeper plain networks train worse (≈ 45 s · finish at 2:50)

Our own measurements on CIFAR-10, averaged over three seeds:
- Plain-20 has **8.65% training error**.
- Plain-56 has **21.98%**, which is 2.5 times worse on the data it was trained on.

This is **not overfitting**: overfitting means low training error and high test error, but here the training error itself rises. It is also **not a lack of capacity**: by the argument on the last slide, the 56-layer network can represent everything the 20-layer one can. So it is an **optimisation failure**, which He et al. call the **degradation problem**. They argued it is not caused by vanishing gradients, because Batch Normalisation keeps the signals healthy, and they left the real cause open.

## Slide 6: The residual idea (≈ 40 s · finish at 3:30)

*[Point left.]* A plain block is two 3×3 convolutions with Batch Normalisation and ReLU. It must learn the whole mapping H(x).

*[Point right.]* A residual block adds the input x back through a shortcut, so the layers only learn the **correction**, F(x) = H(x) − x.

This makes "doing nothing" easy. A plain block would have to learn the exact identity through convolutions and ReLUs, which is hard. A residual block only has to push its weights towards zero, which weight decay already encourages. The shortcut adds **no parameters**, just one addition.

## Slide 7: Why the shortcut should help the backward signal (≈ 65 s · finish at 4:35)

This is the theory we test.

**Plain network.** By the chain rule, the gradient at the input equals the gradient at the output multiplied by the Jacobians of all L layers. If each factor is typically a bit larger than 1, the product **explodes** exponentially with depth. If each is a bit smaller than 1, it **vanishes**.

**ResNet.** Every factor becomes **I + ∂F/∂x**. Multiplied out, one term passes the output gradient straight to every layer unchanged, and there are many shorter paths besides. Veit et al. (2016) describe a ResNet as a collection of paths of different lengths.

There is one important detail. These formulas are about **activation gradients**, ∂L/∂x. The optimiser uses **weight gradients**, ∂L/∂W, and a weight gradient combines the activation gradient with the layer's input. The two are related but not the same, so we measured both, and every chart says which one it shows.

**Prediction:** plain gradients become badly scaled across layers as depth grows, while ResNet gradients stay on one scale.

## Slide 8: Six research questions (≈ 30 s · finish at 5:05)

The six questions are:
- **R1:** At what depth do plain networks fail?
- **R2:** How deep can ResNets go?
- **R3:** Does this hold across datasets?
- **R4:** Can other fixes help plain networks?
- **R5:** Track the per-layer gradients.
- **R6:** Use three datasets.

We also kept a faithful paper reproduction separate from our extensions, and compared against classical and other deep models. As you advised, the aim was not to beat the paper but to give a range of results with careful analysis.

## Slide 9: Three datasets, one clean protocol (≈ 45 s · finish at 5:50)

- **CIFAR-10:** 10 object classes, 50,000 training and 10,000 test images. It is the paper's benchmark.
- **CIFAR-100:** the same images but 100 classes, so ten times fewer examples per class, which makes it much harder.
- **SVHN:** real house-number photos of 10 digits. It is a different domain and imbalanced: the most common digit appears about three times as often as the rarest.

The protocol was the same everywhere:
- We held out a **stratified validation set**, 5,000 images for CIFAR and 10% of each class for SVHN, fixed with seed 0.
- Every file was checked with MD5 checksums.
- Normalisation statistics come from the training part only, so nothing leaks.
- SVHN is never flipped, because a flipped digit can become a different digit.
- The **official test sets were used only once, at the very end**; every choice was made on validation data.

## Slide 10: One builder, two families (≈ 50 s · finish at 6:40)

This is the paper's CIFAR architecture: a 3×3 stem, then three stages with 16, 32 and 64 filters, then average pooling and one fully connected layer. Each stage has n blocks of two layers, so **depth = 6n + 2**: n = 3 gives 20 layers, n = 9 gives 56, and n = 18 gives 110. We trained every depth from 8 to 164, plus ResNet-218 as a ResNet-only full-length run.

Plain networks and ResNets come from **one builder with one flag**, `residual = True or False`. Everything else is identical: the layers, the initialisation and the training code.

The paper's **option-A shortcut** subsamples the input and pads it with zero channels when the size halves. It has no weights, so **plain-N and ResNet-N have exactly the same parameter count**: 0.27 million at depth 20, 0.85 million at 56 and 1.7 million at 110, which we checked against the paper. So any difference comes from the shortcut, not from model size.

## Slide 11: Training recipe and budgets (≈ 45 s · finish at 7:25)

We used the paper's recipe:
- SGD with momentum 0.9 and weight decay 10⁻⁴.
- Batch 128 and learning rate 0.1, divided by 10 at 50% and 75% of training.
- Pad-and-crop and flip augmentation, He initialisation, Batch Normalisation and no dropout.

We used a short warm-up at learning rate 0.01 for **every** run, so both families are treated the same.

There were three budgets:
- **The full 182-epoch schedule** for the paper reproduction.
- **A 40-epoch version** of the same schedule for everything else, because our $25 budget could not cover the full schedule everywhere. It is identical for plain networks and ResNets, so the comparison is fair, but absolute errors are higher than the paper's.
- **Three fixed seeds** for the main comparisons, so that we can tell real differences from noise.

Every deviation from the paper is listed at the bottom of the slide.

## Slide 12: A gradient probe built into every run (≈ 45 s · finish at 8:10)

For R5, every run has a built-in probe. It measures densely during the first 400 iterations, then once per epoch.

It records:
- the **weight gradient** of every layer;
- the **activation gradient** at every block output;
- the size of each Batch Normalisation output, which the paper calls "layer responses".

It always uses the same 256 training images in float32, and it restores everything afterwards, so **it does not change training**.

We verified it in three ways:
- a unit test against PyTorch's own automatic differentiation;
- exported weight gradients for every run;
- a re-measurement of the activation gradients at initialisation on CPU, whose weight gradients match the logged runs.

## Slide 13: Cloud pipeline and five safety gates (≈ 45 s · finish at 8:55)

*[Point along the top row.]* We coded on a laptop and deployed jobs to Modal, so they kept running even if the laptop slept. They ran on a T4 GPU, chosen because it had the lowest **measured** cost per epoch, and saved checkpoints every five minutes.

No long run started until five gates had passed:
1. 14 out of 14 unit tests, including a test that the trainer can never load the test set.
2. 25 out of 27 smoke runs. The two failures revealed a float16 overflow.
3. A kill-and-resume test: the run resumed without repeating any epoch.
4. A ResNet-20 pilot at 8.44% **validation** error. This is only a rough check against the paper's 8.75% **test** error; the proper test-to-test comparison is on slide 15.
5. A float16-versus-float32 check, which added a guard for the deepest plain networks.

## Slide 14: What we ran, and what it cost (≈ 35 s · finish at 9:30)

There were five steps: the paper reproduction, the depth sweep from 8 to 164 layers, the cross-dataset study, 19 one-change-at-a-time experiments, and the baselines.

In total, **86 models were scored once on the test set**. The main runs took **14.7 T4 GPU-hours**, and the whole project cost about **$15.6**, under our self-imposed $24 cap. Failed runs are recorded as results, never silently retried.

## Slide 15: Our reproduction lands close to the paper (≈ 45 s · finish at 10:15)

This is test error after the full schedule, ours in blue and the paper's in grey:

| Network | Ours | Paper |
|---|---|---|
| ResNet-20 | 8.48% | 8.75% |
| ResNet-32 | 7.76% | 7.51% |
| ResNet-44 | 7.35% | 7.17% |
| ResNet-56 | 7.60% | 6.97% |

All are **within 0.63 points**. The trend is the same as the paper's: error falls from 20 to 44 layers. The largest gap is ResNet-56, but that is one seed, and our ResNet-56 varies by a standard deviation of 0.38 between seeds, so this gap is close to normal noise.

Known reasons we are not identical: 45,000 training images, warm-up on every run, std normalisation and float16.

Our extra **ResNet-218** reached **0.01% training error and 7.05% test error**, so a 218-layer ResNet trains easily.

## Slide 16: R1, plain networks degrade between 20 and 32 layers (≈ 55 s · finish at 11:10)

Training error is on the left and test error on the right, with 40 epochs on CIFAR-10.

Follow the orange line:
- Depth 8 underfits at 13%.
- Depths 14 and 20 are the best plain networks, at about 8.5% training error.
- Then training error climbs: **10.53% at 32, 15.96% at 44 and 21.98% at 56**.
- From 80 layers the network barely learns: 82% at 110 and 89.9% at 164, which is random guessing.

The blue ResNet line does the opposite and falls from 13.5% to 3.1%.

**Answer to R1:** plain training error first rises between the tested depths 20 and 32. On test error, plain-20 is 12.92 ± 0.19 over three seeds and plain-32 is 14.41 from one seed. We call this an **observed transition, not a precise critical depth**, because we did not test depths in between and depth 32 has one seed. Since the **training** error rises, this is degradation, not overfitting.

## Slide 17: R2, ResNets keep improving (≈ 45 s · finish at 11:55)

**Answer to R2:** in the matched 40-epoch sweep, ResNet training error fell from **13.49% to 3.08%** between 8 and 164 layers, with no degradation.

There are two honest notes:
- ResNet-218 used a longer budget and has no plain-218 partner. It shows that a 218-layer ResNet trains, but it cannot separate depth from extra training.
- At 40 epochs, ResNet **test** error flattens at about 10% from depth 32 upward. *[Point to the right chart.]* Deeper ResNets fit the training data better, but the train–test gap grows. That is a generalisation issue, not an optimisation one. The plain gap looks small only because plain networks cannot fit the training set at all.

## Slide 18: Plain-net weight gradients explode (≈ 55 s · finish at 12:50)

This figure shows **weight gradients** per layer, with the input layer on the left and a logarithmic axis, for depths 20, 56 and 110.

**Top row, at initialisation:**
- The orange plain curves grow exponentially towards the input, peaking at layer 2.
- The largest value is 247 at depth 56, 3.3 × 10⁵ at depth 110 and 2.6 × 10⁹ at depth 164.
- The blue ResNet curves stay flat and never exceed 27.

So with Batch Normalisation, plain gradients **do not vanish; they explode**. This matches the theory of Yang et al. (2019).

This hurts because SGD uses **one learning rate for all layers**. If the early layers' gradients are a hundred thousand times larger than the late layers', no single learning rate suits both.

**Bottom row, after 40 epochs:** plain-110's first-layer gradients have fallen to about 10⁻⁴, a thousand times below ResNet-110. The early layers have stopped learning.

## Slide 19: Activation gradients tell the same story (≈ 55 s · finish at 13:45)

The theory is about activation gradients, so weight gradients alone are not enough proof. Here are both quantities.

Each point is the largest value divided by the smallest across the network. A value of 1 means perfectly even, and the axis is logarithmic.
- *[Left.]* **Weight gradients:** the plain spread reaches **2.8 × 10¹⁰** at depth 164. ResNets stay below about 140.
- *[Right.]* **Activation gradients:** the plain spread reaches **9.7 × 10¹⁰**. In plain-164 the first block receives a gradient of about 4 × 10⁸, while the last block receives 0.004. ResNets stay between 1.5 and 74.

So **both quantities give the same verdict**. The backward signal really is amplified through a plain network, as the product of Jacobians predicts, and the identity term prevents it.

On scope: these are measured at initialisation. We rebuilt the starting networks on CPU with the same seed, images and probe. Their weight gradients match the logged GPU runs, exactly for ResNets and within 9% for plain networks. Activation gradients during training were not exported, so our training-time claims use weight gradients.

## Slide 20: During training, first-layer gradients collapse (≈ 35 s · finish at 14:20)

After warm-up, plain-110's first-layer weight gradient stays between about **10⁻⁶ and 10⁻⁴**. ResNet-110's stays between **0.05 and 0.45**, about **1,000 times larger**. The plain network's first layer gets almost no learning signal, which matches its 82% training error.

At depth 56 the two ranges overlap. This fits the fact that plain-56 still learns, only worse. The collapse is the extreme case.

This evidence is **correlational**: the gradient pattern goes together with the failure, but we did not change the gradients alone to prove cause.

## Slide 21: R3, the same pattern on all three datasets (≈ 40 s · finish at 15:00)

These are test errors at depths 20, 56 and 110, mostly averaged over three seeds.

**Plain-110 fails everywhere:** 83% on CIFAR-10, 96% on CIFAR-100 (where chance is 99%) and 80% on SVHN. ResNet-110 reaches 9.8%, 33.1% and 3.4%.

When the damage starts depends on the data:
- On **CIFAR-100**, the gap is already huge at 56 layers: 63% against 34%.
- On **SVHN**, plain-56 is still fine, at 4.1% against 3.7%. At depth 20, plain is even slightly better, which shows shortcuts matter little in shallow networks.

ResNets improve with depth on all three datasets.

## Slide 22: Why the datasets differ (≈ 45 s · finish at 15:45)

**CIFAR-100 hurts earliest.** It has 100 classes and only 450 images per class, so even ResNet-110 has 14% training error. When the task is this hard, any optimisation handicap immediately costs accuracy.

**SVHN hurts latest.** It is easier and larger: plain-20 already reaches 1.3% training error, and plain-56 still gets to 3%. It collapses only at 110.

**SVHN is imbalanced,** so we also report **balanced error**, the average error over classes. Plain-110 has 80% error but 90% balanced error, close to chance, because it mostly predicts the common digits. ResNet-110 has 3.4% error and 3.6% balanced error, so it works for every digit.

**Answer to R3:** yes, the result generalises. Degradation is a property of optimising deep plain networks; the dataset only decides how early it becomes costly.

## Slide 23: R4, alternative fixes (≈ 45 s · finish at 16:30)

For R4 we changed **one thing at a time** at depth 56, for both families.

- **Target to beat:** ResNet-56 at 9.90%. Default plain-56 is at 23.23%.
- **Best plain variants:** GELU at 18.01% and orthogonal initialisation at 21.42%.
- **Worse than default:** Xavier initialisation, clipping, a lower learning rate, tanh, GroupNorm and LayerNorm, ranging from 29% to 53%.

Two results are not in the chart:
- Without normalisation, plain-56 stayed at chance, and ResNet-56 diverged at learning rate 0.1. We did not try lower learning rates.
- Zero-initialising the last BN layer in each block gave ResNet-56 11.64%.

To judge these, compare with the seed noise: 1.38 points for plain and 0.38 for ResNet. Each variant is a single seed.

## Slide 24: What the alternatives did and did not show (≈ 45 s · finish at 17:15)

- **GELU and orthogonal initialisation** helped plain-56 a little, because smoother activations and better-conditioned weights ease optimisation. But they closed **less than half** of the gap.
- **Clipping and a lower learning rate** made it worse. They shrink **every** step, which slows learning but does not fix the uneven scale between layers.
- **GroupNorm and LayerNorm** probably need their own tuning, and we used one setting.
- **ResNet-56 was robust,** staying between 9.4% and 10% across initialisations, clipping and GELU. Without normalisation it diverged at learning rate 0.1, but since we never tried lower rates, this does **not** prove that shortcuts need Batch Normalisation.

**Answer to R4:** under our depth-56 settings, with one setting and one seed each, none of the tested alternatives matched the default ResNet-56. Further tuning may change individual results.

## Slide 25: In context, from the perceptron to ResNet (≈ 45 s · finish at 18:00)

All models here used the same data split and one test evaluation. On CIFAR-10, test error falls in steps:
- The perceptron, a linear model on raw pixels, has 72% error.
- HOG edge features with a decision tree, a random forest or an SVM give between 69% and 34%.
- The MLP has 42%, plain-56 has 23%, and an 8-layer small CNN has 15%.
- ResNet-56 has **9.9%** and ResNet-110 has **9.75%**.

Three lessons:
- **Features matter.** Good features cut error sharply, and learned convolutions are the next big step.
- **Degradation wastes depth.** Plain-56 is worse than the small 8-layer CNN.
- **Residual connections help substantially.** ResNet-56 beats the matched plain-56, and ResNet-110 is the best of these configurations.

We also trained a small **Vision Transformer** from scratch. It reached 0.07% training error but 18.6% test error. It overfits, because Transformers lack the built-in image assumptions of convolutions and 45,000 images is small for them.

## Slide 26: Live demonstration (≈ 35 s, or 2 min with the demo · finish at 18:35)

Our demo lets you choose plain or ResNet at depth 20, 56 or 110, pick a validation image or upload your own, and see the predicted probabilities. You can also compare all six models on the same image.

Expect plain-110 to be close to guessing, at about 10% per class, and ResNet-110 to be right about nine times in ten. ResNets can also be confidently wrong.

We verified that the demo matches training: on all 5,000 validation images it reproduces the GPU results, for example 9.10% for ResNet-56 and 83.06% for plain-110. It never touches the test set.

*[Optional: run `python demo/app_gradio.py`. Show one image with ResNet-110, then plain-110, then "compare all". Keep it under 90 seconds.]*

## Slide 27: So why do residual networks work? (≈ 50 s · finish at 19:25)

Now we can connect everything.

*[Point to the orange column.]* In a deep plain network, the backward signal is a product of Jacobians. At initialisation, the gradients spread over about **ten orders of magnitude**. During training, the first layers' gradients collapse, the early layers stop learning, and **training error rises**.

*[Point to the blue column.]* In a ResNet with the same depth and the same parameters, each factor becomes **I plus a Jacobian**. All layers stay within about **two orders of magnitude**, every layer keeps learning, and **training error falls with depth**.

**Our answer:** depth is not the problem; a badly conditioned backward signal is. The identity shortcut keeps every layer's gradient on a common scale, so all layers can learn together with one learning rate.

This is strong correlational evidence. A direct causal test, such as giving each plain layer its own learning rate, would be the natural next step.

## Slide 28: Paper versus our findings (≈ 40 s · finish at 20:05)

- **Plain networks degrade, and shortcuts fix it:** confirmed.
- **Error levels:** close, within 0.63 points.
- **"Not vanishing gradients":** refined. The paper is right that the gradients do not vanish, but they are not healthy either: they **explode** towards the input, and later the first layer's gradients collapse.
- **Smaller ResNet layer responses:** partly confirmed. This is very clear at depth 110, where plain-110's first block reaches a standard deviation of 538 against under 1 for ResNet-110, but not at depths 20 and 56.
- **New results the paper did not study:** the transition between 20 and 32 layers, the same pattern on CIFAR-100 and SVHN, and no tested alternative matching ResNet-56.

## Slide 29: Challenges (≈ 40 s · finish at 20:45)

- **float16 overflow:** plain-110's gradient, about 3 × 10⁵, is too large for float16. We added a guard that switches such networks to float32, and confirmed that plain-110 still fails in float32, so its failure is real, not a precision artefact.
- **Our first guard threshold was too high,** so plain-80 slipped through and diverged. We lowered it, re-ran plain-80 in float32, and kept the failed run on record.
- **The laptop sleeping killed jobs,** so we moved to cloud-deployed jobs.
- **The $25 budget:** we timed everything first, used 40 epochs, and spent about $15.6.
- **Tooling bugs:** fixed, documented, and handled by re-scoring saved results instead of re-running.

## Slide 30: Limitations and lessons (≈ 40 s · finish at 21:25)

**Limitations:**
- 40 epochs outside the reproduction.
- One seed for the reproduction, the other depths and every ablation.
- One untuned setting per ablation.
- No ResNet-1202.
- The deepest plain networks were trained in float32.
- The gradient evidence is correlational, with activation gradients measured at initialisation only.

**Lessons:**
- **Measure before you plan:** a 6-cent timing test set our budget.
- **Gate before you spend.**
- **Check that a failure is not caused by numerics.**
- **Record failures as data.**
- **Protect the test set:** an audit script checked every number on these slides.

## Slide 31: Conclusion and key takeaways (≈ 35 s · finish at 22:00)

To conclude:
1. **Plain networks degrade early.** We observed the transition between 20 and 32 layers, and at 110 they fail on all three datasets.
2. **ResNets turn depth into an asset.** With the same parameters, training error falls up to 164 layers.
3. **The gradient story:** plain gradients explode towards the input, and later the first layers' gradients collapse.
4. **No tested substitute** matched ResNet-56.
5. **Our work is reproducible and honest:** within 0.63 points of the paper, with every run logged.

In one sentence: **depth was never the enemy; a badly conditioned backward signal was. One "+ x" fixes it, and depth becomes an asset.**

## Slide 32: References (≈ 10 s · finish at 22:10)

The foundation is He et al. (2016). Veit et al. and He et al.'s identity-mappings paper support the gradient-path view, and Balduzzi et al. and Yang et al. explain why gradients explode in plain networks with Batch Normalisation.

## Slide 33: Thank You (≈ 10 s · finish at 22:20)

Thank you very much for your attention, Teacher Zhou Yujue. On behalf of Ali Md Rahmat and myself, we are happy to take any questions.

---

### Timing summary

| Part | Slides | Time |
|---|---|---|
| Opening | 1–3 | 1:25 |
| Background and research questions | 4–8 | 3:40 |
| Method | 9–14 | 4:25 |
| Results | 15–26 | 9:05 (about 10:30 with the live demo) |
| Discussion, honesty, conclusion | 27–33 | 3:45 |
| **Total** | | **≈ 22–24 min (up to about 25 with the demo)** |
