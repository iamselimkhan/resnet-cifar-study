# Why Do Residual Networks Work? — Slide-by-slide script and design plan

Companion to `ResNet_Presentation.pptx`. Speaker: KHAN MD SELIM. Talk length: about 20 minutes
(slides 1–33), then questions. Slides 34–50 are backup slides, shown only if asked.
Each note has a **SAY** part (the spoken script, ~2,100 words ≈ 17–18 min at a calm pace) and an
**IF ASKED** part (detail for questions, not spoken).

## Design plan

| Element | Choice |
|---|---|
| Canvas | 16:9 widescreen (13.33 × 7.5 in) |
| Font | Inter for everything (titles 30 pt bold, body 12.5–16 pt). Free from Google Fonts — install it on the presenting PC |
| Background | white content slides; deep navy `#14233A` for cover, conclusion, thank-you and backup divider |
| Colour code | **orange `#DD6236` = plain network**, **blue `#2A6FC9` = ResNet**, on every chart, card and figure (matches the project's own figures) |
| Supporting colours | ink `#1C2430`, slate `#5B6B7F` (captions), light grey `#F2F4F7` (cards), ice blue `#DCE8F8` (answer boxes), teal `#1F8A7A` (passed / confirmed). No purple or gold |
| Motif | icons in filled circles; rounded light cards; a small blue kicker line above each title naming the section and research question |
| Charts | native, editable PowerPoint charts for the key numbers (reproduction, depth sweep, gradient spread, cross-dataset, ablations, baselines); project figures for per-layer plots |
| Transition | Fade (medium) on every slide |
| Animations | Fade-in (cards, text, charts) and Wipe-from-left (arrows, timelines, the shortcut lines). They play automatically one group after another when the slide appears, so no extra clicks are needed |
| Footer | project title · subject · both names; slide number at right |

## Timing plan

| Part | Slides | Minutes |
|---|---|---|
| Opening (cover, work split, roadmap) | 1–3 | 1.5 |
| Background (puzzle, degradation, residual idea, gradient maths, RQs) | 4–8 | 3 |
| Method (data, networks, training, probe, infrastructure, plan) | 9–14 | 3 |
| Results (reproduction, R1, R2, R5, R3, R4, baselines, demo) | 15–26 | 7.5 |
| Discussion, honesty, conclusion, references, thank you | 27–33 | 3.5 |
| Slack for slide changes, animations and a short live demo | | 1.5 |
| **Total** | | **≈ 20** |

The bracketed time at the start of each note is the target for that slide. If running a full live demo, take the time from slide 26's examples.

## Slide-by-slide script

### Slide 1: Cover — Why Do Residual Networks Work?

[~35 s] SAY: Good morning. Our project asks one question: why do residual networks work? The 2016 ResNet paper showed THAT they work. We tried to measure WHY — why plain networks get worse as they get deeper, and what the identity shortcut changes inside the network. I am Khan Md Selim, the group leader; my partner is Ali Md Rahmat. One rule for the whole talk: orange always means a plain network, blue always means a ResNet.

### Slide 2: Project Work Distribution (50/50)

[~30 s] SAY: We split the work exactly in half. I led planning and the budget, the theory, the cloud setup, the model, trainer and gradient probe, and ran the reproduction, the depth sweep and the gradient analysis. Ali built and verified the data pipeline, the tests and safety gates, ran the cross-dataset study, the ablations and all baselines, and produced the figures, the report and the demo. We reviewed each other's work.

### Slide 3: What this talk covers

[~15 s] SAY: Five parts: the puzzle, our method, the results by research question, an honest section on problems and limitations, and our answer.

### Slide 4: In theory, a deeper network should never be worse

[~40 s] SAY: A thought experiment. Take a trained shallow network. Copy its layers into a deeper one and make the extra layers the identity — they pass their input through. The deeper network now computes exactly the same function. So a deeper network can always be at least as good. If it trains worse, a good solution exists, but gradient descent cannot find it. That is the puzzle of this project.

### Slide 5: In practice, deeper plain networks train worse

[~40 s] SAY: And that is what happens. In our runs on CIFAR-10, plain-20 reaches 8.65 % training error, plain-56 only 21.98 % — averaged over three seeds. It is TRAINING error, so this is not overfitting, and it is not a lack of capacity. He et al. called this the degradation problem. They argued it is not caused by vanishing gradients, and left the true cause open. Testing that claim is one of our goals.

### Slide 6: The residual idea: learn a correction, not a whole mapping

[~40 s] SAY: The fix: in a plain block, two layers must learn the whole mapping H of x. In a residual block, the input x is added back, so the layers only learn a correction F of x. If the best thing to do is nothing, the block just sets F to zero. Our shortcut has no parameters, so plain-56 and ResNet-56 have exactly the same weights. In our code the only difference is one line: out plus shortcut of x.
IF ASKED: Option A shortcut = identity; when the size halves we subsample by 2 and zero-pad the new channels.

### Slide 7: Why the shortcut should help the backward signal

[~40 s] SAY: Why should that matter for training? By the chain rule, the gradient with respect to the activations at the input of a plain net is a product of L Jacobians — a product that can explode or vanish exponentially with depth. In a ResNet every factor is I plus the Jacobian, so one term reaches every layer directly. One distinction we keep all the way through: this formula is about ACTIVATION gradients, dL/dx. We measured those at every block output, and separately the WEIGHT gradients, dL/dW, of every layer. They are related but not the same, and each chart says which one it shows.
IF ASKED: dL/dW of a conv layer is built from dL/dx at its output and the layer's input activations, so a large weight gradient can come from either factor. Expanding the residual product gives 2^L paths of different lengths (Veit et al. 2016).

### Slide 8: Six research questions set by the teacher

[~20 s] SAY: The teacher's six requirements are our research questions: R1 the critical depth, R2 how deep ResNets go, R3 other datasets, R4 other fixes, R5 per-layer gradients, R6 three datasets. Plus a faithful reproduction and baselines. We'll answer each in turn.

### Slide 9: Three datasets, one clean protocol

[~35 s] SAY: CIFAR-10 is the paper's benchmark. CIFAR-100 has ten times the classes and ten times fewer images per class — harder. SVHN is real house-number photos — a different domain, and imbalanced. Like the paper, we held out a validation set and made every choice on it. The official test sets were used exactly once, at the very end.
IF ASKED: MD5 checks on all files; normalisation statistics from the training part only; SVHN is not flipped (a flipped digit can change meaning); SVHN's 531k "extra" split was not used.

### Slide 10: One builder, two families: identical except for “+ x”

[~30 s] SAY: All networks come from one builder that follows the paper: a stem, three stages with 16, 32 and 64 filters, and a classifier; depth is 6n + 2. One flag switches the shortcut on or off, so the two families have identical parameters — 0.85 million at depth 56. We trained depths from 8 to 164 for both, and a 218-layer ResNet.
IF ASKED: Our 164 uses basic blocks, so we call it basic-164; the paper's ResNet-164 uses bottleneck blocks.

### Slide 11: Paper recipe, three compute budgets, fixed seeds

[~35 s] SAY: We used the paper's recipe: SGD, learning rate 0.1 divided by ten twice, batch 128, crop-and-flip. Because of our budget we used three levels: the full 182-epoch schedule only for the reproduction; a 40-epoch schedule of the same shape for everything else — identical for plain and ResNet, so the comparison is fair; and three seeds, fixed in advance, for the main comparisons. Our deviations from the paper are listed at the bottom.

### Slide 12: A gradient probe built into every run

[~25 s] SAY: For R5 we built a gradient probe into the trainer. On one fixed batch, in float32, without changing training, it records two quantities: the weight gradient of every layer, and the activation gradient at every block output. The weight gradients were exported for every run; the activation gradients at initialisation we re-measured on CPU with the same probe.
IF ASKED: The CPU rebuild uses the same seed, the same 256 training images and the same code; its weight gradients match the logged GPU runs exactly for ResNets and within 9 % for plain nets (deep plain nets amplify tiny float differences).

### Slide 13: Cloud pipeline with five safety gates before any full run

[~35 s] SAY: Training ran on cloud T4 GPUs from a laptop. Before spending real money, five gates had to pass: unit tests, smoke runs of every variant, a kill-and-resume test, a full pilot run, and a float16-versus-float32 check. The pilot's 8.44 % is VALIDATION error, so it was only a rough sanity check against the paper's 8.75 % test error — the proper test-to-test comparison comes on the reproduction slide. Two smoke runs failed, and that failure turned out to be a real finding.

### Slide 14: What we ran, and what it cost

[~25 s] SAY: In total: the reproduction, a depth sweep from 8 to 164 layers, the cross-dataset study, nineteen ablations, and baselines — 86 models scored once on the test set, for about fifteen dollars and sixty cents of a 24-dollar cap. Every run is logged, including the failures.

### Slide 15: Our reproduction lands close to the paper

[~35 s] SAY: First, the reproduction — test error against the paper's test error. With the exact 182-epoch recipe, ResNet-20 to 56 are within 0.63 points of the paper. These are single runs, and our 40-epoch ResNet-56 runs vary by 0.38 between seeds, so I'd call this close, not identical. We also trained a 218-layer ResNet with the same 182-epoch budget: 0.01 % training error, 7.05 % test — one seed, and with no plain-218 to compare against.
IF ASKED: Known differences: 45k training images, warm-up on every run, std normalisation, float16.

### Slide 16: Plain nets begin to degrade between 20 and 32 layers

[~50 s] SAY: R1, the central result. Left is training error, right test error, against depth. The plain network is best at 14 layers. Then its training error climbs: 10.5 % at 32, 22 % at 56, and from 80 layers it barely learns — at 164 it is at chance. The ResNet goes the other way, down to 3 % training error. So, among the depths we tested, plain networks begin to degrade between 20 and 32 layers on CIFAR-10. Plain-20 has three seeds, 12.92 plus or minus 0.19 test error; plain-32 has one seed at 14.41. So this is an observed transition between tested depths, not a precisely measured critical depth. And because training error rises, it is degradation, not overfitting.
IF ASKED: The ±0.38 we quote elsewhere is ResNet-56's seed spread, not plain-20's. A finer depth grid and more seeds at 26–32 layers would pin the transition down.

### Slide 17: ResNet training error kept falling up to 164 layers

[~35 s] SAY: R2. In the matched 40-epoch sweep, with the same parameters as the failing plain nets, ResNet training error falls at every depth up to 164 layers. Separately, a 218-layer ResNet trained for 182 epochs reaches 0.01 % training error. That run had a longer budget and no plain-218 partner, so it shows that 218 layers train, but it cannot separate the effect of depth from the extra training. One more nuance: at 40 epochs, test error flattens around 10 % from depth 32 — deeper ResNets fit better, but their generalisation gap grows.

### Slide 18: Plain-net weight gradients explode rather than vanish

[~45 s] SAY: R5. This figure shows WEIGHT gradients: the norm of dL/dW for every layer, input on the left, log scale. Top row, at initialisation: ResNet weight gradients are flat. Plain weight gradients GROW toward the input — at depth 110 the first layers get about 300,000. Bottom row, after 40 epochs: the opposite — plain-110's first layers are down to 10 to the minus 4. On its own, a weight-gradient explosion does not prove that the activation gradients explode, because a weight gradient also depends on the layer's input. So on the next slide we check the activation gradients directly.

### Slide 19: Activation gradients tell the same story

[~45 s] SAY: Left: the spread of WEIGHT gradients across layers, largest divided by smallest. Right: the same for ACTIVATION gradients, dL/dx at every block output — the quantity in the chain-rule formula. Both say the same thing. In plain nets the spread grows exponentially with depth: at 164 layers the first block receives an activation gradient of about 400 million against 0.004 at the last block. In ResNets the spread stays below 74 at every depth. So with batch norm, the backward signal in plain nets does not vanish at initialisation — it explodes toward the input, and the layers live on wildly different scales. No single learning rate can suit all of them.
IF ASKED: Measured at initialisation only. The activation values come from rebuilding the initial networks on CPU with the same probe, seed and images; the weight gradients from that rebuild match the logged runs (ResNets exactly, plain within 9 %). The after-training activation gradients were recorded in the cloud but not exported, so our training-time claims use weight gradients. Consistent with Balduzzi et al. 2017 and Yang et al. 2019.

### Slide 20: Deep plain nets: first-layer weight gradients collapse

[~30 s] SAY: Over the whole run — and this is weight gradients again — the initial explosion disappears after warm-up. At depth 56, plain and ResNet then look alike. But plain-110's first-layer weight gradient stays about a thousand times smaller than ResNet-110's for the entire run, so those layers barely change. This is one seed per depth: an observation consistent with our explanation, not proof of cause.

### Slide 21: The same pattern on all three datasets

[~35 s] SAY: R3: does it hold on other datasets? Yes. Plain-110 fails on all three — 83, 96 and 80 % error — while ResNet-110 is best or near-best everywhere. What changes is when depth starts to hurt: on CIFAR-100 the plain net is already twice as bad at 56; on SVHN plain-56 is still fine. Means over three seeds.

### Slide 22: Why the datasets differ: degradation is about optimisation

[~30 s] SAY: Why? CIFAR-100 is the hardest fit, so any optimisation handicap costs accuracy at once. SVHN is easier; plain-56 still gets there, until 110 layers. SVHN is imbalanced, so we also report balanced error: plain-110 is at 90 % — it mostly predicts common digits. So degradation belongs to the optimisation; the dataset decides how early it bites.

### Slide 23: No tested alternative brought plain-56 near ResNet-56

[~40 s] SAY: R4: can other techniques do the shortcut's job? At depth 56, one change at a time. None of the alternatives we tested brought plain-56 near the ResNet's 9.9 %. The best was GELU at 18 %, then orthogonal init at 21. Clipping, Xavier, a lower learning rate and tanh were worse; GroupNorm and LayerNorm much worse; with no normalisation plain-56 learned nothing. Each variant is one setting and one seed, and plain-56 varies by 1.4 points between seeds, so only large differences count.

### Slide 24: What the tested alternatives did and did not show

[~30 s] SAY: The precise conclusion: under our depth-56 architecture and training settings, none of the evaluated alternatives matched the default ResNet. Further tuning might change individual results — for example a different clipping threshold or learning rate. The ResNet was robust to initialisation, clipping and activation. Without normalisation it diverged at learning rate 0.1, but we did not try a lower learning rate, so we cannot say residual networks are inherently incompatible with removing normalisation.

### Slide 25: In context: from the perceptron to ResNet

[~35 s] SAY: For context: the perceptron gets 72 % error on CIFAR-10; HOG features help classical models; a small 8-layer CNN reaches 15 %. The striking point: plain-56 is WORSE than that small CNN — degradation wastes the depth. Residual connections substantially improve things: ResNet-56 beats the matched plain-56, 9.9 versus 23.2 %, and ResNet-110 has the best results among these configurations on all three datasets. A small Vision Transformer, also residual, overfits when trained from scratch on small data.

### Slide 26: Demo: see degradation on a single image

[~30 s, or run the demo live] SAY: Our demo lets you pick plain or ResNet and a depth, then classify a validation image or your own. Plain-110 spreads its probability evenly — it is guessing; ResNet-110 is right about nine times in ten. We checked the demo reproduces the logged validation errors exactly.
IF RUNNING LIVE: python demo/app_gradio.py, open http://127.0.0.1:7860, pick a random validation image, then "Compare all models".

### Slide 27: So why do residual networks work?

[~40 s] SAY: Putting it together. In a deep plain net, the backward signal is a product of many Jacobians. With batch norm it does not vanish at initialisation — both activation and weight gradients explode toward the input, so layers live on scales about ten orders of magnitude apart. Later, the first-layer weight gradients of the deepest plain nets collapse, and training error rises. In a ResNet every factor contains the identity, all layers stay on a common scale, and training error falls with depth. Our answer: depth is not the problem — a badly conditioned backward signal is. This is our interpretation of correlational evidence, consistent with theory.

### Slide 28: What we confirmed, refined and added

[~25 s] SAY: To separate the paper from our work: we confirmed degradation and the ResNet fix, and reproduced the test errors closely. We refined the gradient claim: no vanishing at initialisation, but explosion — seen in both weight and activation gradients — and a later collapse of first-layer weight gradients. The smaller-responses claim holds only in part. The transition depth, the three datasets and the ablations are new, each with the limits we state.
IF ASKED (layer responses): plain-110's first block reaches std 538 vs ResNet-110 < 0.94; at depth 20 the ResNet's largest response is slightly larger (1.16 vs 1.12). See backup slides.

### Slide 29: Challenges, Limitations & Lessons Learned

[~45 s] SAY: Now the problems we hit. The biggest: deep plain nets have such large initial gradients that they overflow float16, and training stopped. We added a guard that measures the gradient in float32 first and switches that run to float32 — and we checked plain-110 also fails in float32, so precision is not what we call degradation. Our first threshold was wrong; plain-80 slipped through and diverged; we fixed it, re-ran it, and kept the failure on record. Also: a sleeping laptop killed cloud jobs, a tight budget, and some tooling bugs — all fixed and documented.

### Slide 30: Challenges, Limitations & Lessons Learned

[~35 s] SAY: Limitations, before you have to ask: a short schedule for most experiments, few seeds — one for every ablation — one depth for the ablations, no 1202-layer net, and the gradient evidence is correlational. What we learned: measure before you plan, gate before you spend, check that numerics aren't faking a result, treat failures as data, and protect the test set — an audit script checked every number on these slides.

### Slide 31: Conclusion & Key Takeaways

[~35 s] SAY: To conclude. Plain networks begin to degrade between the tested depths 20 and 32 on CIFAR-10, and fail at 110 layers on every dataset. ResNets with the same parameters keep lowering training error up to 164 layers, and a separate longer run shows 218 layers train fine. The gradients explain why: in plain nets, activation and weight gradients explode toward the input, and later the first layers stop receiving useful gradient. In our tests at depth 56, no alternative matched the shortcut. Final message: depth was never the enemy — a badly conditioned backward signal was. One "+ x" fixes it.

### Slide 32: References

[~5 s] SAY: Our references, in APA style.
IF ASKED: He et al. 2016a is the foundational paper; Veit et al. and He et al. 2016b support the gradient-path view; Balduzzi et al. and Yang et al. give the theory for exploding gradients in batch-normalised plain networks.

### Slide 33: Thank You

SAY: Thank you. We're happy to take questions — backup slides with every table, every failed run and the training details follow.


## Backup slides (for questions)

### Slide 34: Backup slides divider

Backup slides: not presented unless asked.

### Slide 35: What degradation looks like epoch by epoch

Backup slide. Here are the actual training curves, seed 0, with dashed training error and solid validation error; the learning rate drops at epochs 20 and 30.
At depth 20 the two families are almost the same. At 56 the plain net is behind from the very first epoch — the problem is in the optimisation from the start. At 110 the plain network's loss stays at about 2.3, which is the natural log of 10: it is guessing uniformly over ten classes for the whole run.

### Slide 36: Layer responses: the paper's claim holds only in part

Backup slide. The paper also claims that ResNets have smaller layer responses — the spread of each block's output — than plain nets. We measured this too.
At depth 110 it is very clear: plain-110's first block has a standard deviation of 538, while every ResNet-110 block stays below 1. But at depth 20 the ResNet's largest response is actually slightly larger, and at 56 they are about equal. So we reproduce this claim only in part, and we say so.

### Slide 37: The ranking holds on all three datasets

Backup slide. The full comparison across the three datasets, for questions. The ranking holds: ResNets best everywhere, then the small CNN, then HOG + SVM and the MLP, then the random forest, with the perceptron and the decision tree last. The only exception for plain-56 is SVHN, where 56 plain layers still train well enough to beat the small CNN.

### Slide 38: Every deviation from the paper, and why

If asked about differences from the paper: these are all documented, and plain and ResNet always share the same settings.

### Slide 39: Every failed run and attempt, on record

Every failure is reported in the project log and the report. The two diverged training runs are results, not hidden.

### Slide 40: Gate results in detail

Gate 5 is the key check that float16 is not what we are measuring as degradation: plain-110 also fails in float32.

### Slide 41: Timing test: why a T4, and what the project cost

The T4 is slower in float32 but cheaper per epoch in float16, which most runs used. The budget guard in the launcher refused any launch that could take the total over $24.

### Slide 42: CIFAR-10 depth sweep, all numbers (40 epochs)

Full numbers behind the depth charts. ± is the standard deviation of test error over three seeds.

### Slide 43: All ablations at depth 56 (CIFAR-10, 40 epochs)

Full ablation table. Remember the seed spread: plain sd 1.38, ResNet sd 0.38.

### Slide 44: Cross-dataset results with train, validation and test

Full cross-dataset numbers.

### Slide 45: Balanced and worst-class error

Per-class view, mainly for SVHN's class imbalance.

### Slide 46: Gradient heatmap during training, depth 56

Heatmap version of the per-layer gradients at depth 56.

### Slide 47: Loss curves, CIFAR-10

Loss curves behind the error curves.

### Slide 48: Per-layer weight-gradient spread at initialisation

Exact numbers behind the gradient-spread chart.

### Slide 49: Block-output (activation) gradients at initialisation

Activation-gradient numbers behind the right-hand chart on the activation-gradients slide.

### Slide 50: Code structure and how to reproduce

Where everything lives, and how the results can be regenerated.
