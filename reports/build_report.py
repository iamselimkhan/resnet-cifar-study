"""Build the final research report, reports/report.docx, from the collected results.

Every table is read from results/tables/*.csv (written by analysis/make_figures.py) and every figure from
results/figures/. Numbers quoted in the prose were copied from those files and are checked afterwards by
reports/audit_numbers.py. Nothing here trains or evaluates anything.

  python reports/build_report.py
"""
import csv
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
OUT = ROOT / "reports" / "report.docx"

doc = Document()
_fig_no, _tab_no = [0], [0]


# ---------------------------------------------------------------- helpers

def setup():
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.color.rgb = "Calibri", Pt(size), RGBColor(0x18, 0x4F, 0x95)
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.3)
        s.top_margin = s.bottom_margin = Cm(2.2)


def h1(t):
    doc.add_heading(t, level=1)


def h2(t):
    doc.add_heading(t, level=2)


def h3(t):
    doc.add_heading(t, level=3)


def p(text, italic=False, align=None, size=None, bold=False):
    """A paragraph. **bold** spans inside the text are rendered bold."""
    para = doc.add_paragraph()
    parts = text.split("**")
    for k, part in enumerate(parts):
        if part:
            r = para.add_run(part)
            r.bold = bold or (k % 2 == 1)
            r.italic = italic
            if size:
                r.font.size = Pt(size)
    if align:
        para.alignment = align
    return para


def bullets(items, style="List Bullet"):
    for it in items:
        para = doc.add_paragraph(style=style)
        parts = it.split("**")
        for k, part in enumerate(parts):
            if part:
                para.add_run(part).bold = (k % 2 == 1)


def eq(text):
    para = p(text, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    para.paragraph_format.space_before = Pt(4)
    return para


def box(label, text):
    """A labelled statement: 'Paper finding', 'Our result', 'Interpretation', 'Limitation'."""
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.6)
    r = para.add_run(label + ". ")
    r.bold = True
    r.font.color.rgb = RGBColor(0x18, 0x4F, 0x95)
    parts = text.split("**")
    for k, part in enumerate(parts):
        if part:
            para.add_run(part).bold = (k % 2 == 1)


def figure(name, caption, width=16):
    doc.add_picture(str(FIG / f"{name}.png"), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    _fig_no[0] += 1
    c = p(f"Figure {_fig_no[0]}. {caption}", italic=True, size=9.5)
    c.paragraph_format.space_after = Pt(10)
    return _fig_no[0]


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(rows, header, caption, widths=None):
    _tab_no[0] += 1
    c = p(f"Table {_tab_no[0]}. {caption}", italic=True, size=9.5)
    c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold, r.font.size = True, Pt(9)
        shade(cell, "DCE9F8")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return _tab_no[0]


def read(name):
    with open(TAB / f"{name}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def f2(x):
    """Format a csv value: blank/None -> '–', numbers to 2 decimals (3 significant digits if huge)."""
    if x in ("", "None"):
        return "–"
    try:
        v = float(x)
    except ValueError:
        return x
    if v.is_integer() and abs(v) < 1000 and "." not in x:
        return str(int(v))
    return f"{v:.3g}" if abs(v) >= 1e4 else f"{v:.2f}"


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ---------------------------------------------------------------- content

def title_page():
    for _ in range(5):
        doc.add_paragraph()
    p("Why Do Residual Networks Work?", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=24)
    p("An Experimental Investigation of Network Degradation, Gradient Propagation, and Deep Neural Network "
      "Trainability", align=WD_ALIGN_PARAGRAPH.CENTER, size=14)
    doc.add_paragraph()
    p("Deep Learning — Final Research Project Report", align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
    doc.add_paragraph()
    for line in ("[Student name]", "[Student ID]", "[Course name and code]", "[Supervisor / teacher]",
                 "[University, department]", "December 2026"):
        p(line, align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
    doc.add_paragraph()
    p("Foundational paper: K. He, X. Zhang, S. Ren, J. Sun, “Deep Residual Learning for Image Recognition”, "
      "CVPR 2016.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
    page_break()


def abstract():
    h1("Abstract")
    p("Plain convolutional networks become harder to train as they get deeper: beyond some depth, adding layers "
      "raises the training error itself. He et al. (2016) called this the degradation problem and showed that "
      "identity shortcuts (residual networks, ResNets) remove it. This project reproduces their CIFAR-10 "
      "experiment and then investigates why the shortcuts work. We trained 86 plain and residual networks of "
      "depth 8 to 218 on CIFAR-10, CIFAR-100 and SVHN with matched parameter counts, recorded the weight-gradient "
      "norm of every layer throughout training, ran one-factor-at-a-time ablations of normalisation, "
      "initialisation, gradient clipping, activation function and learning rate, and compared everything with "
      "classical machine-learning baselines, a multilayer perceptron, a small CNN and a small Vision Transformer. "
      "The test sets were used exactly once.")
    p("The paper's results were closely reproduced: with the full recipe, ResNet-20/32/44/56 reached 8.48 / 7.76 "
      "/ 7.35 / 7.60 % CIFAR-10 test error against the published 8.75 / 7.51 / 7.17 / 6.97 %. Under a shorter "
      "identical schedule for both families, plain networks were best at depth 14 and degraded from between "
      "depth 20 and 32 onwards: their training error rose from 8.65 % (depth 20) to 21.98 % (56) and 82.34 % "
      "(110). ResNets of the same depths kept improving their training error (down to 3.08 % at depth 164) and "
      "held a test error near 10 %. The same pattern appeared on all three datasets. Per-layer gradient tracking "
      "showed that, at initialisation, the gradients of deep plain batch-normalised networks grow towards the "
      "input — by a factor of 2.83e10 between the largest and smallest layer at depth 164 — whereas ResNet "
      "gradients stay within a factor of 137. No single alternative fix (other normalisation layers, "
      "initialisations, clipping, activations, a lower learning rate) brought plain-56 close to ResNet-56. We "
      "conclude that, in our setting, the shortcut's main effect is to keep the backward signal well-conditioned "
      "across depth, which plain networks with batch normalisation fail to do even though their gradients do not "
      "vanish.")
    p("**Keywords:** residual networks, degradation problem, gradient propagation, batch normalisation, "
      "network depth, CIFAR-10, CIFAR-100, SVHN, reproducibility")
    page_break()


def contents():
    h1("Contents")
    for line in ("1  Introduction and motivation", "2  Research questions and objectives",
                 "3  Background and theoretical foundations", "4  Related work",
                 "5  The original ResNet paper's method", "6  Our experimental method",
                 "7  Paper reproduction results", "8  Network-depth experiments (R1, R2)",
                 "9  Gradient analysis (R5)", "10  Alternative gradient-management methods and normalisation (R4)",
                 "11  Cross-dataset analysis (R3, R6)", "12  Comparison with traditional ML and other architectures",
                 "13  Statistical analysis", "14  Discussion", "15  Limitations", "16  Future work",
                 "17  Conclusion", "References", "Appendix A  Code structure and how to reproduce",
                 "Appendix B  Every run, including failures", "Appendix C  Additional results"):
        p(line).paragraph_format.space_after = Pt(1)
    p("How to read this report: statements are labelled where it matters as **Paper finding** (what He et al. "
      "reported), **Our result** (what we measured), **Interpretation** (our explanation) and **Limitation**. "
      "All error rates are percentages. Unless stated otherwise, “test error” is measured once on the official "
      "test set, “validation error” on a 5,000-image part held out from the official training set, and "
      "“training error” is the error on the augmented training batches of the last epoch.", italic=True)
    page_break()


def introduction():
    h1("1  Introduction and motivation")
    p("Depth is one of the main reasons deep networks work: each layer builds features out of the features "
      "below it. One would therefore expect a deeper network to be at least as good as a shallower one — a "
      "deeper network could, in principle, copy the shallower one and set its extra layers to the identity "
      "function. In practice this does not happen. He et al. (2016) showed that a 56-layer plain convolutional "
      "network has higher **training** error on CIFAR-10 than a 20-layer one. Because the training error rises, "
      "this is not overfitting: the optimiser simply fails to find a solution that is known to exist. They called "
      "this the **degradation problem** and solved it with residual networks, in which every pair of layers "
      "learns a correction F(x) that is added to its own input x.")
    p("ResNets became the standard building block of computer vision and, through the residual connections in "
      "Transformers, of most of deep learning. Yet the original paper leaves the cause of degradation open: it "
      "argues that vanishing gradients are unlikely to be the reason, because batch normalisation keeps the "
      "forward and backward signals at healthy magnitudes, and it conjectures that deep plain networks may have "
      "exponentially low convergence rates. This project treats image classification only as a test bed. The "
      "real subject is **trainability**: why depth makes plain networks hard to optimise, what identity shortcuts "
      "change, and whether other well-known fixes can do the same job.")


def objectives():
    h1("2  Research questions and objectives")
    p("The teacher set six requirements. Each is a research question of this report:")
    table([["R1", "At what depth do plain networks start to degrade?", "Section 8"],
           ["R2", "How deep can residual networks go before they stop improving?", "Section 8"],
           ["R3", "Do the results hold across datasets, and why or why not?", "Section 11"],
           ["R4", "Can other techniques (normalisation, initialisation, clipping, activations) fix "
                  "degradation?", "Section 10"],
           ["R5", "What do per-layer gradients show? (tracked and visualised)", "Section 9"],
           ["R6", "Use three datasets: CIFAR-10, CIFAR-100, SVHN", "Sections 6, 11"]],
          ["#", "Question", "Answered in"], "The teacher's requirements as research questions.", [1.2, 11.5, 3])
    p("Further objectives: (a) reproduce the paper's CIFAR-10 result faithfully and keep that reproduction "
      "separate from our extensions; (b) compare plain and residual networks fairly (same parameters, data, "
      "schedule and hardware); (c) compare against a Rosenblatt perceptron, a multilayer perceptron, HOG features "
      "with a support-vector machine, random forest and decision tree, a small CNN and a small Vision "
      "Transformer; (d) report every run, including failures, and use the test set once.")


def background():
    h1("3  Background and theoretical foundations")
    h2("3.1  Plain and residual blocks")
    p("A plain network computes each block's output directly from its input, x_{l+1} = H(x_l), where H is two "
      "3×3 convolutions with batch normalisation (BN) and ReLU. A residual block keeps the input and learns only "
      "a correction:")
    eq("x_{l+1} = ReLU( x_l + F(x_l, W_l) ),     F = BN ∘ conv ∘ ReLU ∘ BN ∘ conv")
    p("If the best mapping for a block is close to the identity, the residual block only has to drive F towards "
      "zero, which is easy (weight decay already pushes weights towards zero). The plain block has to learn the "
      "identity through two non-linear layers, which is hard.")
    h2("3.2  Backpropagation through depth")
    p("Back-propagation multiplies Jacobians. Ignoring the final ReLU, for a plain network the gradient reaching "
      "block l from block L is")
    eq("∂L/∂x_l = ∂L/∂x_L · ∏_{k=l}^{L−1} ∂H_k/∂x_k")
    p("and for a residual network")
    eq("∂L/∂x_l = ∂L/∂x_L · ∏_{k=l}^{L−1} ( I + ∂F_k/∂x_k )")
    p("In the plain product every factor can shrink or stretch the signal, so the product tends to vanish or "
      "explode exponentially with depth. In the residual product each factor contains the identity, so a direct "
      "path from the loss to every layer always exists. Expanding the product gives a sum over 2^(L−l) paths of "
      "different lengths (Veit et al., 2016) — one of which is the identity path that skips everything.")
    h2("3.3  Vanishing and exploding gradients, and the role of batch normalisation")
    p("Vanishing and exploding gradients were identified long before ResNets (Bengio et al., 1994; Glorot and "
      "Bengio, 2010). Careful initialisation (Glorot and Bengio, 2010; He et al., 2015; Saxe et al., 2014) and "
      "batch normalisation (Ioffe and Szegedy, 2015) keep the **forward** activations at a stable scale. He et al. "
      "(2016) therefore argued that their BN plain networks did not suffer from vanishing gradients. Later "
      "theory (Balduzzi et al., 2017; Yang et al., 2019) showed that batch normalisation in deep plain networks "
      "can instead make gradients **explode** at initialisation and become nearly uncorrelated across inputs "
      "(“shattered”). Section 9 tests this directly.")
    h2("3.4  Error, loss and the generalisation gap")
    p("Classification error is the percentage of wrong top-1 predictions. The loss is the cross-entropy "
      "−log p(y|x). Degradation is diagnosed from the **training** error: overfitting means low training error "
      "and high validation error; degradation means the training error itself is high. The generalisation gap "
      "is validation error minus training error.")


def related_work():
    h1("4  Related work")
    bullets([
        "**Deep residual learning** (He et al., 2016a) — the foundational paper: identity shortcuts, CIFAR-10 "
        "depth study, ImageNet results.",
        "**Identity mappings** (He et al., 2016b) — analyses the residual product above and moves BN/ReLU before "
        "the convolutions (pre-activation) to make the identity path completely clean; trains a 1001-layer "
        "network.",
        "**Highway networks** (Srivastava et al., 2015) — gated shortcuts, an earlier route to very deep "
        "networks.",
        "**Residual networks as ensembles** (Veit et al., 2016) — most gradient flows through short paths of "
        "the expanded residual sum.",
        "**Shattered gradients** (Balduzzi et al., 2017) and **mean-field theory of batch normalisation** (Yang "
        "et al., 2019) — gradients of deep BN plain networks explode or decorrelate at initialisation; "
        "shortcuts prevent this.",
        "**Normalisation and initialisation alternatives**: Group Normalisation (Wu and He, 2018), Layer "
        "Normalisation (Ba et al., 2016), Xavier/Glorot (2010), He (2015) and orthogonal (Saxe et al., 2014) "
        "initialisation, zero-initialised last BN scale in each residual block (Goyal et al., 2017), gradient "
        "clipping (Pascanu et al., 2013), GELU (Hendrycks and Gimpel, 2016).",
        "**Vision Transformer** (Dosovitskiy et al., 2021) — also a residual network (x + Attention(x), "
        "x + MLP(x)); used here as an “other architecture” comparison.",
        "**Classical baselines**: the perceptron (Rosenblatt, 1958), HOG features (Dalal and Triggs, 2005), "
        "support-vector machines (Cortes and Vapnik, 1995), random forests (Breiman, 2001).",
    ])


def paper_method():
    h1("5  The original ResNet paper's method (CIFAR-10)")
    box("Paper finding", "He et al. (2016a, Section 4.2) train networks of depth 6n+2 on CIFAR-10: a 3×3 "
        "convolution with 16 filters, then three stages of n blocks with 16, 32 and 64 filters on 32×32, 16×16 "
        "and 8×8 feature maps, global average pooling and a 10-way fully connected layer. When the stage changes, "
        "the shortcut subsamples and pads extra channels with zeros (option A), so it has no parameters and plain "
        "and residual networks have exactly the same number of weights. Training uses SGD with momentum 0.9, "
        "weight decay 1e-4, batch 128, learning rate 0.1 divided by 10 at 32k and 48k iterations, stopping at 64k "
        "iterations, on a 45k/5k train/validation split; augmentation is 4-pixel padding, a random 32×32 crop and "
        "horizontal flip; inputs have the per-pixel mean subtracted; weights use He initialisation; no dropout. "
        "ResNet-110 warms up at learning rate 0.01 for about 400 iterations.")
    table([["ResNet-20", "0.27M", "8.75"], ["ResNet-32", "0.46M", "7.51"], ["ResNet-44", "0.66M", "7.17"],
           ["ResNet-56", "0.85M", "6.97"], ["ResNet-110", "1.7M", "6.43 (best of 5); 6.61 ± 0.16 (mean)"]],
          ["Model", "Parameters", "Published test error (%)"],
          "Published CIFAR-10 results of He et al. (2016a, Table 6).", [4, 3, 8])
    box("Paper finding", "Plain-56 has higher training and test error than plain-20 (their Figure 6), while "
        "ResNet-56 is better than ResNet-20. The authors state that the degradation is “unlikely to be caused "
        "by vanishing gradients” because BN ensures non-zero forward variance and healthy backward gradient "
        "norms.")


def our_method():
    h1("6  Our experimental method")
    h2("6.1  Datasets")
    hdr, rows = read("cross_dataset")  # only to show it exists; counts below come from the split files
    table([["CIFAR-10", "10", "45,000 / 5,000", "10,000", "balanced (5,000 per class)", "yes"],
           ["CIFAR-100", "100", "45,000 / 5,000", "10,000", "balanced (500 per class)", "yes"],
           ["SVHN", "10", "65,931 / 7,326", "26,032", "imbalanced (about 3× between digits)", "no"]],
          ["Dataset", "Classes", "Train / validation", "Test", "Class balance", "Horizontal flip"],
          "Datasets and splits. All files were checked against their official MD5 checksums. The validation part "
          "is a stratified, fixed (seed 0) split of the official training set; SVHN's 531k “extra” images were "
          "not used.", [2.4, 1.5, 3.2, 1.6, 5, 2])
    p("**Why three datasets.** CIFAR-10 is the paper's own benchmark. CIFAR-100 uses the same kind of images but "
      "has ten times as many classes and a tenth of the images per class, so it tests whether a harder task "
      "changes the critical depth. SVHN (house-number digits) is a different domain with more training images; "
      "digits are not flipped. Normalisation statistics (per-pixel mean image, per-channel standard deviation) "
      "were computed from the training part only.")
    h2("6.2  Network architectures")
    p("One builder (models/cifar_resnet.py) creates both families with the paper's layout and option-A "
      "shortcuts, so **plain-N and ResNet-N have identical parameter counts**; the only difference is the “+ x”. "
      "A unit test checks the counts against the paper (e.g. 0.27M for depth 20, 0.85M for depth 56). Depths: "
      "8, 14, 20, 32, 44, 56, 80, 110, 164 and 218 (n = 1 … 36); our depth-164 network uses basic blocks, not "
      "the bottleneck blocks of He et al. (2016b). Ablation switches change the normalisation (BN / GroupNorm "
      "/ LayerNorm / none), activation (ReLU / GELU / tanh), initialisation (He / Xavier / orthogonal) and "
      "optional zero initialisation of each block's last BN scale.")
    h2("6.3  Training configurations: three budgets")
    table([["Paper reproduction (step 1)", "ResNet-20, 32, 44, 56, 218; CIFAR-10", "182 epochs (64k iterations)",
            "seed 0"],
           ["Depth sweep (step 2)", "plain + ResNet, depth 8–164; CIFAR-10", "40 epochs", "seeds 0–2 at depth 20 "
            "and 56, seed 0 elsewhere"],
           ["Cross-dataset (step 3)", "plain + ResNet, depth 20/56/110; CIFAR-100, SVHN", "40 epochs",
            "seeds 0–2"],
           ["Ablations (step 4)", "plain + ResNet-56, one change each; CIFAR-10", "40 epochs", "seed 0"],
           ["Vision Transformer", "6 blocks, width 192; CIFAR-10", "100 epochs, AdamW, cosine", "seed 0"],
           ["MLP, small CNN", "all three datasets", "40 epochs, lr 0.01", "seeds 0–2"],
           ["Classical (perceptron, HOG + SVM/RF/DT)", "all three datasets", "settings chosen on validation",
            "seed 0"]],
          ["Experiment", "Models and data", "Schedule", "Seeds"],
          "The three training budgets. Within each comparison, plain and residual networks get the identical "
          "schedule, data order and hardware (NVIDIA T4).", [4.2, 5.5, 3.6, 3.4])
    p("The 40-epoch schedule has the paper's shape (learning rate 0.1, divided by 10 at 50 % and 75 % of the "
      "iterations). Seeds 0, 1, 2 were fixed before any run; a seed changes only the initial weights and the "
      "data order, never the split.")
    h3("Deviations from the paper")
    bullets([
        "**Training set of 45,000 images** for every model (the validation part is never trained on).",
        "**Warm-up for every run**: 400 iterations at one tenth of the learning rate (the paper warms up only "
        "ResNet-110). Applied to plain and residual alike.",
        "**Inputs divided by the per-channel standard deviation** after the paper's per-pixel mean subtraction.",
        "**Mixed precision (float16, AMP)** for speed, with a guard: if any layer's weight-gradient norm at "
        "initialisation exceeds 10^3, the run trains in float32. This affected plain-80, plain-110 and "
        "plain-164 (Section 9 explains why). Gate 5 checked that AMP and float32 agree where both work "
        "(plain-56 after 5 epochs: 62.46 % vs 62.14 % validation error).",
    ])
    h2("6.4  Gradient instrumentation (R5)")
    p("Every run records a gradient **probe**: in float32, on one fixed batch of 256 training images, at "
      "iterations 0, 50, 100, 200, 400 and at the end of every epoch. For every weight tensor it stores the L2 "
      "norm, mean and maximum absolute value of the gradient and the weight norm; for every block it stores the "
      "standard deviation of each BN output (the paper's “layer responses”) and the gradient norm at the block "
      "output. The probe restores BN statistics and clears gradients afterwards, so it does not change training. "
      "A unit test checks it against hand-computed values on a tiny network.")
    h2("6.5  Integrity rules")
    bullets([
        "Model selection used the validation part only. The official test sets were read **once**, after all "
        "training had ended (results/summaries/test_eval.json, test_eval_baselines.json); classical baselines "
        "scored their validation-chosen setting on the test set once inside their job.",
        "Every run is logged, including diverged runs, which are reported as results (Appendix B).",
        "Five gates were passed before any long run: unit tests (14/14), smoke runs, kill-and-resume on the "
        "cloud, a ResNet-20 pilot, and an AMP-versus-float32 check.",
        "Compute: Modal cloud T4 GPUs. The whole project stayed under the self-imposed limit of $24.",
    ])


def reproduction():
    h1("7  Paper reproduction results")
    hdr, rows = read("reproduction_182ep")
    table([[f"ResNet-{r[1]}", f2(r[2]), f2(r[3]), f2(r[4]), f2(r[5])] for r in rows],
          ["Model", "Train error", "Validation error", "Test error (ours)", "Test error (paper)"],
          "Paper reproduction, CIFAR-10, full recipe (182 epochs), seed 0.", [3, 2.6, 3, 3.2, 3.2])
    figure("fig13_reproduction_vs_paper", "Our test error against the published test error, CIFAR-10, full "
           "recipe. ResNet-218 is our deepest network; the paper does not report this depth.", 12)
    box("Our result", "All four ResNets are within 0.63 points of the published error: ResNet-20 is 0.27 better, "
        "ResNet-32, 44 and 56 are 0.25, 0.18 and 0.63 worse. The ranking is not perfectly monotone in our run "
        "(ResNet-56 7.60 is worse than ResNet-44 7.35), whereas the paper's errors fall with depth.")
    box("Interpretation", "We therefore describe the reproduction as **close to** the paper, not identical. Each "
        "of our numbers is a single seed, and the paper itself reports a spread of ±0.16 for ResNet-110 over 5 "
        "runs; our own 40-epoch ResNet-56 has a test-error standard deviation of 0.38 over 3 seeds. Differences "
        "of a few tenths are within that seed-to-seed noise. The deviations in Section 6.3 (std normalisation, "
        "warm-up, mixed precision) may also shift results slightly.")
    box("Our result", "ResNet-218, trained with the same 182-epoch recipe, reached a training error of 0.01 % "
        "and a test error of 7.05 %, i.e. a residual network four times deeper than ResNet-56 still trains "
        "without any difficulty.")
    box("Limitation", "ResNet-110 was not trained with the full 182-epoch recipe (only in the 40-epoch sweep), "
        "and the 1202-layer network of the paper was not attempted, because of the compute budget.")


def depth():
    h1("8  Network-depth experiments (R1, R2)")
    hdr, rows = read("degradation_cifar10")
    byk = {(r[0], int(r[1])): r for r in rows}
    depths = sorted({int(r[1]) for r in rows})
    t = []
    for d in depths:
        pl, rs = byk[("plain", d)], byk[("ResNet", d)]
        sd = lambda r: f"{f2(r[5])} ± {f2(r[6])}" if r[6] not in ("", "None") else f2(r[5])
        t.append([d, r_or(pl[2]), f2(pl[3]), sd(pl), f2(rs[3]), sd(rs)])
    table(t, ["Depth", "Seeds", "Plain train", "Plain test", "ResNet train", "ResNet test"],
          "CIFAR-10, 40 epochs: training error (last epoch) and test error by depth. Mean ± standard deviation "
          "over seeds 0–2 where three seeds exist.", [1.6, 1.4, 3, 3.6, 3, 3.6])
    figure("fig1_degradation_cifar10", "Training error (left) and test error (right) against depth, CIFAR-10, "
           "40 epochs. Error bars: standard deviation over three seeds (depth 20 and 56).")
    h2("8.1  R1: the critical depth of plain networks")
    box("Our result", "Plain networks are best at depth 14 (training 8.44 %, test 12.38 %). From there, the "
        "**training** error rises with every step in depth: 8.65 % at 20, 10.53 % at 32, 15.96 % at 44, 21.98 % "
        "at 56, 61.32 % at 80, 82.34 % at 110 and 89.91 % at 164 — the last is essentially chance level for ten "
        "classes. The test error follows (12.92 → 14.41 → 18.82 → 23.23 → 59.50 → 82.93 → 89.77 %).")
    box("Interpretation", "Because the training error goes up, this is degradation and not overfitting. The "
        "depth-32 test error (14.41 %) lies about eight standard deviations above the depth-20 mean (12.92 ± "
        "0.19 %), so **degradation sets in between depth 20 and 32** under our schedule, becomes severe at "
        "56, and from depth 80 the plain networks barely learn at all. This matches the paper's observation that "
        "plain-56 is worse than plain-20, and locates the onset more precisely.")
    h2("8.2  R2: how deep residual networks can go")
    box("Our result", "ResNet training error falls steadily with depth, from 13.49 % at depth 8 to 3.08 % at "
        "depth 164. ResNet test error improves up to depth 32 and then stays between 9.75 % and 10.43 % up to "
        "depth 164. With the full 182-epoch recipe, ResNet-218 reached 7.05 % test error, the best of all our "
        "models (Section 7).")
    box("Interpretation", "Within the depths we could afford (up to 218 layers) we found **no depth at which "
        "residual networks degrade**: deeper always fitted the training data better. Under 40 epochs the extra "
        "capacity no longer improves the test error beyond about depth 32–56: the deeper ResNets fit the "
        "training set better but generalise similarly (Section 8.4). The paper reports that a 1202-layer ResNet "
        "trains but tests worse than ResNet-110 because of overfitting; we could not test that depth.")
    h2("8.3  Training curves")
    figure("fig2_training_curves_cifar10", "Training (dashed) and validation (solid) error per epoch, CIFAR-10, "
           "seed 0, depths 20, 56, 110. The learning rate drops at epochs 20 and 30.")
    figure("fig10_loss_curves_cifar10", "Training (dashed) and validation (solid) cross-entropy loss per epoch, "
           "CIFAR-10, seed 0.")
    p("The curves show the degradation as it happens. At depth 20 the two families are close. At depth 56 the "
      "plain network is slower from the first epoch and stays above the ResNet even after the learning-rate "
      "drops. At depth 110 the plain network's loss stays near log(10) ≈ 2.3 — the loss of guessing uniformly "
      "among ten classes — for almost the entire run, with a spike when the learning rate first drops, while "
      "ResNet-110 trains like ResNet-56.")
    h2("8.4  Overfitting and generalisation")
    figure("fig11_generalisation_gap_cifar10", "Generalisation gap (validation minus training error at the last "
           "epoch), CIFAR-10, 40 epochs.", 11)
    box("Our result", "For ResNets the gap grows with depth, from 1.55 points (depth 8) to 6.88 points "
        "(depth 164). For plain networks it shrinks from about 4 points at depth 14–32 to around zero at depth "
        "80–164.")
    box("Interpretation", "Deeper ResNets fit the training data better than they generalise — the usual "
        "capacity effect, which weight decay and augmentation keep moderate. Deep plain networks have a gap "
        "near zero not because they generalise well but because they **underfit**: they cannot fit even the "
        "training set. The training error here is measured on augmented batches during the last epoch, so the "
        "gap is approximate.")


def r_or(x):
    return f2(x)


def gradients():
    h1("9  Gradient analysis (R5)")
    p("The paper's claim to test was: BN plain networks degrade without vanishing gradients. All numbers in this "
      "section are **weight-gradient L2 norms** ‖∂L/∂W‖₂ per layer, measured by the probe on one fixed batch "
      "of 256 CIFAR-10 training images in float32 (seed 0).")
    figure("fig5_layer_gradients", "Weight-gradient norm of every layer, input on the left, at initialisation "
           "(top) and after 40 epochs (bottom), CIFAR-10. Log scale.")
    hdr, rows = read("gradient_spread_init")
    table([[r[0], r[1], f2(r[2]), f2(r[3]), f2(r[4]), r[5]] for r in rows],
          ["Net", "Depth", "Largest layer gradient", "Smallest", "Ratio largest/smallest", "Layer of largest"],
          "Spread of the per-layer weight-gradient norms at initialisation, CIFAR-10, seed 0.",
          [1.8, 1.4, 3.6, 2.4, 3.8, 2.8])
    figure("fig6_gradient_spread_init", "Ratio of the largest to the smallest per-layer gradient norm at "
           "initialisation, against depth. Log scale on both axes.", 11)
    h2("9.1  At initialisation: plain gradients explode toward the input")
    box("Our result", "In plain networks of depth ≥ 20 the largest weight gradient is always at **layer 2**, next "
        "to the input, and it grows exponentially with depth: 0.44 (depth 20), 3.15 (32), 16.07 (44), 246.70 "
        "(56), 6623 (80), 3.29e5 (110), 2.65e9 (164). The smallest gradient stays around 0.1 at every depth, so "
        "the ratio between layers grows from 5.6 (depth 20) to 2.83e10 (depth 164). In ResNets the largest "
        "gradient is at the output layer, is at most 26.81 at any depth, and the ratio is between 6.88 and "
        "137.40.")
    box("Interpretation", "This agrees with the paper on one point and adds to it on another. The plain "
        "gradients do **not vanish** — the paper is right that vanishing gradients are not the explanation in "
        "BN networks. But they are far from “healthy”: they **explode** toward the input, as predicted by the "
        "theory of Balduzzi et al. (2017) and Yang et al. (2019). With every layer receiving an update of a "
        "different order of magnitude, no single learning rate suits all layers: one that is safe for the "
        "early layers is far too small for the late ones, and vice versa. The residual product Π(I + ∂F/∂x) "
        "avoids this, because the identity term keeps every layer's gradient on the same scale as the output's.")
    h2("9.2  During and after training")
    figure("fig7_gradient_heatmap_56", "Weight-gradient norm of every layer (rows, input at the bottom) at every "
           "probe point (columns), plain-56 and ResNet-56, CIFAR-10, seed 0. One shared log colour scale.")
    figure("fig12_gradients_over_training", "Gradient norm of the first convolution and the final fully connected "
           "layer at every probe point, CIFAR-10, seed 0.")
    hdr, rows = read("gradients_over_training")
    table([[r[0], r[1], r[2], f"{r[3]} – {r[4]}", r[5], r[7]] for r in rows],
          ["Net", "Depth", "First conv at init", "First conv after warm-up (min – max)", "First conv at end",
           "fc layer (median)"],
          "Weight-gradient norm of the first convolution and the fully connected layer over training, CIFAR-10, "
          "seed 0 (probe points after iteration 400).", [1.8, 1.4, 2.6, 4.4, 2.6, 2.6])
    box("Our result", "The explosion is concentrated at the very start. By the first probe after initialisation "
        "(iteration 50), plain-56's first-layer gradient has fallen from 185 to 0.04, and after the warm-up it "
        "stays between 0.023 and 0.281 — the same range as ResNet-56's (0.038 to 0.521); the two heat maps look "
        "similar for the rest of training. Plain-110 is different: its first-layer gradient drops from 2.92e5 at "
        "initialisation to between 3.44e-6 and 2.16e-4 for the rest of training — two to four orders of "
        "magnitude below ResNet-110's first layer (0.046 to 0.453) — and the median gradient of its fully "
        "connected layer is also smaller (0.0694 vs 0.116).")
    box("Interpretation", "After the initial explosion, BN and the warm-up re-scale the network, and then the "
        "deep plain network's early layers receive almost no gradient: they effectively stop learning, which is "
        "consistent with plain-110's near-chance training error. So, during training, deep plain networks **do** "
        "end up with vanishing early-layer gradients — not at initialisation, as the classic story says, but as "
        "a consequence of how the optimisation goes. We describe this as an observation from one seed per depth, "
        "not as a proof of cause.")
    h2("9.3  Layer responses")
    figure("fig8_layer_responses", "Standard deviation of each block's second BN output after training (cf. He et "
           "al., Figure 7), CIFAR-10, seed 0. Log scale.")
    box("Paper finding", "ResNets have smaller layer responses than plain networks, which supports the idea that "
        "residual functions are closer to zero than non-residual ones.")
    hdr, rows = read("layer_responses")
    table([[r[0], r[1], r[2], r[3], r[4]] for r in rows],
          ["Net", "Depth", "Smallest block std", "Largest block std", "Block of largest"],
          "Layer responses after training (std of each block's second BN output), CIFAR-10, seed 0.",
          [2, 1.6, 3.4, 3.4, 3])
    box("Our result", "We reproduce this only partly. At depth 20 and 56 the responses of the two families are "
        "of similar size (largest 1.12 vs 1.16 and 0.963 vs 0.927); ResNet-56's smallest responses are lower "
        "than plain-56's (0.386 vs 0.51). The clear difference is at depth 110: plain-110's first block has a "
        "response standard deviation of 538, while every ResNet-110 block stays below 0.94.")
    box("Limitation", "Deep plain networks trained in float32 and the ResNets in float16 (Section 6.3). This is a "
        "confound in principle, but the probe itself always runs in float32, and Gate 5 showed that plain-110 "
        "trained in float32 still reaches only 89.62 % validation error after 5 epochs, so float16 is not the "
        "cause of the failure.")


def ablations():
    h1("10  Alternative gradient-management methods and normalisation (R4)")
    p("At depth 56 the plain network still trains but is clearly degraded (training error 21.98 % against "
      "3.93 % for ResNet-56), so this depth was chosen — from validation results only — for one-factor-at-a-time "
      "ablations. Each row changes exactly one thing from the default recipe (BN, ReLU, He initialisation, "
      "learning rate 0.1, no clipping).")
    hdr, rows = read("ablations_depth56")
    by = {}
    for r in rows:
        by.setdefault(r[0], {})[r[1]] = r
    t = []
    for s, d in by.items():
        pl, rs = d["plain"], d["ResNet"]
        cell = lambda r: (f"{f2(r[4])} / {f2(r[5])}" if r[3] not in ("", "None") else
                          ("diverged" if "diverged" in r[2] else "n/a"))
        t.append([s, cell(pl), cell(rs)])
    table(t, ["Setting", "Plain-56: val / test error", "ResNet-56: val / test error"],
          "Ablations at depth 56, CIFAR-10, 40 epochs. Default row: mean of 3 seeds (test-error sd 1.38 for "
          "plain, 0.38 for ResNet); all other rows: seed 0.", [6, 5, 5])
    figure("fig4_ablations_depth56", "Test error of every ablation, plain-56 (orange) and ResNet-56 (blue).", 15)
    h2("10.1  How we judge a difference")
    p("Ablation rows are single runs. The seed-to-seed standard deviation of the default recipe is 1.38 points "
      "for plain-56 and 0.38 for ResNet-56 (test error). We only call a change an effect if it moves the error "
      "by clearly more than about two of these standard deviations (≈ 3 points for plain, ≈ 1 point for "
      "ResNet); smaller differences are reported as “no clear effect”.")
    h2("10.2  Results")
    box("Our result — normalisation", "Normalisation is decisive, in both directions. Without any normalisation "
        "plain-56 learns nothing (90.00 %, chance) and ResNet-56 **diverged** in its first epoch at learning "
        "rate 0.1. GroupNorm and LayerNorm were much worse than BN for both families (plain 46.89 / 52.59 %, "
        "ResNet 20.76 / 18.36 % test error).")
    box("Our result — initialisation", "Xavier initialisation made plain-56 worse (31.69 %). Orthogonal "
        "initialisation (21.42 %) is within noise of the default (23.23 ± 1.38). For ResNet-56 neither "
        "changed anything clearly (9.84 %, 9.96 % against 9.90 ± 0.38).")
    box("Our result — gradient clipping", "Clipping the gradient norm at 1.0 made plain-56 worse (29.25 %) and "
        "had no clear effect on ResNet-56 (9.41 %).")
    box("Our result — activations", "GELU gave the best plain-56 of all ablations (18.01 % test, training error "
        "16.12 % vs 21.98 %) — a real improvement but still far from ResNet-56. tanh hurt both families (plain "
        "33.30 %, ResNet 18.99 %). GELU had no clear effect on ResNet-56 (9.44 %).")
    box("Our result — learning rate and zero-init", "A ten times smaller learning rate (0.01) made both worse "
        "(plain 32.60 %, ResNet 14.42 %). Zero-initialising each residual block's last BN scale (ResNet only) "
        "gave 11.64 %, slightly worse than the default in this single run.")
    box("Interpretation", "**No single alternative fix rescued plain-56.** The best one, GELU, closed about 40 % "
        "of the gap between plain-56 (23.23 %) and ResNet-56 (9.90 %). Clipping and a lower learning rate, the "
        "obvious remedies for exploding gradients, both made things worse: they slow every layer down, while the "
        "problem is that layers need very different step sizes. ResNets, in contrast, were robust to "
        "initialisation, clipping and activation — the shortcut makes the network insensitive to these choices. "
        "But ResNets were **not** robust to normalisation: without BN they diverged, so shortcuts and batch "
        "normalisation work together rather than as substitutes.")
    box("Limitation", "Each ablation is one seed at one depth with one setting per technique (for example, one "
        "clipping threshold, one group count for GroupNorm). A technique that failed here might help with "
        "tuning, a different depth or a longer schedule.")


def cross_dataset():
    h1("11  Cross-dataset analysis (R3, R6)")
    hdr, rows = read("cross_dataset")
    table([[r[0], r[1], r[2], r[3], f2(r[4]), f2(r[5]),
            f"{f2(r[6])} ± {f2(r[7])}" if r[7] not in ("", "None") else f2(r[6])] for r in rows],
          ["Dataset", "Net", "Depth", "Seeds", "Train", "Validation", "Test (mean ± sd)"],
          "Plain against ResNet at depth 20, 56 and 110 on all three datasets, 40 epochs.",
          [2.4, 1.8, 1.4, 1.4, 2, 2.4, 3.4])
    figure("fig3_cross_dataset", "Test error at depth 20, 56 and 110 on CIFAR-10, CIFAR-100 and SVHN (40 "
           "epochs; mean ± sd over seeds 0–2, except CIFAR-10 depth 110, seed 0 only).")
    box("Our result", "The pattern holds on all three datasets: ResNets improve or stay level with depth, plain "
        "networks degrade, and at depth 110 the plain networks fail on every dataset (test error 82.93 % on "
        "CIFAR-10, 96.21 % on CIFAR-100, 80.20 % on SVHN, against 9.75 %, 33.07 % and 3.40 % for ResNet-110). "
        "What changes between datasets is **where** the plain network starts to suffer: on CIFAR-100 plain-56 "
        "already has twice ResNet-56's error (63.43 % vs 33.60 %), whereas on SVHN plain-56 is still close to "
        "ResNet-56 (4.14 % vs 3.68 %).")
    box("Interpretation", "On CIFAR-100 the task is harder (100 classes, 450 training images per class), so the "
        "network needs more of its depth to work well, and an optimisation handicap shows up as a large error "
        "earlier. SVHN digits are easier to separate and the training set is larger, so a moderately deep plain "
        "network can still find a good solution; the failure at depth 110 is just as complete, however. This "
        "suggests that degradation is a property of the **optimisation of deep plain networks**, and the "
        "dataset mainly decides how much a given amount of degradation costs in accuracy.")
    h2("11.1  Class imbalance in SVHN")
    hdr, rows = read("balanced_error")
    sv = [r for r in rows if r[0] == "SVHN"]
    table([[r[1], r[2], r[3], f2(r[4]), f2(r[5]), f2(r[6])] for r in sv],
          ["Net", "Depth", "Seeds", "Test error", "Balanced test error", "Worst-class error"],
          "SVHN: plain test error against balanced error (the mean of the per-class errors) and the worst "
          "single digit's error. Mean over seeds.", [2, 1.5, 1.5, 3, 4, 3.5])
    p("Because SVHN is imbalanced, a model can look better than it is by doing well on the common digits. "
      "Balanced error is 0.2–0.3 points higher than plain error for every working model, and the ranking does "
      "not change. Plain-110's balanced error (89.80 %) is much worse than its plain error (80.20 %): it "
      "predicts mostly the most frequent digit. (CIFAR-10 and CIFAR-100 test sets are balanced, so there the "
      "two measures are equal.)")


def baselines():
    h1("12  Comparison with traditional ML and other architectures")
    p("These comparisons are not part of the reproduction. They put the plain/residual results in context. "
      "Classical methods ran on CPU; each chose its one hyper-parameter on the validation part from a grid fixed "
      "in advance (perceptron: number of epochs up to 50; SVM with RBF kernel: C ∈ {1, 10}; random forest of 300 "
      "trees: minimum leaf size ∈ {1, 5}; decision tree: maximum depth ∈ {5, 10, 15, 20, none}). HOG features "
      "use 9 orientations, 8×8-pixel cells and 2×2-cell blocks (324 numbers per image). The MLP has two hidden "
      "layers (1024, 512, ReLU); the small CNN has three stages of two 3×3 convolutions (32, 64, 128 filters) "
      "with max pooling and a 256-unit hidden layer.")
    hdr, rows = read("baselines")
    ds_order = ["CIFAR-10", "CIFAR-100", "SVHN"]
    methods = []
    for r in rows:
        if r[1] not in methods:
            methods.append(r[1])
    by = {(r[0], r[1]): r for r in rows}
    t = []
    for m in methods:
        line = [m, by[(ds_order[0], m)][2]]
        for d in ds_order:
            r = by[(d, m)]
            line.append(f"{f2(r[4])} ± {f2(r[5])}" if r[5] not in ("", "None") else f2(r[4]))
        t.append(line)
    table(t, ["Method", "Seeds (CIFAR-10)", "CIFAR-10", "CIFAR-100", "SVHN"],
          "Test error (%) of every method. Deep models: 40 epochs, mean ± sd over seeds; classical methods: one "
          "run. ResNet-110 on CIFAR-10 is seed 0 only.", [4, 2.6, 3.2, 3.2, 3.2])
    figure("fig9_baselines", "Test error of every method on the three datasets.")
    box("Our result", "On every dataset the ResNets are best, followed by the small CNN. HOG + SVM beats the MLP "
        "on CIFAR-10 (34.49 % vs 41.91 %), while the MLP is slightly better on CIFAR-100 (69.89 % vs 70.48 %) "
        "and SVHN (14.27 % vs 16.04 %). HOG + random forest comes next, and the decision tree and the perceptron "
        "are last on every dataset.")
    box("Interpretation", "The perceptron, a single linear layer on raw pixels, shows how far a linear model "
        "gets (72.05 % error on CIFAR-10). Hand-made HOG features help the classical models a lot, and an SVM on "
        "HOG is competitive with an MLP on raw pixels. Convolutions are the big step (small CNN 15.21 %). The "
        "most telling comparison for this project is plain-56 against the small CNN: on CIFAR-10 and CIFAR-100 "
        "the 56-layer plain network is **worse than an 8-layer CNN** (23.23 % vs 15.21 %; 63.43 % vs 44.10 %), "
        "because of degradation. With shortcuts, the same 56 layers give 9.90 % and 33.60 %.")
    box("Other architecture: Vision Transformer", "A small ViT (6 blocks, width 192, 4×4 patches, 1.8M "
        "parameters, trained from scratch for 100 epochs with AdamW) reached 18.64 % test error on CIFAR-10 with "
        "a training error of 0.07 %. It fits the training set completely but generalises worse than ResNet-20 "
        "(8.48 % with the full recipe), which is the known behaviour of Transformers trained from scratch on "
        "small datasets (Dosovitskiy et al., 2021). Its blocks are also residual (x + Attention(x)), so it "
        "trains without degradation at all.")


def statistics():
    h1("13  Statistical analysis")
    bullets([
        "**Seeds.** Principal comparisons use three fixed seeds (0, 1, 2): CIFAR-10 depth 20 and 56; all "
        "CIFAR-100 and SVHN runs at depth 20, 56, 110; MLP and small CNN. We report mean ± sample standard "
        "deviation (n = 3). With three seeds a standard deviation is itself uncertain, so we do not report "
        "p-values or confidence intervals; we use the spread only as a guide to which differences are clearly "
        "larger than seed-to-seed noise.",
        "**Size of the noise.** Test-error standard deviations range from 0.05 (small CNN, SVHN) to 1.73 "
        "(plain-110, CIFAR-100). Plain networks vary more than ResNets at the same depth (CIFAR-10 depth 56: "
        "1.38 vs 0.38), which is itself a sign that they are harder to optimise.",
        "**Effects we claim** are far larger than that noise: e.g. plain-56 against ResNet-56 on CIFAR-10 "
        "(23.23 ± 1.38 vs 9.90 ± 0.38), or the depth-110 failures (tens of points).",
        "**Single-seed results** (most of the depth sweep, all ablations, the reproduction, the ViT, classical "
        "baselines) are reported as such, and small differences between them are not interpreted.",
        "**Validation and test agree.** For CIFAR, test errors follow validation errors closely. On SVHN the "
        "test error of every convolutional network is about one point lower than its validation error (e.g. "
        "ResNet-56 4.51 % val, 3.68 % test), while the MLP and HOG models are slightly higher on test; the "
        "rankings are the same on both.",
    ])


def discussion():
    h1("14  Discussion")
    p("**Why do residual networks work?** Our measurements support the following account. (1) Depth by itself is "
      "not the problem: with shortcuts, 218 layers train to 0.01 % training error. (2) The problem is the "
      "optimisation of deep plain stacks: their training error rises with depth on all three datasets, and the "
      "onset (between 20 and 32 layers on CIFAR-10) is early. (3) The gradient evidence shows what goes wrong. "
      "With BN, plain gradients do not vanish at initialisation, as He et al. argued — but they explode toward "
      "the input, spreading over up to ten orders of magnitude between layers. After this the deep plain "
      "networks' early layers end up with tiny gradients and stop learning. (4) The shortcut fixes the "
      "conditioning of the backward pass: the identity term in Π(I + ∂F/∂x) keeps every layer's gradient at the "
      "scale of the output's, at every depth we tried.")
    p("**Separating paper, our results and interpretation.** The degradation of plain networks, the success of "
      "ResNets and the smaller layer responses of ResNets are **paper findings that we reproduced**. The location "
      "of the critical depth, the cross-dataset behaviour, the exploding-gradient measurements, the late "
      "vanishing of plain-110's early-layer gradients and the ablation results are **our extensions**. The causal "
      "story in the previous paragraph is **our interpretation**, consistent with — but not proven by — the "
      "measurements, and in line with the theory of Balduzzi et al. (2017) and Yang et al. (2019).")
    p("**What other methods can and cannot do.** Better activations (GELU) help a plain network somewhat; "
      "different initialisations, clipping and smaller learning rates do not. GroupNorm and LayerNorm are worse "
      "than BN here, and without normalisation neither family trains at learning rate 0.1. The shortcut is the "
      "only change that removed degradation, and it made the network insensitive to the other choices — except "
      "normalisation, which it still needs.")


def limitations():
    h1("15  Limitations")
    bullets([
        "**Shorter schedule.** Everything except the reproduction and the ViT used 40 epochs instead of 182. "
        "Plain and residual networks got the identical schedule, so the comparison is fair, but absolute errors "
        "are higher than the paper's, and a longer schedule might let some deep plain networks recover partly.",
        "**Few seeds.** Three seeds for the principal comparisons, one elsewhere (Section 13).",
        "**Ablations.** One depth (56), one setting per technique, one seed, no tuning per technique.",
        "**Depth range.** ResNet-110 was not trained with the full recipe and the 1202-layer network was not "
        "attempted, so the question “how deep can ResNets go before they overfit” is answered only up to 218 "
        "layers.",
        "**Precision.** Plain-80/110/164 trained in float32, everything else in float16 (checked by Gate 5).",
        "**Failed runs.** Two. Plain-80 first diverged in float16 because the float16 guard's threshold was too "
        "high; it was re-run in float32 with a lower threshold, and the failed run stays on record (Appendix B). "
        "ResNet-56 without normalisation diverged in its first epoch; this is reported as an ablation result.",
        "**Gradient probes** use one fixed batch of 256 images and record weight-gradient norms; they show "
        "correlation with failure, not a controlled causal test.",
        "**Image size and datasets.** Only 32×32 images; no ImageNet-scale experiments.",
    ])


def future():
    h1("16  Future work")
    bullets([
        "Train ResNet-110 and deeper (e.g. 1202) with the full recipe to find where residual networks stop "
        "improving and start to overfit.",
        "Add seeds 1–2 to the ablations and the CIFAR-10 sweep, and tune each alternative technique.",
        "Test pre-activation residual blocks (He et al., 2016b) and initialisation-based alternatives to "
        "normalisation, which aim to train deep networks without BN.",
        "Measure input-gradient correlations (“shattering”) directly, and run a controlled test of the "
        "conditioning explanation, e.g. per-layer learning rates for plain networks.",
        "A longer plain-network schedule, to see whether degradation is a slowdown or a permanent failure.",
    ])


def conclusion():
    h1("17  Conclusion")
    p("We reproduced the CIFAR-10 result of He et al. (2016) closely (ResNet-20 to 56 within 0.63 points of the "
      "published test errors) and extended it to depth 218, three datasets, per-layer gradient tracking, "
      "eleven ablation settings and nine comparison methods. Plain networks degrade from between 20 and 32 "
      "layers on CIFAR-10, and fail completely at 110 layers on all three datasets; residual networks of the "
      "same size kept improving up to 218 layers. The gradient measurements show that, with batch "
      "normalisation, deep plain networks suffer at initialisation not from vanishing but from exploding, "
      "badly conditioned gradients, and later from near-zero gradients in their early layers; identity "
      "shortcuts keep every layer's gradient on a common scale. None of the other techniques we tested matched "
      "the effect of the shortcut. Within the limits listed above, our answer to the title question is: "
      "residual networks work because the identity path keeps the backward signal well-conditioned at any "
      "depth, so the optimiser can train all layers together.")


REFERENCES = [
    "Ba, J. L., Kiros, J. R. and Hinton, G. E. (2016). Layer normalization. arXiv:1607.06450.",
    "Balduzzi, D., Frean, M., Leary, L., Lewis, J. P., Ma, K. W.-D. and McWilliams, B. (2017). The shattered "
    "gradients problem: if resnets are the answer, then what is the question? ICML 2017. arXiv:1702.08591.",
    "Bengio, Y., Simard, P. and Frasconi, P. (1994). Learning long-term dependencies with gradient descent is "
    "difficult. IEEE Transactions on Neural Networks, 5(2).",
    "Breiman, L. (2001). Random forests. Machine Learning, 45.",
    "Cortes, C. and Vapnik, V. (1995). Support-vector networks. Machine Learning, 20.",
    "Dalal, N. and Triggs, B. (2005). Histograms of oriented gradients for human detection. CVPR 2005.",
    "Dosovitskiy, A. et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. "
    "ICLR 2021. arXiv:2010.11929.",
    "Glorot, X. and Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural "
    "networks. AISTATS 2010.",
    "Goyal, P. et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. arXiv:1706.02677.",
    "He, K., Zhang, X., Ren, S. and Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level "
    "performance on ImageNet classification. ICCV 2015. arXiv:1502.01852.",
    "He, K., Zhang, X., Ren, S. and Sun, J. (2016a). Deep residual learning for image recognition. CVPR 2016. "
    "arXiv:1512.03385.",
    "He, K., Zhang, X., Ren, S. and Sun, J. (2016b). Identity mappings in deep residual networks. ECCV 2016. "
    "arXiv:1603.05027.",
    "Hendrycks, D. and Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415.",
    "Ioffe, S. and Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing "
    "internal covariate shift. ICML 2015. arXiv:1502.03167.",
    "Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, "
    "University of Toronto.",
    "Micikevicius, P. et al. (2018). Mixed precision training. ICLR 2018. arXiv:1710.03740.",
    "Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B. and Ng, A. Y. (2011). Reading digits in natural "
    "images with unsupervised feature learning. NIPS Workshop on Deep Learning and Unsupervised Feature "
    "Learning.",
    "Pascanu, R., Mikolov, T. and Bengio, Y. (2013). On the difficulty of training recurrent neural networks. "
    "ICML 2013. arXiv:1211.5063.",
    "Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in "
    "the brain. Psychological Review, 65(6).",
    "Saxe, A. M., McClelland, J. L. and Ganguli, S. (2014). Exact solutions to the nonlinear dynamics of "
    "learning in deep linear neural networks. ICLR 2014. arXiv:1312.6120.",
    "Srivastava, R. K., Greff, K. and Schmidhuber, J. (2015). Highway networks. arXiv:1505.00387.",
    "Veit, A., Wilber, M. and Belongie, S. (2016). Residual networks behave like ensembles of relatively "
    "shallow networks. NeurIPS 2016. arXiv:1605.06431.",
    "Wu, Y. and He, K. (2018). Group normalization. ECCV 2018. arXiv:1803.08494.",
    "Yang, G., Pennington, J., Rao, V., Sohl-Dickstein, J. and Schoenholz, S. S. (2019). A mean field theory "
    "of batch normalization. ICLR 2019. arXiv:1902.08129.",
]


def references():
    h1("References")
    for r in REFERENCES:
        para = p(r, size=10)
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)


def appendix():
    page_break()
    h1("Appendix A  Code structure and how to reproduce")
    table([["models/cifar_resnet.py", "Plain/residual CIFAR network builder (depth 6n+2, option-A shortcuts, "
            "ablation switches)"],
           ["models/baselines.py, models/vit.py", "MLP, small CNN, Vision Transformer"],
           ["training/data.py", "Loading, fixed splits, normalisation, GPU augmentation; cannot read the test "
            "set"],
           ["training/trainer.py", "Training loop, LR schedule and warm-up, AMP with float32 guard, gradient "
            "probe, checkpoint/resume, divergence detection"],
           ["training/classical.py", "Perceptron and HOG + SVM / RF / DT"],
           ["tests/test_core.py", "14 unit tests (Gate 1)"],
           ["experiments/runs.py", "Launcher on Modal: fixed run ids, budget guard, collect, one-time test "
            "evaluation"],
           ["analysis/make_figures.py", "Every figure and table in this report, from the collected files only"],
           ["reports/build_report.py", "Builds this document"],
           ["demo/app.py", "Desktop demonstration: choose a trained model and an image, see the prediction"],
           ["PROJECT_LOG.md", "Every decision, run and failure, in order"]],
          ["File", "Purpose"], "Code layout.", [5.5, 11])
    p("Reproduce the figures and tables from the collected results (no GPU needed):")
    p("python analysis/make_figures.py", italic=True)
    p("Re-run experiments (needs a Modal account): deploy with “modal deploy experiments/runs.py”, then "
      "“python experiments/runs.py launch <step>”, “status” and “collect”. Each run is identified by an id that "
      "contains every setting, e.g. cifar10-plain56-bn-relu-he-lr0.1-e40-s0.")

    h1("Appendix B  Every run, including failures")
    p("86 finished models from steps 1–4 and the ViT were evaluated on the test set; 18 MLP/CNN runs and 12 "
      "classical jobs also finished. Runs that did not finish:")
    table([["cifar10-plain80 … -e40-s0", "step 2", "diverged (float16)", "Init gradient 6623 was under the "
            "float16 guard's first threshold (1e4); 328 steps skipped, then non-finite weights. Threshold "
            "lowered to 1e3 and the run repeated in float32 (finished, 59.66 % val)."],
           ["cifar10-res56-none … -e40-s0", "step 4", "diverged", "ResNet-56 without normalisation, epoch 1, "
            "non-finite weights. A result, kept."],
           ["Gate 5 runs (5 epochs)", "gate", "plain-110 in float16 and ResNet-56 without normalisation "
            "(both precisions) diverged", "Found the float16 overflow of deep plain networks; led to the guard. "
            "Plain-110 in float32 finished (89.62 % val)."],
           ["smoke-cifar100/svhn-plain110", "gate 2", "diverged (float16)", "Every step skipped by the float16 "
            "loss scaler; same cause."]],
          ["Run", "Step", "Outcome", "Explanation"], "Runs that did not finish.", [4.5, 1.6, 3.4, 7])

    h1("Appendix C  Additional results")
    hdr, rows = read("balanced_error")
    table([[r[0], r[1], r[2], f2(r[4]), f2(r[5]), f2(r[6])] for r in rows if r[0] != "SVHN"],
          ["Dataset", "Net", "Depth", "Test error", "Balanced", "Worst class"],
          "Worst-class test error on CIFAR-10 and CIFAR-100 (balanced error equals test error there).",
          [2.6, 2, 1.6, 2.6, 2.6, 2.6])
    hdr, rows = read("generalisation_gap_cifar10")
    table([[r[0], r[1], r[2], f2(r[3]), f2(r[4])] for r in rows],
          ["Net", "Depth", "Seeds", "Gap (points)", "sd"], "Generalisation gap, CIFAR-10, 40 epochs.",
          [2.5, 2, 2, 3, 2])


def main():
    setup()
    title_page()
    abstract()
    contents()
    introduction()
    objectives()
    background()
    related_work()
    paper_method()
    our_method()
    reproduction()
    depth()
    gradients()
    ablations()
    cross_dataset()
    baselines()
    statistics()
    discussion()
    limitations()
    future()
    conclusion()
    references()
    appendix()
    doc.save(OUT)
    print("wrote", OUT.relative_to(ROOT), f"({_fig_no[0]} figures, {_tab_no[0]} tables)")


if __name__ == "__main__":
    main()
