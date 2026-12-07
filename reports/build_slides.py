"""Build the presentation, reports/slides.pptx, following the research story of the master prompt (Part 17).

Figures come from results/figures/, numbers from results/tables/*.csv (checked by reports/audit_numbers.py).
Each slide has speaker notes that explain what to say.

  python reports/build_slides.py
"""
import csv
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
OUT = ROOT / "reports" / "slides.pptx"

BLUE, ORANGE, INK, MUTED, BG = (RGBColor(0x2A, 0x78, 0xD6), RGBColor(0xEB, 0x68, 0x34), RGBColor(0x22, 0x22, 0x22),
                                RGBColor(0x6B, 0x6A, 0x66), RGBColor(0xFC, 0xFC, 0xFB))
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height


def read(name):
    with open(TAB / f"{name}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[1:]


def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    """lines: list of strings; '**x**' spans are bold, a leading '• ' makes a bullet line."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(size * 0.45)
        for k, part in enumerate(line.split("**")):
            if part:
                r = para.add_run()
                r.text = part
                r.font.size, r.font.color.rgb = Pt(size), color
                r.font.bold = bold or (k % 2 == 1)
                r.font.name = "Calibri"
    return tb


def new(title, kicker=None, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    if kicker:
        text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), [kicker.upper()], 12, BLUE, True)
    text(s, Inches(0.6), Inches(0.65), Inches(12.2), Inches(1.0), [title], 28, INK, True)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def pic(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(FIG / f"{name}.png"), x, y, w, h)


def sci(v):
    """3.44e-06 -> 3.4e-6, 0.0459 -> 0.046 (two significant digits, short exponent)."""
    x = float(v)
    if abs(x) < 1e-3:
        m, e = f"{x:.1e}".split("e")
        return f"{m}e{int(e)}"
    return f"{x:.2g}"


def footer(slide, txt):
    text(slide, Inches(0.6), Inches(6.95), Inches(12.2), Inches(0.4), [txt], 11, MUTED)


# ------------------------------------------------------------------ slides

def s_title():
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    text(s, Inches(0.8), Inches(2.0), Inches(11.7), Inches(1.2), ["Why Do Residual Networks Work?"], 44, INK, True)
    text(s, Inches(0.8), Inches(3.1), Inches(11.7), Inches(1.0),
         ["An experimental investigation of network degradation, gradient propagation and trainability"], 22, MUTED)
    text(s, Inches(0.8), Inches(4.6), Inches(11.7), Inches(1.6),
         ["[Student name]  ·  [Student ID]", "[Course]  ·  [Supervisor]  ·  [University]"], 18, INK)
    text(s, Inches(0.8), Inches(6.5), Inches(11.7), Inches(0.5),
         ["Based on He, Zhang, Ren, Sun — Deep Residual Learning for Image Recognition, CVPR 2016"], 13, MUTED)
    s.notes_slide.notes_text_frame.text = (
        "Introduce the topic: the 2016 ResNet paper, and our question — not just whether ResNets work, but why.")


def s_problem():
    s = new("Deeper plain networks get worse — even on the training set", "1 · The degradation problem",
            "Key idea: a deeper network can always copy a shallower one and set the extra layers to identity, so "
            "it should never be worse. Yet He et al. found plain-56 has higher TRAINING error than plain-20. "
            "Because training error rises, this is not overfitting — the optimiser fails. Residual blocks only "
            "learn a correction F(x) that is added to x, so 'do nothing' is easy.")
    text(s, Inches(0.6), Inches(1.8), Inches(6.4), Inches(4.8), [
        "• A deeper network could copy a shallower one and make the extra layers the identity — so it should "
        "never be worse.",
        "• He et al. (2016): plain-56 has **higher training error** than plain-20 on CIFAR-10.",
        "• Higher **training** error ⇒ not overfitting: the optimiser fails. They called it **degradation**.",
        "• Their fix: identity shortcuts — output = ReLU( x + F(x) ).",
        "• Open question in the paper: what causes degradation? They argue it is **not** vanishing gradients.",
    ], 19)
    box = s.shapes.add_shape(1, Inches(7.5), Inches(2.0), Inches(5.2), Inches(3.8))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xEE, 0xF4, 0xFC)
    box.line.color.rgb = BLUE
    text(s, Inches(7.8), Inches(2.2), Inches(4.7), Inches(3.5), [
        "**Our research questions**",
        "R1  When do plain networks start to degrade?",
        "R2  How deep can ResNets go?",
        "R3  Does it hold on other datasets?",
        "R4  Can other fixes replace shortcuts?",
        "R5  What do per-layer gradients show?",
        "R6  CIFAR-10, CIFAR-100, SVHN",
    ], 17)


def s_setup():
    s = new("Same networks, same data, same schedule — only the “+ x” differs", "Method",
            "Explain fairness: one builder makes both families with the paper's layout; option-A shortcuts have "
            "no parameters, so plain-N and ResNet-N have exactly the same weights. Three budgets: the full 182-epoch "
            "recipe only for the reproduction; 40 epochs for everything else so we could afford many depths. Test "
            "set used once, at the end; all choices were made on validation data.")
    text(s, Inches(0.6), Inches(1.8), Inches(12.2), Inches(5), [
        "• **Networks:** depth 6n+2 (8 … 218 layers), 16/32/64 filters, BN + ReLU, parameter-free shortcuts → "
        "plain-N and ResNet-N have identical parameter counts.",
        "• **Data:** CIFAR-10, CIFAR-100 (45k train / 5k validation), SVHN (65,931 / 7,326); official test sets "
        "used **once**, at the end.",
        "• **Paper reproduction:** full recipe, 182 epochs (64k iterations), ResNet-20 … 218.",
        "• **Depth study, cross-dataset, ablations:** 40-epoch schedule of the same shape, identical for both "
        "families; 3 seeds for the main comparisons.",
        "• **Gradient probe:** weight-gradient norm of every layer on one fixed batch, from iteration 0 to the end.",
        "• **Comparisons:** perceptron, HOG + SVM / random forest / decision tree, MLP, small CNN, Vision "
        "Transformer.",
        "• Cloud GPUs (NVIDIA T4) on Modal, total budget under $24; every run logged, failures included.",
    ], 18)


def s_repro():
    rows = read("reproduction_182ep")
    s = new("Reproduction: close to the paper", "Paper reproduction (182 epochs, seed 0)",
            "Our numbers are single runs; the paper reports ±0.16 spread over 5 runs for ResNet-110, and our own "
            "ResNet-56 varies by 0.38 between seeds. So differences of a few tenths are noise. Say 'close to', not "
            "'identical'. ResNet-218 is our own extra depth — it trains fine. ResNet-110 at 182 epochs and the "
            "1202-layer net were not run (budget).")
    pic(s, "fig13_reproduction_vs_paper", Inches(0.5), Inches(1.7), w=Inches(7.2))
    lines = ["**Test error, ours vs paper (%)**"]
    for r in rows:
        paper = r[5] if r[5] else "–"
        lines.append(f"ResNet-{r[1]}:   {float(r[4]):.2f}   vs   {paper}")
    lines += ["", "All within 0.63 points; single seed (our seed spread ≈ 0.4).",
              "ResNet-218: training error 0.01 %, test 7.05 %."]
    text(s, Inches(8.1), Inches(1.9), Inches(4.8), Inches(4.8), lines, 17)


def s_plain():
    rows = {(r[0], r[1]): r for r in read("degradation_cifar10")}
    s = new("Plain networks degrade from between 20 and 32 layers", "2 · Plain networks get deeper (R1)",
            "Read the left panel first: TRAINING error. Plain training error is lowest at depths 14–20, then climbs: "
            "by 56 it is 22 %, by 110 it is 82 %, by 164 it is chance. ResNets (blue) go the other way. Since "
            "training error rises, this is degradation, not overfitting.")
    pic(s, "fig1_degradation_cifar10", Inches(0.4), Inches(1.65), w=Inches(8.3))
    lines = ["**Plain, training error (%)**"]
    for d in ("14", "20", "32", "56", "110", "164"):
        lines.append(f"depth {d}:  {rows[('plain', d)][3]}")
    lines += ["", "Training error rises ⇒ **not overfitting**.", "CIFAR-10, 40 epochs."]
    text(s, Inches(9.0), Inches(1.9), Inches(4.0), Inches(5), lines, 17)


def s_curves():
    s = new("What degradation looks like during training", "2 · Plain networks get deeper",
            "Dashed = training error, solid = validation. At depth 20 plain and ResNet are close. At 56 the plain "
            "network is behind from the first epoch. At 110 the plain network's loss stays near 2.3 = log(10), "
            "i.e. it guesses — for the whole run.")
    pic(s, "fig2_training_curves_cifar10", Inches(0.7), Inches(1.7), w=Inches(11.9))
    footer(s, "CIFAR-10, seed 0, 40 epochs; the learning rate drops at epochs 20 and 30.")


def s_resnet():
    rows = {(r[0], r[1]): r for r in read("degradation_cifar10")}
    s = new("ResNets of the same depths keep improving", "3 · ResNets at the same depths (R2)",
            "Same parameters as the plain nets. Training error falls with every depth, to 3.08 % at 164 layers; "
            "with the full recipe ResNet-218 reaches 0.01 % training error. Test error levels off near 10 % "
            "under 40 epochs — deeper ResNets fit better but generalise similarly, so their gap grows (right). "
            "The plain gap goes to zero only because plain nets can't even fit the training set.")
    lines = ["**ResNet, training / test error (%)**"]
    for d in ("8", "20", "56", "110", "164"):
        r = rows[("ResNet", d)]
        lines.append(f"depth {d}:  {r[3]}  /  {float(r[5]):.2f}")
    lines += ["", "No depth at which ResNets degrade (up to 218).",
              "Generalisation gap grows with depth (right)."]
    text(s, Inches(0.6), Inches(1.9), Inches(5.0), Inches(5), lines, 17)
    pic(s, "fig11_generalisation_gap_cifar10", Inches(5.9), Inches(1.7), w=Inches(7.0))


def s_grad_init():
    rows = {(r[0], r[1]): r for r in read("gradient_spread_init")}
    s = new("Plain gradients do not vanish — they explode toward the input", "4 · Gradient evidence (R5)",
            "Top row: gradient norm of every layer at initialisation, input on the left. Plain (orange) gradients "
            "grow exponentially toward the input; ResNet (blue) stay flat. The paper is right that they don't "
            "vanish, but they are not healthy: layers differ by up to ten orders of magnitude, so no single "
            "learning rate suits all layers. This matches theory by Balduzzi et al. 2017 and Yang et al. 2019.")
    pic(s, "fig5_layer_gradients", Inches(0.4), Inches(1.65), w=Inches(8.4))
    p56, p164, r164 = rows[("plain", "56")], rows[("plain", "164")], rows[("ResNet", "164")]
    text(s, Inches(9.0), Inches(1.9), Inches(4.0), Inches(5), [
        "**Largest / smallest layer gradient at init**",
        f"plain-56:   {float(p56[4]):.0f}×",
        f"plain-164:  {float(p164[4]):.3g}×".replace("e+", "e"),
        f"ResNet-164: {float(r164[4]):.1f}×",
        "",
        "For every plain depth ≥ 20 the largest gradient is next to the input (layer 2).",
    ], 17)


def s_grad_train():
    rows = {(r[0], r[1]): r for r in read("gradients_over_training")}
    p110, r110 = rows[("plain", "110")], rows[("ResNet", "110")]
    s = new("…and then the early layers of deep plain nets stop learning", "4 · Gradient evidence (R5)",
            "Solid lines: first convolution; dotted: last (fc) layer. After the warm-up the explosion is gone. "
            "At depth 56 plain and ResNet then look alike. But plain-110's first layer gets a gradient around "
            "1e-5 to 1e-4 for the whole run, thousands of times smaller than ResNet-110's: those layers barely "
            "learn. One seed per depth — an observation, not proof of cause.")
    pic(s, "fig12_gradients_over_training", Inches(1.4), Inches(1.6), h=Inches(4.2))
    text(s, Inches(0.6), Inches(6.0), Inches(12.2), Inches(1.0), [
        f"First-layer gradient after warm-up — plain-110: {sci(p110[3])} to {sci(p110[4])};  ResNet-110: "
        f"{sci(r110[3])} to {sci(r110[4])}.  The shortcut term in Π(I + ∂F/∂x) keeps every layer on the output's scale."], 15)


def s_datasets():
    rows = {(r[0], r[1], r[2]): r for r in read("cross_dataset")}
    s = new("Same story on all three datasets", "5 · Three datasets (R3, R6)",
            "Pattern holds everywhere: plain fails at 110 on every dataset. What changes is how early it hurts: "
            "CIFAR-100 (harder, 100 classes) already doubles the error at 56; SVHN (easier, more data) is still "
            "fine at 56. So degradation is about optimisation; the dataset decides how costly it is.")
    pic(s, "fig3_cross_dataset", Inches(0.4), Inches(1.65), w=Inches(8.4))
    lines = ["**Test error at depth 56: plain vs ResNet (%)**"]
    for ds in ("CIFAR-10", "CIFAR-100", "SVHN"):
        lines.append(f"{ds}:  {float(rows[(ds, 'plain', '56')][6]):.2f}  vs  {float(rows[(ds, 'ResNet', '56')][6]):.2f}")
    lines += ["", "**At depth 110 (%)**"]
    for ds in ("CIFAR-10", "CIFAR-100", "SVHN"):
        lines.append(f"{ds}:  {float(rows[(ds, 'plain', '110')][6]):.2f}  vs  {float(rows[(ds, 'ResNet', '110')][6]):.2f}")
    text(s, Inches(9.0), Inches(1.9), Inches(4.1), Inches(5), lines, 16)


def s_ablations():
    s = new("No single alternative fix rescues plain-56", "6 · What other techniques can and cannot fix (R4)",
            "One change at a time at depth 56. Judge against seed noise: sd 1.38 for plain, 0.38 for ResNet. "
            "GELU helps plain-56 most (23.23 → 18.01) but is far from ResNet-56 (9.90). Clipping and a lower "
            "learning rate hurt. GroupNorm/LayerNorm worse than BN. Without any normalisation plain learns "
            "nothing and ResNet-56 diverged. ResNets ignore init/clip/activation, but still need BN.")
    pic(s, "fig4_ablations_depth56", Inches(0.4), Inches(1.65), w=Inches(7.6))
    text(s, Inches(8.3), Inches(1.9), Inches(4.7), Inches(5), [
        "**Plain-56 test error (%)**",
        "default 23.23 ± 1.38 (3 seeds)",
        "GELU 18.01  ·  orthogonal 21.42",
        "clipping 29.25  ·  Xavier 31.69",
        "lr 0.01: 32.60  ·  tanh 33.30",
        "GroupNorm 46.89  ·  LayerNorm 52.59",
        "no normalisation 90.00",
        "",
        "**ResNet-56:** 9.90 ± 0.38; robust to init, clipping, GELU; **diverged without BN**.",
    ], 16)


def s_baselines():
    s = new("Context: classical ML, simple networks and a Vision Transformer", "7 · Other architectures",
            "Perceptron = linear model on pixels. HOG features help classical models a lot. Convolutions are the "
            "big step. Key point: plain-56 is worse than the small 6-convolution CNN on CIFAR — degradation wastes the depth; "
            "with shortcuts the same 56 layers are best. The ViT is also residual; from scratch on small data it "
            "fits the training set perfectly but generalises worse than ResNets.")
    pic(s, "fig9_baselines", Inches(0.4), Inches(1.65), w=Inches(8.6))
    text(s, Inches(9.2), Inches(1.9), Inches(3.9), Inches(5), [
        "**CIFAR-10 test error (%)**",
        "perceptron 72.05",
        "HOG + SVM 34.49",
        "MLP 41.91 · small CNN 15.21",
        "plain-56 23.23",
        "ResNet-56 9.90",
        "",
        "**Vision Transformer** (1.8M params, 100 epochs): train 0.07, test 18.64 — overfits.",
    ], 16)


def s_answer():
    s = new("So why do residual networks work?", "Conclusion",
            "Separate clearly: degradation and ResNet success = paper findings we reproduced. Critical depth, "
            "cross-dataset, exploding/vanishing gradient measurements, ablations = our extensions. The causal "
            "story = our interpretation, consistent with theory but not proven.")
    text(s, Inches(0.6), Inches(1.8), Inches(12.2), Inches(5), [
        "• Depth is not the problem: with shortcuts, 218 layers train to 0.01 % training error.",
        "• Plain stacks degrade early (20–32 layers on CIFAR-10) and fail at 110 on all three datasets.",
        "• With BN, plain gradients don't vanish at init — they **explode toward the input** (up to 2.83e10 between "
        "layers); later, deep plain nets' early layers get almost no gradient.",
        "• The identity term in Π(I + ∂F/∂x) keeps **every layer's gradient on a common scale** at any depth.",
        "• Better activations help a little; other inits, clipping, lower LR, GN/LN do not. Shortcuts still need BN.",
        "",
        "**Answer (our interpretation):** shortcuts keep the backward signal well-conditioned, so all layers can "
        "be trained together.",
    ], 19)


def s_limits():
    s = new("Limitations", "Honest caveats",
            "Mention these before being asked. Biggest ones: 40-epoch schedule for most experiments, few seeds, "
            "single-seed ablations, deep plain nets in float32 vs others in float16 (checked by Gate 5).")
    text(s, Inches(0.6), Inches(1.8), Inches(12.2), Inches(5), [
        "• 40-epoch schedule for everything except the reproduction (identical for both families, so fair; absolute "
        "errors higher than the paper's).",
        "• 3 seeds for main comparisons, 1 seed for the depth sweep's other depths, the ablations and the "
        "reproduction.",
        "• Ablations: one depth, one setting per technique, no tuning.",
        "• ResNet-110 (full recipe) and ResNet-1202 not run — budget.",
        "• Plain-80/110/164 trained in float32, the rest in float16. Gate 5: plain-110 also fails in float32 "
        "(89.62 % val error after 5 epochs), so float16 is not what breaks it.",
        "• Two failed runs, both reported: plain-80 in float16 (repeated in float32) and ResNet-56 without "
        "normalisation (an ablation result).",
        "• Gradient probes show correlation with failure, not a controlled causal test.",
    ], 19)


def s_demo():
    s = new("Live demo", "Demonstration",
            "Run: python demo/app.py. Pick a validation image (never seen in training), choose plain or ResNet and "
            "a depth, show prediction and confidence. Then 'Compare all models' on the same image: plain-110 "
            "gives near-random answers (about 10 % per class); ResNet-110 is usually right (about 9 in 10 validation "
            "images) and confident — but it can also be confidently wrong, which is worth pointing out.")
    text(s, Inches(0.6), Inches(1.8), Inches(12.2), Inches(5), [
        "• python demo/app.py",
        "• Choose **plain** or **ResNet** and a depth (20, 56, 110) — CIFAR-10 models from the depth study.",
        "• Pick a validation image or open your own picture.",
        "• See the predicted class and confidence; **compare all models** on the same image.",
        "• Expect: plain-110 is close to guessing; ResNet-110 is right about 9 times in 10.",
    ], 20)


def main():
    for f in (s_title, s_problem, s_setup, s_repro, s_plain, s_curves, s_resnet, s_grad_init, s_grad_train,
              s_datasets, s_ablations, s_baselines, s_answer, s_limits, s_demo):
        f()
    for i, s in enumerate(prs.slides, 1):
        if i > 1:
            text(s, W - Inches(1.0), H - Inches(0.5), Inches(0.6), Inches(0.35), [str(i)], 11, MUTED,
                 align=PP_ALIGN.RIGHT)
    prs.save(OUT)
    print("wrote", OUT.relative_to(ROOT), f"({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
