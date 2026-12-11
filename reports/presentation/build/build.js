// Builds the ResNet study presentation. Run: node build.js <repo> <out.pptx>
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const Fi = require("react-icons/fi");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const NOTES = require("./notes.js");
const USED = new Set();
function withNotes(s, key) {
  const orig = s.addNotes.bind(s);
  s.addNotes = (t) => { if (NOTES[key]) USED.add(key); return orig(NOTES[key] || t); };
  return s;
}
const REPO = process.argv[2];
const OUT = process.argv[3];
const FIG = (f) => path.join(REPO, "results/figures", f);

// ---------- theme ----------
const HEX = {
  ink: "1C2430", navy: "14233A", white: "FFFFFF", tint: "F2F4F7",
  blue: "2A6FC9", orange: "DD6236", slate: "5B6B7F", teal: "1F8A7A", brick: "A63A2B", ice: "DCE8F8",
  grid: "E3E7ED", line: "C9D1DC", mutedOnDark: "AFC0D6",
};
const THEME = {
  name: "Residual Study",
  headFontFace: "Inter",
  bodyFontFace: "Inter",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.navy, lt2: HEX.tint,
    accent1: HEX.blue, accent2: HEX.orange, accent3: HEX.slate, accent4: HEX.teal,
    accent5: HEX.brick, accent6: HEX.ice, hlink: HEX.blue, folHlink: HEX.slate,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: "Inter", bodyFontFace: "Inter" };
pres.title = "Why Do Residual Networks Work?";
pres.author = "Khan Md Selim; Ali Md Rahmat";
pres.subject = "Deep Learning course project";
const C = pres.SchemeColor;
const INK = C.text1, NAVY = C.text2, WHITE = C.background1, TINT = C.background2;
const BLUE = C.accent1, ORANGE = C.accent2, SLATE = C.accent3, TEAL = C.accent4, BRICK = C.accent5, ICE = C.accent6;

const W = 13.333, H = 7.5, MX = 0.6, CW = W - 2 * MX;
const FOOT = "Why Do Residual Networks Work?   ·   Deep Learning   ·   Khan Md Selim & Ali Md Rahmat";

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "Content",
  background: { color: WHITE },
  objects: [
    { text: { text: FOOT, options: { x: MX, y: 7.0, w: 9, h: 0.3, fontSize: 9, color: SLATE, margin: 0 } } },
    { placeholder: { options: { name: "kicker", type: "body", x: MX, y: 0.36, w: 11, h: 0.32, fontSize: 12, bold: true, color: BLUE, charSpacing: 2, margin: 0, valign: "middle", align: "left" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.7, w: CW, h: 0.8, fontSize: 30, bold: true, color: INK, margin: 0, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.23, y: 7.0, w: 0.5, h: 0.3, fontSize: 9, color: SLATE, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "Dark",
  background: { color: NAVY },
  objects: [],
});

// ---------- helpers ----------
let N = 0; // animation-order counter per slide
const A = (order, fx, base) => `A${String(order).padStart(2, "0")}${fx}_${base}`;
function slideContent(kicker, title, section) {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  const dup = title.startsWith("Challenges, Limitations");
  return withNotes(s, dup ? kicker + "|" + title : title);
}
function tx(s, text, o) {
  s.addText(text, Object.assign({ isTextBox: true, fontSize: 15, color: INK, margin: 0, valign: "top", paraSpaceAfter: 4 }, o));
}
function card(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ x, y, w, h, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT, width: 0 } }, o));
}
const iconCache = {};
async function iconPng(name, color = "FFFFFF") {
  const key = name + color;
  if (!iconCache[key]) {
    const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Fi[name], { color: "#" + color, size: 256, strokeWidth: 2 }));
    const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
    iconCache[key] = "image/png;base64," + buf.toString("base64");
  }
  return iconCache[key];
}
// icon in a filled circle
function iconDot(s, name, x, y, d, fill, objName) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: objName ? objName + "_c" : undefined });
  const p = d * 0.26;
  s.addImage({ data: ICONS[name], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: objName ? objName + "_i" : undefined, altText: name.replace(/^Fi/, "") + " icon" });
}
const FIGSIZE = {
  "fig10_loss_curves_cifar10.png": [1820, 709], "fig11_generalisation_gap_cifar10.png": [938, 702],
  "fig12_gradients_over_training.png": [1820, 709], "fig13_reproduction_vs_paper.png": [1089, 630],
  "fig1_degradation_cifar10.png": [1499, 727], "fig2_training_curves_cifar10.png": [1820, 709],
  "fig3_cross_dataset.png": [1823, 709], "fig4_ablations_depth56.png": [1730, 835], "fig5_layer_gradients.png": [1820, 1114],
  "fig6_gradient_spread_init.png": [957, 702], "fig7_gradient_heatmap_56.png": [1915, 782], "fig8_layer_responses.png": [1820, 672],
  "fig9_baselines.png": [1958, 746],
};
// fit figure inside box, return placed rect
function fig(s, f, x, y, maxW, maxH, alt, objName, align = "center") {
  const [pw, ph] = FIGSIZE[f];
  let w = maxW, h = (maxW * ph) / pw;
  if (h > maxH) { h = maxH; w = (maxH * pw) / ph; }
  const px = align === "left" ? x : x + (maxW - w) / 2;
  s.addImage({ path: FIG(f), x: px, y, w, h, altText: alt, objectName: objName });
  return { x: px, y, w, h };
}
function chartBase(extra) {
  return Object.assign({
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    titleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, dataLabelFontSize: 10, legendFontSize: 11, titleFontSize: 12,
    valAxisTitleFontSize: 11, catAxisTitleFontSize: 11,
    catAxisLabelColor: SLATE, valAxisLabelColor: SLATE, dataLabelColor: INK, legendColor: INK, titleColor: INK,
    valAxisTitleColor: SLATE, catAxisTitleColor: SLATE,
    valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineColor: HEX.line, valAxisLineShow: false,
    showLegend: true, legendPos: "t", showTitle: true,
  }, extra);
}
function chip(s, text, x, y, w, fill, color = WHITE, objName, h = 0.34, fontSize = 11) {
  s.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.17, x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, color, fontSize, bold: true, align: "center", valign: "middle", margin: 0, objectName: objName });
}
function table(s, rows, o) {
  const hdr = rows[0].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, fontSize: o.fontSize || 12 } }));
  const body = rows.slice(1).map((r, i) => r.map((t) => {
    if (typeof t === "object") return { text: t.text, options: Object.assign({ fontSize: o.fontSize || 12, color: INK, fill: { color: i % 2 ? TINT : WHITE } }, t.options) };
    return { text: String(t), options: { fontSize: o.fontSize || 12, color: INK, fill: { color: i % 2 ? TINT : WHITE } } };
  }));
  s.addTable([hdr, ...body], Object.assign({ border: { type: "solid", pt: 0.5, color: HEX.grid }, margin: [0.04, 0.08, 0.04, 0.08], valign: "middle", fontFace: undefined }, o));
}

const ICONS = {};
const ICON_NAMES = ["FiLayers", "FiDatabase", "FiCpu", "FiActivity", "FiTrendingUp", "FiTrendingDown", "FiAlertTriangle", "FiCheckCircle",
  "FiGitBranch", "FiCloud", "FiShield", "FiTarget", "FiBarChart2", "FiZap", "FiSearch", "FiUsers", "FiBookOpen", "FiCode",
  "FiMonitor", "FiDollarSign", "FiClock", "FiRepeat", "FiXCircle", "FiSliders", "FiGrid", "FiEye", "FiHash", "FiLayout",
  "FiCrosshair", "FiCompass", "FiFlag", "FiAward", "FiImage", "FiMoon", "FiWifiOff", "FiDownloadCloud", "FiTool", "FiPercent",
  "FiHelpCircle", "FiMessageCircle", "FiUser", "FiStar", "FiPlusCircle", "FiArrowRight", "FiLock", "FiFileText", "FiServer", "FiFilter"];

// ======================================================================
async function build() {
  const deferred = [];
  for (const n of ICON_NAMES) ICONS[n] = await iconPng(n);

  // ---------------- 1. COVER ----------------
  pres.addSection({ title: "Opening" });
  {
    const s = withNotes(pres.addSlide({ masterName: "Dark", sectionTitle: "Opening" }), "cover");
    tx(s, "DEEP LEARNING  ·  COURSE PROJECT", { x: MX + 0.1, y: 0.75, w: 7.5, h: 0.35, fontSize: 13, bold: true, color: ICE, charSpacing: 3 });
    tx(s, "Why Do Residual Networks Work?", { x: MX + 0.1, y: 1.2, w: 7.6, h: 1.5, fontSize: 44, bold: true, color: WHITE, valign: "top", objectName: A(1, "fade", "title") });
    tx(s, "An experimental investigation of network degradation, gradient propagation and deep-network trainability on CIFAR-10, CIFAR-100 and SVHN",
      { x: MX + 0.1, y: 2.85, w: 7.2, h: 0.9, fontSize: 16, color: HEX.mutedOnDark, objectName: A(2, "fade", "sub") });
    const info = [
      ["Presented by", "KHAN MD SELIM"],
      ["Group members", "KHAN MD SELIM (20243120089)\nALI MD RAHMAT (20243120061)"],
      ["Group leader", "KHAN MD SELIM"],
      ["Teacher", "Zhou Yujue"],
      ["Subject", "Deep Learning"],
      ["Date", "10-12-2026"],
    ];
    const ix = MX + 0.1, iy = 4.15;
    const colW = 3.55;
    info.forEach(([k, v], i) => {
      const col = i % 2, row = Math.floor(i / 2);
      const x = ix + col * colW, y = iy + row * 0.85;
      s.addText([
        { text: k.toUpperCase(), options: { fontSize: 10, bold: true, color: ICE, charSpacing: 2, breakLine: true } },
        { text: v, options: { fontSize: 13, color: WHITE, bold: false } },
      ], { isTextBox: true, x, y, w: colW - 0.2, h: 0.8, margin: 0, valign: "top", objectName: A(3, "fade", "info" + i) });
    });
    // residual block motif (right)
    const bx = 9.35, bw = 2.2, bh = 0.62, gap = 0.28, top = 1.25;
    for (let i = 0; i < 6; i++) {
      const y = top + i * (bh + gap);
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y, w: bw, h: bh, rectRadius: 0.08, fill: { color: WHITE, transparency: 92 }, line: { color: HEX.mutedOnDark, width: 1 }, objectName: A(4, "fade", "blk" + i) });
      s.addText(i % 2 ? "BN  ·  ReLU" : "3×3 conv", { isTextBox: true, x: bx, y, w: bw, h: bh, fontSize: 12, color: HEX.mutedOnDark, align: "center", valign: "middle", margin: 0, objectName: A(4, "fade", "blkt" + i) });
    }
    // shortcuts: one per pair of layers
    for (let k = 0; k < 3; k++) {
      const y0 = top + k * 2 * (bh + gap) - 0.12, y1 = y0 + 2 * (bh + gap) - gap + 0.24;
      const xr = bx + bw + 0.35 + 0.0;
      s.addShape(pres.shapes.LINE, { x: bx + bw, y: y0, w: 0.35, h: 0, line: { color: BLUE, width: 2.5 }, objectName: A(5, "wipe", "sc" + k + "a") });
      s.addShape(pres.shapes.LINE, { x: xr, y: y0, w: 0, h: y1 - y0, line: { color: BLUE, width: 2.5 }, objectName: A(5, "wipe", "sc" + k + "b") });
      s.addShape(pres.shapes.LINE, { x: bx + bw, y: y1, w: 0.35, h: 0, line: { color: BLUE, width: 2.5, endArrowType: "triangle" }, objectName: A(5, "wipe", "sc" + k + "c") });
    }
    tx(s, "+ x", { x: bx + bw + 0.45, y: top + (bh + gap) - 0.1, w: 0.8, h: 0.4, fontSize: 16, bold: true, color: ICE, objectName: A(5, "fade", "plusx") });
    tx(s, "Based on He, Zhang, Ren & Sun (2016), Deep Residual Learning for Image Recognition, CVPR", { x: 8.6, y: 6.85, w: 4.2, h: 0.4, fontSize: 9, color: HEX.mutedOnDark, align: "right" });
    s.addNotes(`[~45 s] Good morning. Our project asks a simple question with a surprisingly deep answer: why do residual networks work?
We did not only check that ResNets work — the 2016 paper already showed that. We tried to measure WHY: why plain networks get worse as they get deeper, and what exactly the identity shortcut changes inside the network.
I am Khan Md Selim, the group leader; my partner is Ali Md Rahmat. Our teacher is Zhou Yujue, and this is our Deep Learning course project.
The picture on the right is our visual motif for the whole talk: a stack of layers, with blue shortcut arrows that add the input "x" back every two layers. Throughout the talk, ORANGE always means a plain network and BLUE always means a ResNet.`);
  }

  // ---------------- 2. WORK DISTRIBUTION ----------------
  {
    const s = slideContent("Team", "Project Work Distribution (50/50)", "Opening");
    const colW = (CW - 0.4) / 2, y0 = 1.75, hh = 4.45;
    const people = [
      { name: "KHAN MD SELIM", role: "Group Leader  ·  20243120089", color: NAVY, icon: "FiUser", items: [
        ["Planning", "research questions R1–R6, experiment roadmap, $25 budget plan"],
        ["Theory", "paper study and gradient maths (product of Jacobians)"],
        ["Cloud setup", "Modal GPU environment, timing test, budget guard"],
        ["Core code", "plain/ResNet model builder, trainer, gradient probe"],
        ["Experiments", "paper reproduction, depth sweep (R1, R2), gradient analysis (R5)"],
        ["Delivery", "presentation and speaker script"],
      ] },
      { name: "ALI MD RAHMAT", role: "Member  ·  20243120061", color: BLUE, icon: "FiUser", items: [
        ["Data", "dataset download and MD5 checks, stratified train/validation splits"],
        ["Quality", "unit tests and the five safety gates before full runs"],
        ["Experiments", "cross-dataset study (R3) and alternative-fix ablations (R4)"],
        ["Baselines", "perceptron, HOG + SVM / RF / DT, MLP, small CNN, ViT"],
        ["Analysis", "figures, tables and the number audit"],
        ["Delivery", "written report and the live demo apps"],
      ] },
    ];
    people.forEach((p, i) => {
      const x = MX + i * (colW + 0.4);
      card(s, x, y0, colW, hh, { objectName: A(1 + i, "fade", "card" + i) });
      iconDot(s, p.icon, x + 0.3, y0 + 0.3, 0.62, p.color, A(1 + i, "fade", "ic" + i));
      tx(s, p.name, { x: x + 1.1, y: y0 + 0.28, w: colW - 2.6, h: 0.38, fontSize: 18, bold: true, objectName: A(1 + i, "fade", "nm" + i) });
      tx(s, p.role, { x: x + 1.1, y: y0 + 0.66, w: colW - 2.6, h: 0.3, fontSize: 12, color: SLATE, objectName: A(1 + i, "fade", "rl" + i) });
      tx(s, "50%", { x: x + colW - 1.55, y: y0 + 0.22, w: 1.3, h: 0.75, fontSize: 34, bold: true, color: p.color, align: "right", objectName: A(1 + i, "fade", "pc" + i) });
      const runs = [];
      p.items.forEach(([k, v], j) => {
        runs.push({ text: k + ":  ", options: { bold: true, bullet: { indent: 14 }, color: INK } });
        runs.push({ text: v, options: { color: INK, breakLine: j < p.items.length - 1 } });
      });
      tx(s, runs, { x: x + 0.3, y: y0 + 1.25, w: colW - 0.6, h: hh - 1.45, fontSize: 14, paraSpaceAfter: 7, objectName: A(1 + i, "fade", "it" + i) });
    });
    // total bar
    const by = 6.42;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: by, w: CW / 2, h: 0.36, rectRadius: 0.05, fill: { color: NAVY }, line: { color: NAVY, width: 0 }, objectName: A(3, "wipe", "bar1") });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX + CW / 2, y: by, w: CW / 2, h: 0.36, rectRadius: 0.05, fill: { color: BLUE }, line: { color: BLUE, width: 0 }, objectName: A(3, "wipe", "bar2") });
    tx(s, "Total Work: 100% (50% + 50%)", { x: MX, y: by, w: CW, h: 0.36, fontSize: 13, bold: true, color: WHITE, align: "center", valign: "middle", objectName: A(3, "wipe", "bart") });
    s.addNotes(`[~45 s] The work was split exactly in half.
I (Selim) led the project: I planned the research questions and the budget, studied the paper and the maths, set up the cloud GPUs, wrote the model builder, trainer and gradient probe, and ran the reproduction, the depth sweep and the gradient analysis.
Ali handled the data pipeline and verification, the unit tests and safety gates, the cross-dataset and ablation experiments, all baselines, the figures and the number audit, the written report and the demo.
Both of us reviewed each other's work and every number in the report and slides.`);
  }

  // ---------------- 3. ROADMAP ----------------
  {
    const s = slideContent("Roadmap", "What this talk covers", "Opening");
    const steps = [
      ["FiHelpCircle", "The puzzle", "Why deeper plain networks train worse, and the residual idea"],
      ["FiTool", "Method", "Fair plain-vs-ResNet design, data, budget, safety gates"],
      ["FiBarChart2", "Results", "Reproduction, depth (R1, R2), gradients (R5), datasets (R3), fixes (R4), baselines"],
      ["FiAlertTriangle", "Honesty", "Challenges, limitations and lessons learned"],
      ["FiFlag", "Answer", "So why do residual networks work?"],
    ];
    const n = steps.length, sw = CW / n, y = 2.3;
    s.addShape(pres.shapes.LINE, { x: MX + sw / 2, y: y + 0.45, w: CW - sw, h: 0, line: { color: HEX.line, width: 2 }, objectName: A(1, "wipe", "ln") });
    steps.forEach(([ic, t, d], i) => {
      const cx = MX + i * sw + sw / 2;
      const col = i === 2 ? BLUE : i === 3 ? ORANGE : NAVY;
      iconDot(s, ic, cx - 0.45, y, 0.9, col, A(2 + i, "fade", "d" + i));
      tx(s, `0${i + 1}`, { x: cx - 1.1, y: y + 1.15, w: 2.2, h: 0.35, fontSize: 13, bold: true, color: SLATE, align: "center", objectName: A(2 + i, "fade", "n" + i) });
      tx(s, t, { x: cx - 1.15, y: y + 1.5, w: 2.3, h: 0.45, fontSize: 19, bold: true, align: "center", objectName: A(2 + i, "fade", "t" + i) });
      tx(s, d, { x: cx - 1.15, y: y + 2.0, w: 2.3, h: 1.4, fontSize: 13, color: SLATE, align: "center", objectName: A(2 + i, "fade", "x" + i) });
    });
    card(s, MX, 6.0, CW, 0.62, { fill: { color: ICE }, line: { color: ICE, width: 0 }, objectName: A(7, "fade", "k") });
    s.addText([
      { text: "Colour key used on every slide:   ", options: { bold: true, color: INK } },
      { text: "■ plain network", options: { color: ORANGE, bold: true } },
      { text: "      ", options: {} },
      { text: "■ residual network (ResNet)", options: { color: BLUE, bold: true } },
    ], { isTextBox: true, x: MX + 0.3, y: 6.0, w: CW - 0.6, h: 0.62, fontSize: 14, margin: 0, valign: "middle", objectName: A(7, "fade", "kt") });
    s.addNotes(`[~30 s] The talk has five parts. First the puzzle: why deeper plain networks train worse, and the residual idea. Then our method — how we made the comparison fair and safe on a small budget. Then the results, organised by the teacher's requirements R1 to R6. Then an honest section on challenges and limitations. And finally our answer to the title question.
Colour key: orange is always plain, blue is always ResNet.`);
  }

  // ---------------- 4. PUZZLE: deeper should not be worse ----------------
  pres.addSection({ title: "Background" });
  {
    const s = slideContent("Background  ·  the puzzle", "In theory, a deeper network should never be worse", "Background");
    // left diagram: shallow vs deep
    const lx = MX + 0.2, ly = 1.95;
    tx(s, "Shallow network", { x: lx, y: ly, w: 2.4, h: 0.35, fontSize: 14, bold: true, align: "center", objectName: A(1, "fade", "sh") });
    tx(s, "Deeper network", { x: lx + 3.0, y: ly, w: 2.4, h: 0.35, fontSize: 14, bold: true, align: "center", objectName: A(2, "fade", "dh") });
    const lab = ["layer 1", "layer 2", "layer 3"];
    lab.forEach((l, i) => {
      chip(s, l, lx + 0.2, ly + 0.55 + i * 0.62, 2.0, NAVY, WHITE, A(1, "fade", "s" + i), 0.46, 12);
    });
    const dl = ["layer 1", "layer 2", "layer 3", "identity", "identity"];
    dl.forEach((l, i) => {
      const isId = l === "identity";
      s.addText(l, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.17, x: lx + 3.2, y: ly + 0.55 + i * 0.62, w: 2.0, h: 0.46,
        fill: { color: isId ? WHITE : NAVY }, line: { color: isId ? BLUE : NAVY, width: 1.5, dashType: isId ? "dash" : "solid" },
        color: isId ? BLUE : WHITE, fontSize: 12, bold: true, align: "center", valign: "middle", margin: 0, objectName: A(isId ? 3 : 2, "fade", "d" + i) });
    });
    tx(s, "same copied layers\n+ extra layers that do nothing", { x: lx + 2.95, y: ly + 3.7, w: 2.5, h: 0.6, fontSize: 12, color: SLATE, align: "center", objectName: A(3, "fade", "dc") });
    // right: argument cards
    const rx = 7.0, rw = MX + CW - rx;
    const pts = [
      ["FiCopy", "The construction argument", "Take a trained shallow network, copy its layers, and make every extra layer the identity function. The deeper network now computes exactly the same thing."],
      ["FiTarget", "What it implies", "A deeper network's best solution is at least as good as the shallower one's. Its training error should never be higher."],
      ["FiHelpCircle", "The question", "So if a deeper network trains worse, the solution exists but the optimiser cannot find it. Why?"],
    ];
    pts.forEach(([ic, h, b], i) => {
      const y = 1.95 + i * 1.55;
      card(s, rx, y, rw, 1.35, { objectName: A(4 + i, "fade", "c" + i) });
      iconDot(s, ic === "FiCopy" ? "FiLayers" : ic, rx + 0.25, y + 0.3, 0.6, i === 2 ? ORANGE : BLUE, A(4 + i, "fade", "i" + i));
      tx(s, [{ text: h, options: { bold: true, fontSize: 16, breakLine: true } }, { text: b, options: { fontSize: 13, color: INK } }],
        { x: rx + 1.05, y: y + 0.17, w: rw - 1.3, h: 1.1, objectName: A(4 + i, "fade", "t" + i) });
    });
    s.addNotes(`[~60 s] Start with a thought experiment. Take a trained shallow network. Build a deeper one by copying its layers and adding extra layers that just pass their input through — the identity function. The deeper network computes exactly the same function, so it has exactly the same error.
That means: whatever the shallow network can do, the deeper network can do too. Its best possible training error can never be higher.
So if we ever see a deeper network with HIGHER training error, the problem is not capacity — a good solution exists. The problem is that gradient descent cannot find it. That is the puzzle this whole project is about.`);
  }

  // ---------------- 5. DEGRADATION ----------------
  {
    const s = slideContent("Background  ·  the degradation problem", "In practice, deeper plain networks train worse", "Background");
    // two big stat cards
    const sx = MX, sw = 3.6, sy = 1.9;
    [["plain-20", "8.65%", "training error"], ["plain-56", "21.98%", "training error"]].forEach(([n, v, l], i) => {
      const y = sy + i * 2.15;
      card(s, sx, y, sw, 1.9, { fill: { color: ORANGE, transparency: 88 }, line: { color: ORANGE, width: 0, transparency: 100 }, objectName: A(1 + i, "fade", "sc" + i) });
      tx(s, n, { x: sx + 0.3, y: y + 0.2, w: sw - 0.6, h: 0.35, fontSize: 15, bold: true, color: INK, objectName: A(1 + i, "fade", "sn" + i) });
      tx(s, v, { x: sx + 0.3, y: y + 0.55, w: sw - 0.6, h: 0.85, fontSize: 48, bold: true, color: ORANGE, objectName: A(1 + i, "fade", "sv" + i) });
      tx(s, l + " (CIFAR-10, 40 epochs, 3 seeds)", { x: sx + 0.3, y: y + 1.4, w: sw - 0.4, h: 0.35, fontSize: 11, color: SLATE, objectName: A(1 + i, "fade", "sl" + i) });
    });
    tx(s, "Our own measurement; He et al. (2016) report the same effect.", { x: sx, y: 6.25, w: sw, h: 0.4, fontSize: 11, color: SLATE, objectName: A(2, "fade", "src") });
    const rx = sx + sw + 0.5, rw = MX + CW - rx;
    const rows = [
      ["FiTrendingUp", ORANGE, "Training error goes UP with depth", "56 layers are 2.5× worse than 20 layers on the data they were trained on."],
      ["FiXCircle", SLATE, "So it is not overfitting", "Overfitting means low training error and high test error. Here the training error itself rises."],
      ["FiXCircle", SLATE, "And not a lack of capacity", "By the construction argument, the 56-layer net can represent everything the 20-layer net can."],
      ["FiAlertTriangle", NAVY, "It is an optimisation failure", "He et al. call this the degradation problem. Their paper argues it is not caused by vanishing gradients and leaves the real cause open."],
    ];
    rows.forEach(([ic, col, h, b], i) => {
      const y = 1.9 + i * 1.12;
      iconDot(s, ic, rx, y + 0.08, 0.58, col, A(3 + i, "fade", "ri" + i));
      tx(s, [{ text: h, options: { bold: true, fontSize: 16, breakLine: true } }, { text: b, options: { fontSize: 13, color: SLATE } }],
        { x: rx + 0.85, y: y, w: rw - 0.85, h: 1.0, objectName: A(3 + i, "fade", "rt" + i) });
    });
    s.addNotes(`[~60 s] And this is exactly what happens. In our own runs on CIFAR-10, a 20-layer plain network reaches 8.65 % training error, while a 56-layer plain network is stuck at 21.98 % — two and a half times worse, averaged over three seeds.
Note it is TRAINING error. So this is not overfitting — an overfitting model would be good on training data. And it is not a lack of capacity, because of the construction argument.
He et al. named this the degradation problem. Importantly, their paper argues that it is NOT caused by vanishing gradients, because batch normalisation keeps the signals at healthy sizes, and leaves the true cause open. Testing that claim is one of our goals.`);
  }

  // ---------------- 6. RESIDUAL IDEA ----------------
  {
    const s = slideContent("Background  ·  the fix", "The residual idea: learn a correction, not a whole mapping", "Background");
    const colW = (CW - 0.5) / 2;
    const drawBlock = (x, residual, ord) => {
      const col = residual ? BLUE : ORANGE;
      const cx = x + 1.2, bw = 2.6;
      const items = ["x", "3×3 conv  →  BN  →  ReLU", "3×3 conv  →  BN", residual ? "⊕" : "", "ReLU", "output"];
      let y = 2.35;
      tx(s, "x", { x: cx, y: y, w: bw, h: 0.35, fontSize: 18, bold: true, align: "center", objectName: A(ord, "fade", "x" + residual) });
      s.addShape(pres.shapes.LINE, { x: cx + bw / 2, y: y + 0.38, w: 0, h: 0.32, line: { color: HEX.slate, width: 1.5, endArrowType: "triangle" }, objectName: A(ord, "fade", "a1" + residual) });
      chip(s, items[1], cx, y + 0.72, bw, col, WHITE, A(ord, "fade", "b1" + residual), 0.5, 13);
      s.addShape(pres.shapes.LINE, { x: cx + bw / 2, y: y + 1.24, w: 0, h: 0.3, line: { color: HEX.slate, width: 1.5, endArrowType: "triangle" }, objectName: A(ord, "fade", "a2" + residual) });
      chip(s, items[2], cx, y + 1.56, bw, col, WHITE, A(ord, "fade", "b2" + residual), 0.5, 13);
      let yy = y + 2.08;
      if (residual) {
        s.addShape(pres.shapes.LINE, { x: cx + bw / 2, y: yy, w: 0, h: 0.22, line: { color: HEX.slate, width: 1.5 }, objectName: A(ord, "fade", "a3" + residual) });
        s.addShape(pres.shapes.OVAL, { x: cx + bw / 2 - 0.22, y: yy + 0.22, w: 0.44, h: 0.44, fill: { color: WHITE }, line: { color: BLUE, width: 2 }, objectName: A(ord + 1, "fade", "plus") });
        tx(s, "+", { x: cx + bw / 2 - 0.22, y: yy + 0.2, w: 0.44, h: 0.44, fontSize: 20, bold: true, color: BLUE, align: "center", valign: "middle", objectName: A(ord + 1, "fade", "plust") });
        // shortcut path
        const sx2 = cx + bw + 0.45;
        s.addShape(pres.shapes.LINE, { x: cx + bw / 2 + 0.25, y: y + 0.18, w: sx2 - (cx + bw / 2 + 0.25), h: 0, line: { color: BLUE, width: 2.5 }, objectName: A(ord + 1, "wipe", "s1") });
        s.addShape(pres.shapes.LINE, { x: sx2, y: y + 0.18, w: 0, h: yy + 0.44 - (y + 0.18), line: { color: BLUE, width: 2.5 }, objectName: A(ord + 1, "wipe", "s2") });
        s.addShape(pres.shapes.LINE, { x: cx + bw / 2 + 0.22, y: yy + 0.44, w: sx2 - (cx + bw / 2 + 0.22), h: 0, line: { color: BLUE, width: 2.5, beginArrowType: "triangle" }, objectName: A(ord + 1, "wipe", "s3") });
        tx(s, "identity\nshortcut", { x: sx2 + 0.1, y: y + 0.9, w: 1.1, h: 0.6, fontSize: 12, bold: true, color: BLUE, objectName: A(ord + 1, "fade", "sl") });
        yy += 0.66;
      }
      s.addShape(pres.shapes.LINE, { x: cx + bw / 2, y: yy, w: 0, h: 0.28, line: { color: HEX.slate, width: 1.5, endArrowType: "triangle" }, objectName: A(ord, "fade", "a4" + residual) });
      tx(s, "ReLU  →  output", { x: cx, y: yy + 0.3, w: bw, h: 0.35, fontSize: 14, bold: true, align: "center", objectName: A(ord, "fade", "o" + residual) });
    };
    [false, true].forEach((r, i) => {
      const x = MX + i * (colW + 0.5);
      card(s, x, 1.75, colW, 4.15, { fill: { color: r ? BLUE : ORANGE, transparency: 92 }, line: { color: WHITE, width: 0, transparency: 100 }, objectName: A(1 + i * 2, "fade", "bg" + i) });
      tx(s, r ? "Residual block (ResNet)" : "Plain block", { x: x + 0.3, y: 1.9, w: colW - 0.6, h: 0.4, fontSize: 17, bold: true, color: r ? BLUE : ORANGE, objectName: A(1 + i * 2, "fade", "h" + i) });
      drawBlock(x, r, 1 + i * 2);
    });
    // formulas
    const fy = 6.05;
    tx(s, [{ text: "Plain:  ", options: { bold: true, color: ORANGE } }, { text: "the two layers must learn the whole mapping  H(x) = F(x)", options: {} }],
      { x: MX, y: fy, w: colW, h: 0.6, fontSize: 14, objectName: A(5, "fade", "f1") });
    tx(s, [{ text: "ResNet:  ", options: { bold: true, color: BLUE } }, { text: "they only learn the correction  F(x) = H(x) − x.  Doing nothing is easy: F = 0.", options: {} }],
      { x: MX + colW + 0.5, y: fy, w: colW, h: 0.6, fontSize: 14, objectName: A(5, "fade", "f2") });
    s.addNotes(`[~60 s] Here is the fix proposed by He et al. On the left, a plain block: two 3×3 convolutions with batch norm and ReLU. These two layers have to learn the whole mapping H(x).
On the right, the residual block: exactly the same layers, but the input x is added back before the final ReLU. Now the layers only have to learn a correction F(x) = H(x) − x.
Why does that help? If the best thing a block can do is nothing — the identity from our thought experiment — a ResNet just sets F to zero. A plain block would have to learn the identity through two non-linear layers, which is hard.
Our shortcut is "option A": identity, with zero-padding when the number of channels grows. It has no parameters, so plain and ResNet versions of the same depth have EXACTLY the same weights. In our code, the only difference is one line: out = out + shortcut(x).`);
  }

  // ---------------- 7. GRADIENT MATH ----------------
  {
    const s = slideContent("Background  ·  the hypothesis", "Why the shortcut should help the backward signal", "Background");
    const colW = (CW - 0.5) / 2, y0 = 1.8, hh = 2.65;
    const sides = [
      { r: false, title: "Plain network", f: "∂L/∂x₀  =  ∂L/∂x_L  ·  ∏ᵢ  ∂Fᵢ/∂x", t: "A product of L Jacobians. If their typical size is a bit above or below 1, the product grows or shrinks exponentially with depth: gradients at the input can explode or vanish." },
      { r: true, title: "Residual network", f: "∂L/∂x₀  =  ∂L/∂x_L  ·  ∏ᵢ  ( I + ∂Fᵢ/∂x )", t: "Every factor contains the identity I. Expanding the product gives a direct term ∂L/∂x_L that reaches every layer unchanged, plus many shorter paths (Veit et al., 2016)." },
    ];
    sides.forEach((sd, i) => {
      const x = MX + i * (colW + 0.5), col = sd.r ? BLUE : ORANGE;
      card(s, x, y0, colW, hh, { objectName: A(1 + i, "fade", "c" + i) });
      tx(s, sd.title, { x: x + 0.3, y: y0 + 0.22, w: colW - 0.6, h: 0.4, fontSize: 17, bold: true, color: col, objectName: A(1 + i, "fade", "h" + i) });
      s.addText(sd.f, { isTextBox: true, x: x + 0.3, y: y0 + 0.72, w: colW - 0.6, h: 0.62, fontSize: 19, bold: true, color: INK, align: "center", valign: "middle", margin: 0, fill: { color: WHITE }, objectName: A(1 + i, "fade", "f" + i) });
      tx(s, sd.t, { x: x + 0.3, y: y0 + 1.5, w: colW - 0.6, h: 1.1, fontSize: 13.5, color: INK, objectName: A(1 + i, "fade", "t" + i) });
    });
    // hypothesis strip
    const hy = 4.75;
    card(s, MX, hy, CW, 1.85, { fill: { color: ICE }, line: { color: ICE, width: 0 }, objectName: A(3, "fade", "hyp") });
    iconDot(s, "FiSearch", MX + 0.3, hy + 0.35, 0.7, NAVY, A(3, "fade", "hypi"));
    tx(s, [
      { text: "What we test (R5)", options: { bold: true, fontSize: 16, breakLine: true } },
      { text: "The formulas are about activation gradients ∂L/∂x. Our probe records two quantities: weight gradients ‖∂L/∂Wₗ‖ of every layer and activation gradients ‖∂L/∂x‖ at every block output. They are related (∂L/∂W combines ∂L/∂x with the layer's input) but not interchangeable, so every chart says which one it shows. ", options: { fontSize: 13.5 } },
      { text: "Prediction: plain gradients become badly scaled across layers as depth grows; ResNet gradients stay on one scale.", options: { fontSize: 13.5, bold: true, color: NAVY } },
    ], { x: MX + 1.3, y: hy + 0.2, w: CW - 1.6, h: 1.5, objectName: A(3, "fade", "hypt") });
    s.addNotes(`[~60 s] Why should the shortcut matter for training? Look at the chain rule.
In a plain network, the gradient reaching the input is the output gradient times a product of L Jacobians. A product of many numbers is fragile: if they are slightly larger than one it explodes, slightly smaller and it vanishes — exponentially in depth.
In a ResNet, every factor is I plus the Jacobian. If you multiply that out, one term is just the output gradient itself: it reaches every layer directly. The rest are paths through fewer blocks — this is the "ensemble of shallow networks" view of Veit et al.
But He et al. argued that with batch norm, gradients in plain nets do NOT vanish. So we turned this into a measurable question: we record every layer's gradient throughout training, plain versus ResNet, same depth. Our prediction was that plain gradients become badly scaled across layers.`);
  }

  // ---------------- 8. RESEARCH QUESTIONS ----------------
  {
    const s = slideContent("Objectives", "Six research questions set by the teacher", "Background");
    const qs = [
      ["R1", "FiTrendingDown", "Critical depth", "At what depth do plain networks start to fail?"],
      ["R2", "FiLayers", "Residual depth", "How deep can ResNets go and still improve?"],
      ["R3", "FiGrid", "Generality", "Do the results hold across datasets, and why or why not?"],
      ["R4", "FiSliders", "Alternatives", "Can norm, init, clipping or activations fix plain nets?"],
      ["R5", "FiActivity", "Gradients", "Track and visualise per-layer gradients during training"],
      ["R6", "FiDatabase", "Three datasets", "CIFAR-10, CIFAR-100 and SVHN"],
    ];
    const cols = 3, gw = (CW - 0.6) / cols, gh = 2.05;
    qs.forEach(([r, ic, h, b], i) => {
      const c = i % cols, rr = Math.floor(i / cols);
      const x = MX + c * (gw + 0.3), y = 1.75 + rr * (gh + 0.25);
      card(s, x, y, gw, gh, { objectName: A(1 + i, "fade", "c" + i) });
      iconDot(s, ic, x + 0.3, y + 0.3, 0.62, i === 4 ? BLUE : NAVY, A(1 + i, "fade", "i" + i));
      tx(s, r, { x: x + gw - 1.2, y: y + 0.28, w: 0.9, h: 0.5, fontSize: 24, bold: true, color: BLUE, align: "right", objectName: A(1 + i, "fade", "r" + i) });
      tx(s, [{ text: h, options: { bold: true, fontSize: 17, breakLine: true } }, { text: b, options: { fontSize: 14, color: SLATE } }],
        { x: x + 0.3, y: y + 0.98, w: gw - 0.6, h: 1.0, objectName: A(1 + i, "fade", "t" + i) });
    });
    tx(s, "Also required: a faithful paper reproduction kept separate from the extensions, and comparisons with classical ML and other deep-learning models. The teacher's guidance: results need not beat the paper — a range of results with thorough analysis is what counts.",
      { x: MX, y: 6.3, w: CW, h: 0.6, fontSize: 12, color: SLATE, objectName: A(7, "fade", "foot") });
    s.addNotes(`[~40 s] The teacher set six requirements, and we treat each one as a research question. R1: at what depth do plain nets start to fail? R2: how deep can ResNets go? R3: does it hold on other datasets, and why? R4: can other well-known fixes replace the shortcut? R5: track and visualise per-layer gradients. R6: use three datasets.
On top of that we reproduced the paper faithfully and kept it separate, and we compared against classical and other deep-learning models. The teacher told us results don't have to beat the paper — what matters is a range of results with honest analysis. That guided every choice we made.`);
  }

  // ---------------- 9. DATASETS ----------------
  pres.addSection({ title: "Method" });
  {
    const s = slideContent("Method  ·  data", "Three datasets, one clean protocol", "Method");
    const ds = [
      { n: "CIFAR-10", ic: "FiImage", tag: "main benchmark", rows: [["Classes", "10 objects"], ["Official train / test", "50,000 / 10,000"], ["Our train / validation", "45,000 / 5,000"], ["Validation per class", "500"], ["Role", "the paper's own benchmark: reproduction + full depth sweep"]] },
      { n: "CIFAR-100", ic: "FiGrid", tag: "harder task", rows: [["Classes", "100 objects"], ["Official train / test", "50,000 / 10,000"], ["Our train / validation", "45,000 / 5,000"], ["Validation per class", "50"], ["Role", "10× the classes, 10× fewer images per class"]] },
      { n: "SVHN", ic: "FiHash", tag: "different domain", rows: [["Classes", "10 digits"], ["Official train / test", "73,257 / 26,032"], ["Our train / validation", "65,931 / 7,326"], ["Validation per class", "10% of each class"], ["Role", "real house-number photos; imbalanced (≈3×); no flips"]] },
    ];
    const gw = (CW - 0.6) / 3, y0 = 1.75, gh = 3.95;
    ds.forEach((d, i) => {
      const x = MX + i * (gw + 0.3);
      card(s, x, y0, gw, gh, { objectName: A(1 + i, "fade", "c" + i) });
      iconDot(s, d.ic, x + 0.3, y0 + 0.28, 0.6, NAVY, A(1 + i, "fade", "i" + i));
      tx(s, d.n, { x: x + 1.05, y: y0 + 0.26, w: gw - 1.3, h: 0.38, fontSize: 19, bold: true, objectName: A(1 + i, "fade", "n" + i) });
      tx(s, d.tag, { x: x + 1.05, y: y0 + 0.62, w: gw - 1.3, h: 0.3, fontSize: 12, color: BLUE, bold: true, objectName: A(1 + i, "fade", "g" + i) });
      const runs = [];
      d.rows.forEach(([k, v], j) => {
        runs.push({ text: k, options: { fontSize: 11, color: SLATE, breakLine: true } });
        runs.push({ text: v, options: { fontSize: 14, bold: j < 4, color: INK, breakLine: j < d.rows.length - 1 } });
      });
      tx(s, runs, { x: x + 0.3, y: y0 + 1.1, w: gw - 0.6, h: gh - 1.25, paraSpaceAfter: 3, objectName: A(1 + i, "fade", "t" + i) });
    });
    const by = 5.95;
    const rules = [["FiShield", "MD5 + count checks on every file"], ["FiFilter", "Stratified splits, seed 0, same for every run"], ["FiSliders", "Normalisation statistics from the training part only"], ["FiLock", "Official test sets used once, at the very end"]];
    const rw = (CW - 0.9) / 4;
    rules.forEach(([ic, t], i) => {
      const x = MX + i * (rw + 0.3);
      iconDot(s, ic, x, by + 0.08, 0.5, BLUE, A(4, "fade", "ri" + i));
      tx(s, t, { x: x + 0.62, y: by, w: rw - 0.62, h: 0.7, fontSize: 12.5, valign: "middle", objectName: A(4, "fade", "rt" + i) });
    });
    s.addNotes(`[~60 s] We used three datasets on purpose. CIFAR-10 is the paper's own benchmark, used for the reproduction and the full depth sweep. CIFAR-100 has the same kind of images but 100 classes, so ten times fewer images per class — a harder task. SVHN is a different domain: real photos of house numbers, and it is imbalanced — the most common digit has about three times as many images as the rarest.
Like the paper, we held out 5,000 training images as a validation set; for SVHN, 10 % of each class. Every choice — schedules, the ablation depth, model selection — was made on validation data. The official test sets were used once, at the very end.
All files were checked against official MD5 checksums, and normalisation statistics were computed from the training part only, so nothing leaks.
If asked: SVHN is not flipped horizontally, because a flipped digit can change meaning; the 531,000-image 'extra' split was deliberately not used.`);
  }

  // ---------------- 10. ARCHITECTURE ----------------
  {
    const s = slideContent("Method  ·  networks", "One builder, two families: identical except for “+ x”", "Method");
    const stages = [
      ["Input", "32×32×3", NAVY], ["Stem", "3×3 conv, 16", NAVY], ["Stage 1", "n blocks · 16 filters · 32×32", BLUE],
      ["Stage 2", "n blocks · 32 filters · 16×16", BLUE], ["Stage 3", "n blocks · 64 filters · 8×8", BLUE], ["Head", "avg-pool + FC (10 / 100)", NAVY],
    ];
    const n = stages.length, gap = 0.22, bw = (CW - gap * (n - 1)) / n, y = 1.9;
    stages.forEach(([h, d, col], i) => {
      const x = MX + i * (bw + gap);
      s.addText([{ text: h, options: { bold: true, fontSize: 15, breakLine: true, color: WHITE } }, { text: d, options: { fontSize: 12, color: WHITE } }],
        { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x, y, w: bw, h: 1.1, fill: { color: col }, line: { color: col, width: 0 }, align: "center", valign: "middle", margin: 4, objectName: A(1 + Math.floor(i / 2), "wipe", "st" + i) });
    });
    // formula strip
    tx(s, [{ text: "Depth = 6n + 2", options: { bold: true, color: INK } }, { text: "   (each block = two 3×3 conv layers; plus the stem and the FC layer)", options: { color: SLATE } }],
      { x: MX, y: 3.2, w: CW, h: 0.4, fontSize: 15, objectName: A(4, "fade", "f") });
    // depth chips
    tx(s, "Depths we trained", { x: MX, y: 3.8, w: 4, h: 0.3, fontSize: 12, bold: true, color: SLATE, objectName: A(5, "fade", "dl") });
    const depths = ["8", "14", "20", "32", "44", "56", "80", "110", "164", "218"];
    depths.forEach((d, i) => chip(s, d, MX + i * 0.82, 4.15, 0.68, i === 9 ? BLUE : NAVY, WHITE, A(5, "fade", "dc" + i), 0.4, 13));
    tx(s, "218 = ResNet only (full 182-epoch run)", { x: MX + 8.3, y: 4.17, w: 4.0, h: 0.36, fontSize: 11, color: BLUE, bold: true, valign: "middle", objectName: A(5, "fade", "dn") });
    // three facts
    const facts = [
      ["FiCode", "One flag", "CifarResNet(depth, residual=True/False). Same layers, same init, same training code for both families."],
      ["FiHash", "Equal parameters", "Option-A shortcuts have no weights, so plain-N = ResNet-N: 0.27M (20), 0.85M (56), 1.7M (110) — checked against the paper's table."],
      ["FiSliders", "Switches for R4", "norm: BN / GroupNorm / LayerNorm / none; init: He / Xavier / orthogonal; act: ReLU / GELU / tanh; zero-init; clipping."],
    ];
    const fw = (CW - 0.6) / 3;
    facts.forEach(([ic, h, b], i) => {
      const x = MX + i * (fw + 0.3), yy = 4.85;
      card(s, x, yy, fw, 1.85, { objectName: A(6 + i, "fade", "fc" + i) });
      iconDot(s, ic, x + 0.25, yy + 0.25, 0.5, BLUE, A(6 + i, "fade", "fi" + i));
      tx(s, h, { x: x + 0.9, y: yy + 0.28, w: fw - 1.1, h: 0.4, fontSize: 15, bold: true, objectName: A(6 + i, "fade", "fh" + i) });
      tx(s, b, { x: x + 0.25, y: yy + 0.85, w: fw - 0.5, h: 0.95, fontSize: 12, color: INK, objectName: A(6 + i, "fade", "fb" + i) });
    });
    s.addNotes(`[~50 s] All networks come from one builder that follows the paper's CIFAR design: a 3×3 stem, three stages of n basic blocks with 16, 32 and 64 filters on 32-, 16- and 8-pixel feature maps, then average pooling and a linear classifier. Depth is 6n + 2.
One flag, residual True or False, gives the two families. Because the shortcut has no parameters, plain-56 and ResNet-56 have exactly the same 0.85 million weights — so any difference in results comes from the "+ x" alone. Our unit tests confirm the counts match the paper's table.
We trained depths from 8 to 164 for both families, and a 218-layer ResNet with the full schedule. The same builder has switches for the alternative fixes in R4: other normalisations, initialisations, activations.
If asked: our "164" uses basic blocks, so we call it basic-164; the ResNet-164 in the Identity Mappings paper uses bottleneck blocks.`);
  }

  // ---------------- 11. TRAINING RECIPE & BUDGETS ----------------
  {
    const s = slideContent("Method  ·  training", "Paper recipe, three compute budgets, fixed seeds", "Method");
    const lw = 5.9;
    table(s, [
      ["Setting", "Value"],
      ["Optimiser", "SGD, momentum 0.9, weight decay 1e-4"],
      ["Batch / learning rate", "128 / 0.1, ÷10 at 50% and 75% of training"],
      ["Warm-up", "400 iterations at 0.01 (all runs)"],
      ["Augmentation", "4-px pad, random 32×32 crop, flip (not SVHN)"],
      ["Init / norm", "He init, BatchNorm, no dropout"],
      ["Precision", "float16 (AMP) + automatic float32 guard"],
      ["Selection", "validation set only; test set once"],
    ], { x: MX, y: 1.8, w: lw, colW: [2.1, lw - 2.1], fontSize: 12.5, rowH: 0.5, objectName: A(1, "fade", "tbl") });
    const rx = MX + lw + 0.45, rw = MX + CW - rx;
    const b = [
      ["FiAward", NAVY, "Budget 1 · Paper reproduction", "182 epochs ≈ 64k iterations, exactly the paper's schedule. ResNet-20/32/44/56 and ResNet-218."],
      ["FiClock", BLUE, "Budget 2 · 40-epoch schedule", "Same shape, shorter. Used for the depth sweep, cross-dataset study and ablations — identical for plain and ResNet, so the comparison stays fair."],
      ["FiRepeat", TEAL, "Budget 3 · Three seeds (0, 1, 2)", "Fixed before any run. Used for the main comparisons, so we can tell real differences from seed noise."],
    ];
    b.forEach(([ic, col, h, t], i) => {
      const y = 1.8 + i * 1.38;
      card(s, rx, y, rw, 1.22, { objectName: A(2 + i, "fade", "b" + i) });
      iconDot(s, ic, rx + 0.25, y + 0.3, 0.6, col, A(2 + i, "fade", "bi" + i));
      tx(s, [{ text: h, options: { bold: true, fontSize: 15, breakLine: true } }, { text: t, options: { fontSize: 12.5, color: INK } }],
        { x: rx + 1.05, y: y + 0.13, w: rw - 1.25, h: 1.0, objectName: A(2 + i, "fade", "bt" + i) });
    });
    tx(s, "Deviations from the paper, all documented: 45k training images; warm-up for every run (paper: ResNet-110 only); inputs also divided by the per-channel std; mixed precision for speed.",
      { x: MX, y: 6.05, w: CW, h: 0.6, fontSize: 12, color: SLATE, objectName: A(5, "fade", "dev") });
    s.addNotes(`[~60 s] We used the paper's recipe: SGD with momentum, learning rate 0.1 divided by ten at 50 and 75 % of training, batch 128, standard crop-and-flip augmentation, He initialisation, batch norm.
Because of the budget we used three compute budgets. The full 182-epoch schedule — the paper's 64k iterations — only for the reproduction. A 40-epoch schedule of the same shape for everything else, so we could afford many depths and datasets. This makes absolute errors a bit higher than the paper's, but plain and ResNet always got the identical schedule, so the comparison is fair. And three fixed seeds for the main comparisons.
We are open about deviations: 45k training images, warm-up for every run, std normalisation, and mixed precision — which, as we'll see, caused one of our biggest challenges.`);
  }

  // ---------------- 12. GRADIENT PROBE ----------------
  {
    const s = slideContent("Method  ·  instrumentation (R5)", "A gradient probe built into every run", "Method");
    // timeline
    const ty = 2.25, tx0 = MX + 0.3, tw = CW - 0.6;
    s.addShape(pres.shapes.LINE, { x: tx0, y: ty, w: tw, h: 0, line: { color: HEX.line, width: 3 }, objectName: A(1, "wipe", "tl") });
    const pts = [["it 0", 0], ["50", 0.05], ["100", 0.1], ["200", 0.16], ["400", 0.23], ["epoch 1", 0.33], ["epoch 2", 0.43], ["…", 0.6], ["every epoch", 0.8], ["end", 1]];
    pts.forEach(([l, f], i) => {
      const x = tx0 + f * tw;
      s.addShape(pres.shapes.OVAL, { x: x - 0.09, y: ty - 0.09, w: 0.18, h: 0.18, fill: { color: i < 5 ? ORANGE : BLUE }, line: { color: WHITE, width: 1 }, objectName: A(1, "wipe", "p" + i) });
      tx(s, l, { x: x - 0.55, y: ty + 0.18, w: 1.1, h: 0.3, fontSize: 11, color: SLATE, align: "center", objectName: A(1, "wipe", "pl" + i) });
    });
    tx(s, "dense probes during the first 400 iterations (warm-up)", { x: tx0, y: 1.72, w: 5, h: 0.3, fontSize: 12, bold: true, color: ORANGE, objectName: A(1, "fade", "w") });
    tx(s, "then once per epoch until the end", { x: tx0 + 0.4 * tw, y: 1.72, w: 5, h: 0.3, fontSize: 12, bold: true, color: BLUE, objectName: A(1, "fade", "w2") });
    const cols = [
      ["FiCrosshair", "Two gradient quantities", ["Weight gradients ‖∂L/∂Wₗ‖ for every conv / FC layer (plus mean and max |g|)", "Activation gradients ‖∂L/∂x‖ at every block output: the quantity in the chain-rule formula", "Also: std of each BN output (the paper's 'layer responses')"]],
      ["FiTarget", "How", ["One fixed batch of 256 training images", "Always in float32, even when training uses float16", "Restores BN statistics and clears gradients: training is unchanged"]],
      ["FiCheckCircle", "Verified", ["Unit test: probe equals autograd on a tiny network worked out by hand", "Weight gradients exported for every run and probe point", "Activation gradients at init re-measured on CPU with the same probe; its weight gradients match the logged runs"]],
    ];
    const cw = (CW - 0.6) / 3;
    cols.forEach(([ic, h, items], i) => {
      const x = MX + i * (cw + 0.3), y = 3.05;
      card(s, x, y, cw, 3.55, { objectName: A(2 + i, "fade", "c" + i) });
      iconDot(s, ic, x + 0.25, y + 0.25, 0.55, NAVY, A(2 + i, "fade", "i" + i));
      tx(s, h, { x: x + 0.95, y: y + 0.3, w: cw - 1.1, h: 0.45, fontSize: 16, bold: true, objectName: A(2 + i, "fade", "h" + i) });
      tx(s, items.map((t, j) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: j < items.length - 1 } })),
        { x: x + 0.25, y: y + 1.0, w: cw - 0.5, h: 2.45, fontSize: 13, paraSpaceAfter: 8, objectName: A(2 + i, "fade", "t" + i) });
    });
    s.addNotes(`[~45 s] To answer R5 we built a gradient probe into the trainer, so every single run carries gradient data.
At fixed points — densely during the first 400 iterations, then at the end of every epoch — the probe takes one fixed batch of 256 training images and records, for every weight tensor, the gradient norm, mean and max, and for every block the spread of its activations.
It always runs in float32, restores batch-norm statistics and clears gradients, so it does not change training. A unit test checks it against autograd on a tiny network with hand-computed values.`);
  }

  // ---------------- 13. PIPELINE & GATES ----------------
  {
    const s = slideContent("Method  ·  infrastructure", "Cloud pipeline with five safety gates before any full run", "Method");
    const flow = [
      ["FiMonitor", "Laptop", "VS Code, code + analysis"],
      ["FiCloud", "Modal deploy", "jobs owned by the cloud, not the laptop"],
      ["FiCpu", "T4 GPU", "chosen by measured cost per epoch"],
      ["FiServer", "Volume", "checkpoint every 5 min, atomic"],
      ["FiBarChart2", "Collect", "tables, figures, report, demo"],
    ];
    const n = flow.length, fw = 2.05, gap = (CW - n * fw) / (n - 1), y = 1.8;
    flow.forEach(([ic, h, d], i) => {
      const x = MX + i * (fw + gap);
      card(s, x, y, fw, 1.75, { objectName: A(1 + i, "fade", "f" + i) });
      iconDot(s, ic, x + fw / 2 - 0.3, y + 0.2, 0.6, i === 2 ? BLUE : NAVY, A(1 + i, "fade", "fi" + i));
      tx(s, h, { x: x + 0.1, y: y + 0.88, w: fw - 0.2, h: 0.35, fontSize: 14, bold: true, align: "center", objectName: A(1 + i, "fade", "fh" + i) });
      tx(s, d, { x: x + 0.1, y: y + 1.2, w: fw - 0.2, h: 0.5, fontSize: 11, color: SLATE, align: "center", objectName: A(1 + i, "fade", "fd" + i) });
      if (i < n - 1) s.addShape(pres.shapes.LINE, { x: x + fw + 0.08, y: y + 0.875, w: gap - 0.16, h: 0, line: { color: HEX.slate, width: 1.5, endArrowType: "triangle" }, objectName: A(1 + i, "fade", "ar" + i) });
    });
    tx(s, "Gates (all had to pass before the long runs)", { x: MX, y: 3.85, w: 8, h: 0.35, fontSize: 15, bold: true, objectName: A(6, "fade", "gh") });
    const gates = [
      ["1", "Unit tests", "14 / 14 passed", "splits, parameter counts, probe, LR schedule, resume, test-set isolation", TEAL],
      ["2", "Smoke runs", "25 / 27 passed", "the 2 failures exposed the float16 overflow (see Challenges)", ORANGE],
      ["3", "Kill & resume", "passed", "cancelled mid-run → resumed from checkpoint, no epoch repeated", TEAL],
      ["4", "Pilot", "8.44% val", "rough sanity check only: validation vs the paper's 8.75% test (different splits); test-to-test on slide 15", TEAL],
      ["5", "AMP vs float32", "guard added", "plain-110 overflows in float16 → train it in float32", ORANGE],
    ];
    const gw = (CW - 0.8) / 5;
    gates.forEach(([num, h, r, d, col], i) => {
      const x = MX + i * (gw + 0.2), yy = 4.3;
      card(s, x, yy, gw, 2.35, { fill: { color: col, transparency: 90 }, line: { color: WHITE, width: 0, transparency: 100 }, objectName: A(7 + i, "fade", "g" + i) });
      tx(s, "GATE " + num, { x: x + 0.2, y: yy + 0.18, w: gw - 0.4, h: 0.3, fontSize: 11, bold: true, color: col, charSpacing: 1, objectName: A(7 + i, "fade", "gn" + i) });
      tx(s, h, { x: x + 0.2, y: yy + 0.48, w: gw - 0.4, h: 0.35, fontSize: 15, bold: true, objectName: A(7 + i, "fade", "gh" + i) });
      tx(s, r, { x: x + 0.2, y: yy + 0.85, w: gw - 0.4, h: 0.35, fontSize: 14, bold: true, color: col, objectName: A(7 + i, "fade", "gr" + i) });
      tx(s, d, { x: x + 0.2, y: yy + 1.25, w: gw - 0.4, h: 1.0, fontSize: 11, color: INK, objectName: A(7 + i, "fade", "gd" + i) });
    });
    s.addNotes(`[~60 s] All training ran on Modal, a serverless cloud-GPU service, driven from a laptop. A key lesson early on: jobs started from the laptop die when the laptop sleeps, so long jobs are deployed and owned by the cloud. Runs checkpoint every five minutes and can resume exactly.
Before spending real money, we required five gates to pass. Fourteen unit tests. Smoke runs of every variant — two of them FAILED, which turned out to be a real discovery I'll come back to. A kill-and-resume test. A full pilot ResNet-20 run that landed at 8.44 % validation error versus the paper's 8.75 % test error. And a float16-versus-float32 check, which led to an automatic precision guard.`);
  }

  // ---------------- 14. EXPERIMENTS AT A GLANCE ----------------
  {
    const s = slideContent("Method  ·  experiment plan", "What we ran, and what it cost", "Method");
    table(s, [
      ["Step", "Experiment", "Scope", "Answers"],
      ["1", "Paper reproduction", "ResNet-20/32/44/56 + ResNet-218 · CIFAR-10 · 182 epochs · seed 0", "paper"],
      ["2", "Depth sweep", "plain + ResNet at 8 → 164 · CIFAR-10 · 40 epochs · 3 seeds at depths 20 and 56", "R1, R2, R5"],
      ["3", "Cross-dataset", "plain + ResNet at 20 / 56 / 110 · CIFAR-100 and SVHN · 3 seeds", "R3, R6"],
      ["4", "Alternative fixes", "19 one-factor ablations at depth 56 (norm, init, clipping, activation, LR, zero-init)", "R4"],
      ["5", "Baselines", "perceptron, HOG + SVM / RF / DT, MLP, small CNN · all 3 datasets; small ViT", "comparison"],
    ], { x: MX, y: 1.8, w: 8.3, colW: [0.6, 1.9, 4.6, 1.2], fontSize: 12, rowH: 0.62, objectName: A(1, "fade", "tbl") });
    const rx = MX + 8.3 + 0.45, rw = MX + CW - rx;
    const stats = [["86", "models scored once on the test set (steps 1–4 + ViT)", NAVY], ["≈ $15.6", "of a self-imposed $24 cap (incl. test evaluation)", BLUE], ["14.7 h", "T4 GPU time for the 75 runs of steps 1–3", TEAL]];
    stats.forEach(([v, l, col], i) => {
      const y = 1.8 + i * 1.62;
      card(s, rx, y, rw, 1.45, { objectName: A(2 + i, "fade", "s" + i) });
      tx(s, v, { x: rx + 0.3, y: y + 0.15, w: rw - 0.6, h: 0.7, fontSize: 36, bold: true, color: col, objectName: A(2 + i, "fade", "sv" + i) });
      tx(s, l, { x: rx + 0.3, y: y + 0.85, w: rw - 0.6, h: 0.5, fontSize: 12, color: SLATE, objectName: A(2 + i, "fade", "sl" + i) });
    });
    tx(s, "Every run is logged, including the failed ones. Diverged runs are results, not crashes: they are recorded and never silently retried.",
      { x: MX, y: 6.05, w: 8.3, h: 0.6, fontSize: 12, color: SLATE, objectName: A(5, "fade", "n") });
    s.addNotes(`[~40 s] Here is everything we ran. Step 1 reproduces the paper. Step 2 is the depth sweep, plain and ResNet from 8 to 164 layers. Step 3 repeats key depths on CIFAR-100 and SVHN with three seeds. Step 4 is nineteen one-factor ablations at depth 56. Step 5 is the baselines, including a small Vision Transformer.
In total 86 models were scored once on the test set, and the whole project used about 15.6 dollars of a 24-dollar cap. Every run is logged — including the failures, which we'll discuss.`);
  }

  // ---------------- 15. REPRODUCTION ----------------
  pres.addSection({ title: "Results" });
  {
    const s = slideContent("Results  ·  paper reproduction", "Our reproduction lands close to the paper", "Results");
    s.addChart(pres.charts.BAR, [
      { name: "Ours (test, seed 0)", labels: ["ResNet-20", "ResNet-32", "ResNet-44", "ResNet-56"], values: [8.48, 7.76, 7.35, 7.60] },
      { name: "He et al. 2016 (test)", labels: ["ResNet-20", "ResNet-32", "ResNet-44", "ResNet-56"], values: [8.75, 7.51, 7.17, 6.97] },
    ], chartBase({ x: MX, y: 1.75, w: 7.4, h: 4.9, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
      chartColors: [HEX.blue, "9AA5B4"], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
      title: "CIFAR-10 test error (%), 182 epochs", valAxisMinVal: 0, valAxisMaxVal: 10, valAxisLabelFormatCode: "0", objectName: A(1, "fade", "ch") }));
    const rx = MX + 7.8, rw = MX + CW - rx;
    const items = [
      ["All within 0.63 points", "Largest gap: ResNet-56, 7.60 vs 6.97. Ours is one seed; our 40-epoch ResNet-56 runs vary by sd 0.38 across seeds, the paper's ResNet-110 by ±0.16."],
      ["Same trend", "Error falls from 20 to 44 layers in both; ResNet-56 is not better than 44 in our single run."],
      ["ResNet-218 (our extra run)", "Same 182-epoch budget as these rows, one seed, no plain-218 trained: training error 0.01%, test error 7.05%."],
      ["Why not identical", "45k vs possibly 50k training images, warm-up for every run, std normalisation, float16."],
    ];
    items.forEach(([h, b], i) => {
      const y = 1.8 + i * 1.22;
      tx(s, [{ text: h, options: { bold: true, fontSize: 15, breakLine: true, color: i === 2 ? BLUE : INK } }, { text: b, options: { fontSize: 12.5, color: SLATE } }],
        { x: rx, y, w: rw, h: 1.15, objectName: A(2 + i, "fade", "t" + i) });
    });
    s.addNotes(`[~50 s] First, did we reproduce the paper? Using the exact 182-epoch recipe, our test errors for ResNet-20, 32, 44 and 56 are 8.48, 7.76, 7.35 and 7.60 %, against the paper's 8.75, 7.51, 7.17 and 6.97. All within 0.63 points.
These are single runs, and our own seed-to-seed spread for ResNet-56 is 0.38, so differences of a few tenths are noise. I'd describe this as "close to the paper", not identical — and there are known reasons: we train on 45,000 images, warm up every run, and use mixed precision.
We also went deeper than the paper's main table: a 218-layer ResNet reached 0.01 % training error and 7.05 % test error, our best CIFAR-10 result.`);
  }

  // ---------------- 16. R1 DEGRADATION ----------------
  {
    const s = slideContent("Results  ·  R1 critical depth", "Plain nets begin to degrade between 20 and 32 layers", "Results");
    const depths = ["8", "14", "20", "32", "44", "56", "80", "110", "164"];
    const plainTr = [13.12, 8.44, 8.65, 10.53, 15.96, 21.98, 61.32, 82.34, 89.91];
    const resTr = [13.49, 7.61, 6.26, 5.01, 4.36, 3.93, 3.68, 3.42, 3.08];
    const plainTe = [15.20, 12.38, 12.92, 14.41, 18.82, 23.23, 59.50, 82.93, 89.77];
    const resTe = [15.12, 11.93, 10.88, 10.00, 10.43, 9.90, 10.10, 9.75, 10.00];
    const lineOpts = (t, o) => chartBase(Object.assign({ chartColors: [HEX.orange, HEX.blue], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
      title: t, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, catAxisTitle: "depth (layers)", showCatAxisTitle: true, valAxisLabelFormatCode: "0" }, o));
    s.addChart(pres.charts.LINE, [{ name: "plain", labels: depths, values: plainTr }, { name: "ResNet", labels: depths, values: resTr }],
      lineOpts("Training error (%)", { x: MX, y: 1.7, w: 4.4, h: 4.15, objectName: A(1, "fade", "c1") }));
    s.addChart(pres.charts.LINE, [{ name: "plain", labels: depths, values: plainTe }, { name: "ResNet", labels: depths, values: resTe }],
      lineOpts("Test error (%)", { x: MX + 4.5, y: 1.7, w: 4.4, h: 4.15, objectName: A(2, "fade", "c2") }));
    const rx = MX + 9.2, rw = MX + CW - rx;
    const pts = [
      ["Best plain depth: 14", "training 8.44%, test 12.38%", INK],
      ["Then training error climbs", "32: 10.53 → 44: 15.96 → 56: 21.98", ORANGE],
      ["From 80 layers: barely learns", "80: 61.32 · 110: 82.34 · 164: 89.91 (chance = 90)", ORANGE],
      ["ResNets keep improving", "training error 13.49 → 3.08 at the same depths", BLUE],
    ];
    pts.forEach(([h, b, col], i) => {
      const y = 1.75 + i * 1.05;
      tx(s, [{ text: h, options: { bold: true, fontSize: 14, color: col, breakLine: true } }, { text: b, options: { fontSize: 12, color: SLATE } }],
        { x: rx, y, w: rw, h: 1.0, objectName: A(3 + i, "fade", "p" + i) });
    });
    card(s, MX, 5.95, CW, 0.85, { fill: { color: ORANGE, transparency: 88 }, line: { color: WHITE, width: 0, transparency: 100 }, objectName: A(7, "fade", "k") });
    tx(s, [{ text: "Answer to R1:  ", options: { bold: true } }, { text: "plain training error first rises between the tested depths 20 and 32 (8.65 → 10.53%); test error 12.92 ± 0.19 (3 seeds) → 14.41 (1 seed). An observed transition between tested depths, not a precise critical depth. Training error rises, so it is degradation, not overfitting.  CIFAR-10, 40 epochs.", options: {} }],
      { x: MX + 0.3, y: 5.95, w: CW - 0.6, h: 0.85, fontSize: 12.5, valign: "middle", objectName: A(7, "fade", "kt") });
    s.addNotes(`[~75 s] This is the central result for R1. Left: training error against depth; right: test error. Orange is plain, blue ResNet — same parameters at every depth.
The plain network is best at depth 14. From there its training error climbs: 10.5 % at 32, 16 % at 44, 22 % at 56 — and from 80 layers it barely learns at all; at 164 layers it is at chance level, 90 % error on ten classes.
The ResNet goes the opposite way: training error falls at every depth, down to 3 % at 164.
So our answer to R1: on CIFAR-10, plain networks start to degrade between 20 and 32 layers — the depth-32 result is outside the seed spread we measured at depth 20. And because training error rises, it is degradation, not overfitting.`);
  }

  // ---------------- 17. TRAINING CURVES ----------------
  deferred.push(() => {
    const s = slideContent("Backup  ·  R1 during training", "What degradation looks like epoch by epoch", "Backup");
    const r = fig(s, "fig2_training_curves_cifar10.png", MX, 1.7, CW, 4.2, "Training and validation error curves for plain and ResNet at depths 20, 56 and 110", A(1, "fade", "img"));
    const pts = [
      ["Depth 20", "plain and ResNet track each other closely"],
      ["Depth 56", "plain is behind from the first epoch and never catches up"],
      ["Depth 110", "plain stays near loss 2.3 = ln 10, i.e. guessing, for the whole run"],
    ];
    const pw = (CW - 0.6) / 3;
    pts.forEach(([h, b], i) => {
      const x = MX + i * (pw + 0.3);
      tx(s, [{ text: h, options: { bold: true, fontSize: 14, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: SLATE } }],
        { x, y: 6.0, w: pw, h: 0.75, objectName: A(2 + i, "fade", "p" + i) });
    });
    s.addNotes(`Backup slide. Here are the actual training curves, seed 0, with dashed training error and solid validation error; the learning rate drops at epochs 20 and 30.
At depth 20 the two families are almost the same. At 56 the plain net is behind from the very first epoch — the problem is in the optimisation from the start. At 110 the plain network's loss stays at about 2.3, which is the natural log of 10: it is guessing uniformly over ten classes for the whole run.`);
  });

  // ---------------- 18. R2 RESNET DEPTH ----------------
  {
    const s = slideContent("Results  ·  R2 residual depth", "ResNet training error kept falling up to 164 layers", "Results");
    const stats = [
      ["13.49% → 3.08%", "training error, depth 8 → 164 (40-epoch matched sweep)", BLUE],
      ["0.01%", "ResNet-218 training error: separate 182-epoch run", BLUE],
      ["7.05%", "ResNet-218 test error: 182 epochs, no plain-218", NAVY],
    ];
    stats.forEach(([v, l, col], i) => {
      const y = 1.75 + i * 1.55;
      card(s, MX, y, 5.4, 1.38, { objectName: A(1 + i, "fade", "s" + i) });
      tx(s, v, { x: MX + 0.3, y: y + 0.12, w: 4.9, h: 0.75, fontSize: 32, bold: true, color: col, objectName: A(1 + i, "fade", "sv" + i) });
      tx(s, l, { x: MX + 0.3, y: y + 0.88, w: 4.9, h: 0.4, fontSize: 12.5, color: SLATE, objectName: A(1 + i, "fade", "sl" + i) });
    });
    const r = fig(s, "fig11_generalisation_gap_cifar10.png", MX + 5.8, 1.7, CW - 5.8, 3.95, "Generalisation gap (test minus training error) versus depth", A(4, "fade", "img"));
    tx(s, [{ text: "Honest nuance: ", options: { bold: true } }, { text: "at 40 epochs, ResNet test error flattens at 9.75–10.43% from depth 32 to 164. Deeper ResNets fit the training set better, but their generalisation gap grows (right). The plain gap shrinks only because plain nets cannot fit the training set at all.", options: {} }],
      { x: MX + 5.8, y: 5.75, w: CW - 5.8, h: 1.0, fontSize: 12.5, color: INK, objectName: A(5, "fade", "n") });
    tx(s, "Matched sweep: no ResNet degradation up to 164 layers. ResNet-218's longer budget cannot separate depth from extra training. ResNet-1202 not run (budget).", { x: MX, y: 6.3, w: 5.4, h: 0.6, fontSize: 11, bold: true, color: BLUE, objectName: A(4, "fade", "a") });
    s.addNotes(`[~60 s] R2: how deep can ResNets go? With exactly the same parameters as the failing plain nets, ResNet training error falls steadily from 13.5 % at depth 8 to 3.1 % at 164. With the full schedule, the 218-layer ResNet reaches 0.01 % training error — it fits essentially every training image — and 7.05 % test error, our best result.
We found no depth at which ResNets degrade. We could not afford the paper's 1202-layer network, so we cannot say where the limit is.
One honest nuance: under the short schedule, test error levels off around 10 % from depth 32 onward. Deeper ResNets fit better but generalise similarly, so their generalisation gap grows — the right plot. Depth helps optimisation; it doesn't automatically help generalisation.`);
  }

  // ---------------- 19. R5 GRADIENTS AT INIT ----------------
  {
    const s = slideContent("Results  ·  R5 gradients", "Plain-net weight gradients explode rather than vanish", "Results");
    fig(s, "fig5_layer_gradients.png", MX, 1.65, 7.9, 5.15, "Weight-gradient norm per layer at initialisation and after 40 epochs, depths 20, 56 and 110", A(1, "fade", "img"), "left");
    const rx = MX + 8.25, rw = MX + CW - rx;
    const pts = [
      ["Quantity shown: ‖∂L/∂Wₗ‖", "Weight-gradient norm of each layer, input on the left. Activation gradients: next slide.", NAVY],
      ["Top row: at initialisation", "Plain (orange) grows exponentially toward the input, peaking at layer 2 for every plain depth ≥ 20. ResNet (blue) stays flat.", ORANGE],
      ["How large", "plain-56: 247  ·  plain-110: 3.3 × 10⁵\nplain-164: 2.6 × 10⁹  ·  every ResNet: ≤ 26.8", ORANGE],
      ["Bottom row: after 40 epochs", "plain-110's first-layer weight gradients fall to ≈ 10⁻⁴, three orders below ResNet-110.", BLUE],
    ];
    const ys = [1.7, 2.65, 4.0, 5.05], hs = [0.9, 1.3, 1.0, 1.0];
    pts.forEach(([h, b, col], i) => {
      tx(s, [{ text: h, options: { bold: true, fontSize: 14, color: col, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: INK } }],
        { x: rx, y: ys[i], w: rw, h: hs[i], objectName: A(2 + i, "fade", "p" + i) });
    });
    s.addNotes(`[~75 s] Now the key evidence for R5. Each panel shows the gradient norm of every layer, input on the left, output on the right, on a log scale.
Top row, at initialisation. The ResNet gradients, blue, are flat: every layer gets a gradient of similar size. The plain gradients, orange, GROW exponentially toward the input. At depth 110 the first layers get gradients of about 300,000 — five orders of magnitude above the last layers.
So He et al. are right that the gradients don't vanish — with batch norm they explode instead. But that is not healthy either: no single learning rate can suit layers whose gradients differ by a factor of a million.
Bottom row, after 40 epochs: now the opposite. Plain-110's early layers get gradients around 10 to the minus 4 — thousands of times smaller than ResNet-110's. Those layers have essentially stopped learning.
This matches theory by Balduzzi et al. 2017 and Yang et al. 2019 on batch-normalised plain networks.`);
  }

  // ---------------- 20. WEIGHT vs ACTIVATION GRADIENT SPREAD (native log charts) ----------------
  {
    const s = slideContent("Results  ·  R5 activation gradients", "Activation gradients tell the same story", "Results");
    const depths = ["8", "14", "20", "32", "44", "56", "80", "110", "164"];
    const logOpts = (t, o) => chartBase(Object.assign({ chartColors: [HEX.orange, HEX.blue], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6,
      title: t, valAxisLogScaleBase: 10, valAxisMinVal: 1, valAxisMaxVal: 1000000000000, valAxisMajorUnit: 100, valAxisLabelFormatCode: "0E+0",
      catAxisTitle: "depth (layers)", showCatAxisTitle: true }, o));
    const cw = (CW - 0.3) / 2;
    s.addChart(pres.charts.LINE, [
      { name: "plain", labels: depths, values: [2.41, 4.68, 5.59, 35.91, 148.4, 2392, 77500, 3400000, 28300000000] },
      { name: "ResNet", labels: depths, values: [6.88, 16.23, 15.74, 26.06, 50.6, 66.76, 71.54, 76.69, 137.4] },
    ], logOpts("Weight gradients ‖∂L/∂W‖: max ÷ min over layers", { x: MX, y: 1.65, w: cw, h: 3.75, objectName: A(1, "fade", "c1") }));
    s.addChart(pres.charts.LINE, [
      { name: "plain", labels: depths, values: [2.085, 4.439, 15.38, 101.8, 686.8, 6264, 184200, 10010000, 96770000000] },
      { name: "ResNet", labels: depths, values: [1.54, 2.58, 4.243, 9.043, 15.37, 16.95, 25.04, 34.02, 73.95] },
    ], logOpts("Activation gradients ‖∂L/∂x‖: max ÷ min over blocks", { x: MX + cw + 0.3, y: 1.65, w: cw, h: 3.75, objectName: A(2, "fade", "c2") }));
    const by = 5.55, bw = (CW - 0.3) / 2;
    card(s, MX, by, bw, 1.2, { fill: { color: ICE }, line: { color: ICE, width: 0 }, objectName: A(3, "fade", "b1") });
    tx(s, [{ text: "Same verdict from both quantities.  ", options: { bold: true } },
      { text: "Plain-164's first block receives ‖∂L/∂x‖ ≈ 4.2 × 10⁸ against 0.0044 at its last block (spread 9.7 × 10¹⁰). ResNets stay between 1.5× and 74× at every depth.", options: {} }],
      { x: MX + 0.25, y: by + 0.1, w: bw - 0.5, h: 1.0, fontSize: 12.5, valign: "middle", objectName: A(3, "fade", "b1t") });
    card(s, MX + bw + 0.3, by, bw, 1.2, { objectName: A(4, "fade", "b2") });
    tx(s, [{ text: "Scope.  ", options: { bold: true } },
      { text: "Both at initialisation (seed 0, 256 training images, float32). Activation values come from rebuilding the initial networks on CPU with the same probe; its weight gradients match the logged runs (ResNets exactly, plain within 9%). After-training activation gradients were not exported, so later claims use weight gradients.", options: { color: SLATE } }],
      { x: MX + bw + 0.55, y: by + 0.08, w: bw - 0.5, h: 1.05, fontSize: 11, valign: "middle", objectName: A(4, "fade", "b2t") });
    s.addNotes(`[~45 s] (key slide)`);
  }

  // ---------------- 21. GRADIENTS OVER TRAINING ----------------
  {
    const s = slideContent("Results  ·  R5 during training", "Deep plain nets: first-layer weight gradients collapse", "Results");
    fig(s, "fig12_gradients_over_training.png", MX, 1.65, CW, 3.6, "First-layer and last-layer gradient norms during training for plain and ResNet", A(1, "fade", "img"));
    const cw = (CW - 0.6) / 3, y = 5.4;
    const cs = [
      ["plain-110, first-conv ‖∂L/∂W‖", "3.4 × 10⁻⁶ – 2.2 × 10⁻⁴", "after warm-up (iteration ≥ 400)", ORANGE],
      ["ResNet-110, first-conv ‖∂L/∂W‖", "0.046 – 0.45", "same period: ~1,000× larger", BLUE],
      ["Depth 56", "overlap", "plain 0.023–0.281 vs ResNet 0.038–0.521", SLATE],
    ];
    cs.forEach(([h, v, l, col], i) => {
      const x = MX + i * (cw + 0.3);
      card(s, x, y, cw, 1.3, { objectName: A(2 + i, "fade", "c" + i) });
      tx(s, h, { x: x + 0.25, y: y + 0.12, w: cw - 0.5, h: 0.3, fontSize: 12, bold: true, color: SLATE, objectName: A(2 + i, "fade", "h" + i) });
      tx(s, v, { x: x + 0.25, y: y + 0.42, w: cw - 0.5, h: 0.48, fontSize: 21, bold: true, color: col, objectName: A(2 + i, "fade", "v" + i) });
      tx(s, l, { x: x + 0.25, y: y + 0.9, w: cw - 0.5, h: 0.32, fontSize: 11, color: SLATE, objectName: A(2 + i, "fade", "l" + i) });
    });
    s.addNotes(`[~45 s] Tracking the gradients over the whole run tells the second half of the story. Solid lines are the first convolution, dotted the last layer.
The initial explosion disappears after warm-up. At depth 56 plain and ResNet then look alike — so at 56 the gradient sizes alone don't explain the gap. But at depth 110, the plain network's first layer receives gradients between 3 × 10⁻⁶ and 2 × 10⁻⁴ for the entire run — about a thousand times less than ResNet-110's first layer. Those layers barely move.
Honestly: this is one seed per depth, so it is an observation consistent with our explanation, not proof of cause.`);
  }

  // ---------------- 22. LAYER RESPONSES ----------------
  deferred.push(() => {
    const s = slideContent("Backup  ·  R5 forward signals", "Layer responses: the paper's claim holds only in part", "Backup");
    fig(s, "fig8_layer_responses.png", MX, 1.65, CW, 3.55, "Standard deviation of each block's response for plain and ResNet at depths 20, 56 and 110", A(1, "fade", "img"));
    table(s, [
      ["Depth", "plain: largest block std", "ResNet: largest block std", "Verdict"],
      ["20", "1.12", "1.16", { text: "ResNet not smaller", options: { color: ORANGE, bold: true } }],
      ["56", "0.963", "0.927", { text: "about equal", options: { color: SLATE, bold: true } }],
      ["110", "538 (first block)", "0.94", { text: "clearly smaller in ResNet", options: { color: BLUE, bold: true } }],
    ], { x: MX, y: 5.3, w: 8.2, colW: [0.9, 2.6, 2.6, 2.1], fontSize: 12, rowH: 0.34, objectName: A(2, "fade", "tbl") });
    tx(s, [{ text: "He et al.: ", options: { bold: true } }, { text: "“ResNets have generally smaller responses than their plain counterparts.” We reproduce this clearly only at depth 110. We report the mismatch rather than hide it.", options: {} }],
      { x: MX + 8.55, y: 5.3, w: CW - 8.55, h: 1.4, fontSize: 12.5, objectName: A(3, "fade", "n") });
    s.addNotes(`Backup slide. The paper also claims that ResNets have smaller layer responses — the spread of each block's output — than plain nets. We measured this too.
At depth 110 it is very clear: plain-110's first block has a standard deviation of 538, while every ResNet-110 block stays below 1. But at depth 20 the ResNet's largest response is actually slightly larger, and at 56 they are about equal. So we reproduce this claim only in part, and we say so.`);
  });

  // ---------------- 23. R3 CROSS-DATASET ----------------
  {
    const s = slideContent("Results  ·  R3 three datasets", "The same pattern on all three datasets", "Results");
    const data = [
      ["CIFAR-10", [12.92, 23.23, 82.93], [10.88, 9.90, 9.75]],
      ["CIFAR-100", [41.48, 63.43, 96.21], [37.59, 33.60, 33.07]],
      ["SVHN", [3.74, 4.14, 80.20], [3.88, 3.68, 3.40]],
    ];
    const cw = (CW - 0.4) / 3;
    data.forEach(([n, p, r], i) => {
      s.addChart(pres.charts.BAR, [{ name: "plain", labels: ["20", "56", "110"], values: p }, { name: "ResNet", labels: ["20", "56", "110"], values: r }],
        chartBase({ x: MX + i * (cw + 0.2), y: 1.7, w: cw, h: 3.95, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50, chartColors: [HEX.orange, HEX.blue],
          showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", title: n + " — test error (%) by depth", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
          valAxisLabelFormatCode: "0", showLegend: i === 0, objectName: A(1 + i, "fade", "ch" + i) }));
    });
    const notes = [
      ["Plain-110 fails everywhere", "82.9 / 96.2 / 80.2% test error vs ResNet-110's 9.8 / 33.1 / 3.4%.", ORANGE],
      ["When it hurts depends on the data", "CIFAR-100: gap already 63.4 vs 33.6 at depth 56. SVHN: plain-56 still fine (4.1 vs 3.7).", NAVY],
      ["ResNets improve with depth on all three", "Mean of 3 seeds (CIFAR-10 depth 110: 1 seed).", BLUE],
    ];
    const nw = (CW - 0.6) / 3;
    notes.forEach(([h, b, col], i) => {
      const x = MX + i * (nw + 0.3);
      tx(s, [{ text: h, options: { bold: true, fontSize: 14, color: col, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: SLATE } }],
        { x, y: 5.8, w: nw, h: 0.95, objectName: A(4 + i, "fade", "n" + i) });
    });
    s.addNotes(`[~60 s] R3 and R6: does it hold on other datasets? Each chart is one dataset, test error at depths 20, 56 and 110.
The pattern is the same on all three. Plain-110 fails everywhere — 83, 96 and 80 % error — while ResNet-110 is the best or near-best model on every dataset.
What changes is WHEN depth starts to hurt. On CIFAR-100 the plain network is already twice as bad at depth 56. On SVHN, plain-56 is still fine, 4.1 versus 3.7 %. These are means over three seeds.`);
  }

  // ---------------- 24. WHY DATASETS DIFFER ----------------
  {
    const s = slideContent("Results  ·  R3 interpretation", "Why the datasets differ: degradation is about optimisation", "Results");
    const cs = [
      ["FiGrid", "CIFAR-100: hurts earliest", ORANGE, ["100 classes, only 450 training images per class", "Harder fit: even ResNet-110 has 14.2% training error", "Any optimisation handicap shows up as lost accuracy at once: plain-56 test 63.43 vs ResNet-56 33.60"]],
      ["FiHash", "SVHN: hurts latest", BLUE, ["Easier task, 65,931 training images", "Plain-20 already reaches 1.28% training error", "Plain-56 is slower but still gets there (3.08% train) — until depth 110, where it collapses"]],
      ["FiPercent", "SVHN is imbalanced", NAVY, ["Plain accuracy can hide failure, so we also report balanced error", "Plain-110: 80.20% test, but 89.80% balanced — it mostly predicts the common digits", "ResNet-110: 3.40% test, 3.57% balanced"]],
    ];
    const cw = (CW - 0.6) / 3;
    cs.forEach(([ic, h, col, items], i) => {
      const x = MX + i * (cw + 0.3), y = 1.75;
      card(s, x, y, cw, 3.95, { objectName: A(1 + i, "fade", "c" + i) });
      iconDot(s, ic, x + 0.25, y + 0.25, 0.58, col, A(1 + i, "fade", "i" + i));
      tx(s, h, { x: x + 0.95, y: y + 0.3, w: cw - 1.1, h: 0.5, fontSize: 16, bold: true, objectName: A(1 + i, "fade", "h" + i) });
      tx(s, items.map((t, j) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: j < items.length - 1 } })),
        { x: x + 0.25, y: y + 1.05, w: cw - 0.5, h: 2.8, fontSize: 13, paraSpaceAfter: 8, objectName: A(1 + i, "fade", "t" + i) });
    });
    card(s, MX, 5.95, CW, 0.75, { fill: { color: ICE }, line: { color: ICE, width: 0 }, objectName: A(4, "fade", "k") });
    tx(s, [{ text: "Answer to R3:  ", options: { bold: true } }, { text: "yes, the result generalises. Degradation is a property of optimising deep plain stacks; the dataset only decides how early it becomes costly.", options: {} }],
      { x: MX + 0.3, y: 5.95, w: CW - 0.6, h: 0.75, fontSize: 14, valign: "middle", objectName: A(4, "fade", "kt") });
    s.addNotes(`[~50 s] Why does the critical depth move between datasets? CIFAR-100 is the hardest fit — 100 classes, 450 images each — so any optimisation handicap immediately costs accuracy. SVHN is easier and larger; the plain-56 network learns more slowly but still gets there, until depth 110 where it collapses.
Because SVHN is imbalanced, accuracy alone can flatter a failing model. So we also report balanced error: plain-110 has 80 % test error but almost 90 % balanced error — it is mostly predicting the common digits.
So our answer to R3: yes, it generalises. Degradation belongs to the optimisation of deep plain stacks; the dataset only decides how early it bites.`);
  }

  // ---------------- 25. R4 ABLATIONS chart ----------------
  {
    const s = slideContent("Results  ·  R4 alternative fixes", "No tested alternative brought plain-56 near ResNet-56", "Results");
    const labels = ["default (BN, ReLU, He)", "GELU", "orthogonal init", "Xavier init", "grad clipping 1.0", "learning rate 0.01", "tanh", "GroupNorm", "LayerNorm"];
    const plain = [23.23, 18.01, 21.42, 31.69, 29.25, 32.60, 33.30, 46.89, 52.59];
    const res = [9.90, 9.44, 9.96, 9.84, 9.41, 14.42, 18.99, 20.76, 18.36];
    s.addChart(pres.charts.BAR, [{ name: "plain-56", labels, values: plain }, { name: "ResNet-56", labels, values: res }],
      chartBase({ x: MX, y: 1.7, w: 8.2, h: 5.05, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 45, chartColors: [HEX.orange, HEX.blue],
        showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", title: "CIFAR-10 test error (%) at depth 56, one change at a time",
        valAxisMinVal: 0, valAxisMaxVal: 60, valAxisMajorUnit: 10, valAxisLabelFormatCode: "0", catAxisOrientation: "maxMin", objectName: A(1, "fade", "ch") }));
    const rx = MX + 8.55, rw = MX + CW - rx;
    const pts = [
      ["Not shown: no normalisation", "plain-56: 90.00% (chance). ResNet-56: diverged in epoch 1 at LR 0.1; lower LRs not tried.", BRICK],
      ["Not shown: zero-init last BN", "ResNet only: 11.64% (worse than default here).", SLATE],
      ["Seed noise to judge against", "default sd: plain 1.38, ResNet 0.38. All variants are 1 seed.", SLATE],
      ["Target to beat", "ResNet-56 default: 9.90%. Best plain variant (GELU): 18.01%.", BLUE],
    ];
    pts.forEach(([h, b, col], i) => {
      const y = 1.75 + i * 1.25;
      tx(s, [{ text: h, options: { bold: true, fontSize: 14, color: col, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: INK } }],
        { x: rx, y, w: rw, h: 1.15, objectName: A(2 + i, "fade", "p" + i) });
    });
    s.addNotes(`[~60 s] R4: can other well-known techniques replace the shortcut? We picked depth 56 — the deepest depth where plain nets still train but are clearly degraded — and changed one thing at a time.
The orange bars are plain-56, blue is ResNet-56. Nothing brings the plain network anywhere near the ResNet's 9.9 %. The best plain variant is GELU at 18 %, then orthogonal initialisation at 21 %. Gradient clipping, Xavier initialisation, a lower learning rate and tanh make it worse. GroupNorm and LayerNorm are much worse than batch norm. Without any normalisation the plain net learns nothing, and the ResNet diverged in the first epoch at learning rate 0.1.
Important: each variant is a single seed, and plain-56 varies by 1.4 points between seeds, so only large differences count.`);
  }

  // ---------------- 26. ABLATION TAKEAWAYS ----------------
  {
    const s = slideContent("Results  ·  R4 interpretation", "What the tested alternatives did and did not show", "Results");
    const cs = [
      ["FiTrendingUp", "Helps plain-56 a little", TEAL, [["GELU", "23.23 → 18.01"], ["orthogonal init", "→ 21.42"]], "Smoother activations and better-conditioned initial weights ease optimisation, but close less than half of the gap."],
      ["FiTrendingDown", "Hurts plain-56", ORANGE, [["clipping 1.0", "29.25"], ["Xavier", "31.69"], ["LR 0.01", "32.60"], ["tanh", "33.30"], ["GN / LN", "46.89 / 52.59"]], "Clipping and a lower LR slow learning down rather than fixing the conditioning."],
      ["FiShield", "ResNet-56 was robust…", BLUE, [["init / clip / GELU", "9.41–9.96"], ["tanh", "18.99"], ["LR 0.01", "14.42"], ["no norm, LR 0.1", "diverged"]], "…to init, clipping and GELU. Without normalisation it diverged at LR 0.1; lower LRs were not tried, so this does not show shortcuts need BN in general."],
    ];
    const cw = (CW - 0.6) / 3;
    cs.forEach(([ic, h, col, rows, foot], i) => {
      const x = MX + i * (cw + 0.3), y = 1.75, hh = 4.1;
      card(s, x, y, cw, hh, { objectName: A(1 + i, "fade", "c" + i) });
      iconDot(s, ic, x + 0.25, y + 0.25, 0.58, col, A(1 + i, "fade", "i" + i));
      tx(s, h, { x: x + 0.95, y: y + 0.3, w: cw - 1.1, h: 0.5, fontSize: 16, bold: true, objectName: A(1 + i, "fade", "h" + i) });
      rows.forEach(([k, v], j) => {
        tx(s, k, { x: x + 0.3, y: y + 1.05 + j * 0.4, w: cw * 0.5, h: 0.36, fontSize: 13, color: INK, objectName: A(1 + i, "fade", "k" + i + j) });
        tx(s, v, { x: x + cw * 0.45, y: y + 1.05 + j * 0.4, w: cw * 0.55 - 0.3, h: 0.36, fontSize: 13, bold: true, color: col, align: "right", objectName: A(1 + i, "fade", "v" + i + j) });
      });
      tx(s, foot, { x: x + 0.3, y: y + 3.15, w: cw - 0.6, h: 0.85, fontSize: 12, color: SLATE, objectName: A(1 + i, "fade", "f" + i) });
    });
    card(s, MX, 6.05, CW, 0.65, { fill: { color: ICE }, line: { color: ICE, width: 0 }, objectName: A(4, "fade", "k") });
    tx(s, [{ text: "Answer to R4:  ", options: { bold: true } }, { text: "under our depth-56 architecture and training settings (one setting, one seed each), none of the evaluated alternatives matched the default ResNet-56. Further tuning may change individual results.", options: {} }],
      { x: MX + 0.3, y: 6.05, w: CW - 0.6, h: 0.65, fontSize: 14, valign: "middle", objectName: A(4, "fade", "kt") });
    s.addNotes(`[~45 s] Summarising R4. A smoother activation, GELU, and orthogonal initialisation help a little, but close less than half the gap. Clipping and a lower learning rate hurt: they slow training down rather than fixing the badly scaled gradients. GroupNorm and LayerNorm were worse than batch norm in this setting.
On the other side, the ResNet is robust to almost every change — initialisation, clipping, activation — except removing normalisation. So shortcuts and batch norm work together; neither alone is enough.
Our answer to R4, with the caveat of one depth and one setting each: the common remedies do not replace the shortcut.`);
  }

  // ---------------- 27. BASELINES CIFAR-10 ----------------
  {
    const s = slideContent("Results  ·  algorithm comparison", "In context: from the perceptron to ResNet", "Results");
    const labels = ["perceptron", "HOG + decision tree", "HOG + random forest", "MLP", "HOG + SVM", "plain-56", "small CNN", "ResNet-56", "ResNet-110"];
    const vals = [72.05, 68.54, 45.39, 41.91, 34.49, 23.23, 15.21, 9.90, 9.75];
    const z = labels.map(() => 0);
    const base = vals.map((v, i) => (i === 5 || i >= 7 ? 0 : v));
    const pl = vals.map((v, i) => (i === 5 ? v : 0));
    const rs = vals.map((v, i) => (i >= 7 ? v : 0));
    s.addChart(pres.charts.BAR, [{ name: "baselines", labels, values: base }, { name: "plain", labels, values: pl }, { name: "ResNet", labels, values: rs }],
      chartBase({ x: MX, y: 1.7, w: 8.0, h: 5.05, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 40, chartColors: ["9AA5B4", HEX.orange, HEX.blue],
        showValue: true, dataLabelPosition: "inEnd", dataLabelColor: "FFFFFF", dataLabelFormatCode: "0.0;;;", title: "CIFAR-10 test error (%)", showLegend: false,
        valAxisMinVal: 0, valAxisMaxVal: 80, valAxisMajorUnit: 20, valAxisLabelFormatCode: "0", catAxisOrientation: "maxMin", objectName: A(1, "fade", "ch") }));
    const rx = MX + 8.4, rw = MX + CW - rx;
    const pts = [
      ["Features matter", "HOG features cut the error of classical models sharply; convolutions are the next big step.", NAVY],
      ["Degradation wastes depth", "plain-56 (23.23%) is worse than the 8-layer small CNN (15.21%) on CIFAR-10 and CIFAR-100.", ORANGE],
      ["Residual connections help substantially", "ResNet-56 beats the matched plain-56 (9.90 vs 23.23%); ResNet-110 achieves the best results among these configurations.", BLUE],
      ["Vision Transformer (also residual)", "From scratch, 100 epochs: train 0.07%, test 18.64% — it overfits small data.", SLATE],
    ];
    pts.forEach(([h, b, col], i) => {
      const y = 1.75 + i * 1.25;
      tx(s, [{ text: h, options: { bold: true, fontSize: 14, color: col, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: INK } }],
        { x: rx, y, w: rw, h: 1.15, objectName: A(2 + i, "fade", "p" + i) });
    });
    s.addNotes(`[~50 s] To put the numbers in context, we compared with classical and simpler deep-learning models. The perceptron — Rosenblatt's 1958 linear model — gets 72 % error on CIFAR-10. Hand-crafted HOG features help classical models a lot; the SVM reaches 34.5 %. Convolutions are the next big step: a small 8-layer CNN reaches 15.2 %.
The striking point: plain-56 is WORSE than that small CNN, on CIFAR-10 and CIFAR-100. Degradation wastes all the extra depth. Add the shortcuts and the same 56 layers become the best model on every dataset.
A small Vision Transformer — which is also residual — fits the training set perfectly but generalises worse than the ResNets when trained from scratch on small data.`);
  }

  // ---------------- 28. BASELINES ALL DATASETS ----------------
  deferred.push(() => {
    const s = slideContent("Backup  ·  algorithm comparison", "The ranking holds on all three datasets", "Backup");
    const B = (t) => ({ text: t, options: { bold: true, color: BLUE } });
    const O = (t) => ({ text: t, options: { bold: true, color: ORANGE } });
    table(s, [
      ["Method", "Seeds", "CIFAR-10", "CIFAR-100", "SVHN"],
      ["Perceptron (Rosenblatt)", "1", "72.05", "91.58", "84.32"],
      ["HOG + decision tree", "1", "68.54", "93.05", "41.00"],
      ["HOG + random forest", "1", "45.39", "77.99", "24.34"],
      ["HOG + SVM", "1", "34.49", "70.48", "16.04"],
      ["MLP (3072-1024-512)", "3", "41.91", "69.89", "14.27"],
      ["Small CNN (6 conv + 2 FC)", "3", "15.21", "44.10", "4.70"],
      [O("plain-56"), "3", O("23.23"), O("63.43"), O("4.14")],
      [B("ResNet-56"), "3", B("9.90"), B("33.60"), B("3.68")],
      [B("ResNet-110"), "1 / 3 / 3", B("9.75"), B("33.07"), B("3.40")],
    ], { x: MX, y: 1.75, w: 8.4, colW: [3.0, 1.2, 1.4, 1.4, 1.4], fontSize: 12.5, rowH: 0.45, objectName: A(1, "fade", "tbl") });
    const rx = MX + 8.8, rw = MX + CW - rx;
    tx(s, "Test error (%), mean over seeds. Each method's settings were chosen on validation data, then tested once.", { x: rx, y: 1.8, w: rw, h: 0.9, fontSize: 12, color: SLATE, objectName: A(2, "fade", "n0") });
    const pts = [
      ["SVHN is the exception for plain-56", "There it beats the small CNN (4.14 vs 4.70): on easy data, 56 plain layers still train."],
      ["MLP vs HOG + SVM flips", "SVM is better on CIFAR-10, the MLP on CIFAR-100 and SVHN."],
    ];
    pts.forEach(([h, b], i) => tx(s, [{ text: h, options: { bold: true, fontSize: 14, breakLine: true } }, { text: b, options: { fontSize: 12.5, color: INK } }],
      { x: rx, y: 2.9 + i * 1.45, w: rw, h: 1.3, objectName: A(3 + i, "fade", "p" + i) }));
    s.addNotes(`Backup slide. The full comparison across the three datasets, for questions. The ranking holds: ResNets best everywhere, then the small CNN, then HOG + SVM and the MLP, then the random forest, with the perceptron and the decision tree last. The only exception for plain-56 is SVHN, where 56 plain layers still train well enough to beat the small CNN.`);
  });

  // ---------------- 29. DEMO ----------------
  {
    const s = slideContent("Results  ·  live demonstration", "Demo: see degradation on a single image", "Results");
    const steps = [["FiSliders", "1. Choose", "plain or ResNet, depth 20 / 56 / 110"], ["FiImage", "2. Pick an image", "random validation image, or upload your own picture"], ["FiEye", "3. Predict", "class probabilities for the chosen model"], ["FiGrid", "4. Compare", "all six models on the same image, plus accuracy on 200 images"]];
    const sw = (CW - 0.9) / 4;
    steps.forEach(([ic, h, d], i) => {
      const x = MX + i * (sw + 0.3), y = 1.8;
      card(s, x, y, sw, 2.15, { objectName: A(1 + i, "fade", "c" + i) });
      iconDot(s, ic, x + 0.25, y + 0.25, 0.58, NAVY, A(1 + i, "fade", "i" + i));
      tx(s, h, { x: x + 0.25, y: y + 1.0, w: sw - 0.5, h: 0.4, fontSize: 16, bold: true, objectName: A(1 + i, "fade", "h" + i) });
      tx(s, d, { x: x + 0.25, y: y + 1.4, w: sw - 0.5, h: 0.7, fontSize: 12.5, color: SLATE, objectName: A(1 + i, "fade", "d" + i) });
    });
    const cw = (CW - 0.3) / 2, y2 = 4.2;
    card(s, MX, y2, cw, 2.5, { fill: { color: ICE }, line: { color: ICE, width: 0 }, objectName: A(5, "fade", "e") });
    tx(s, [{ text: "What to expect", options: { bold: true, fontSize: 16, breakLine: true } },
      { text: "plain-110: close to guessing (≈ 10% per class)", options: { bullet: { indent: 14 }, color: ORANGE, bold: true, breakLine: true } },
      { text: "ResNet-110: right about 9 times in 10, and confident", options: { bullet: { indent: 14 }, color: BLUE, bold: true, breakLine: true } },
      { text: "ResNets can also be confidently wrong — worth showing", options: { bullet: { indent: 14 } } }],
      { x: MX + 0.3, y: y2 + 0.25, w: cw - 0.6, h: 2.1, fontSize: 14, paraSpaceAfter: 6, objectName: A(5, "fade", "et") });
    card(s, MX + cw + 0.3, y2, cw, 2.5, { objectName: A(6, "fade", "v") });
    tx(s, [{ text: "Verified to match training", options: { bold: true, fontSize: 16, breakLine: true } },
      { text: "Re-run on all 5,000 validation images on CPU: per-class counts within 1 image of the GPU logs (ResNet-56 9.10 vs 9.10%; plain-110 83.06 vs 83.06%). Uses validation images only — never the test set.", options: { fontSize: 13, breakLine: true } },
      { text: "python demo/app_gradio.py   ·   python demo/app.py", options: { fontSize: 12, color: SLATE, bold: true } }],
      { x: MX + cw + 0.6, y: y2 + 0.25, w: cw - 0.6, h: 2.1, paraSpaceAfter: 6, objectName: A(6, "fade", "vt") });
    s.addNotes(`[~60 s, or switch to the live demo] We built a small demo, in a browser version with Gradio and a desktop version with Tkinter. You pick plain or ResNet and a depth, pick a validation image or upload your own, and see the prediction. "Compare" runs all six models on the same image.
What to expect: plain-110 spreads its probability roughly evenly — it's guessing — while ResNet-110 is right about nine times in ten. ResNets can also be confidently wrong, which is a good reminder that accuracy isn't everything.
We verified the demo uses exactly the trained models: re-running all six on the 5,000 validation images reproduces the logged errors to within one image per class.`);
  }

  // ---------------- 30. SYNTHESIS ----------------
  pres.addSection({ title: "Discussion" });
  {
    const s = slideContent("Discussion", "So why do residual networks work?", "Discussion");
    const rows = [
      { col: ORANGE, label: "Plain, deep", steps: ["Product of L Jacobians", "Weight and activation gradients spread over ~10 orders of magnitude at init", "First-layer weight gradients collapse after warm-up (≈ 10⁻⁵)", "Training error rises: degradation"] },
      { col: BLUE, label: "ResNet, same depth", steps: ["Product of (I + Jacobian)", "All layers within ≈ 2 orders of magnitude", "Every layer keeps learning", "Training error falls with depth"] },
    ];
    rows.forEach((r, i) => {
      const y = 1.95 + i * 1.85;
      tx(s, r.label, { x: MX, y: y + 0.25, w: 1.9, h: 0.8, fontSize: 16, bold: true, color: r.col, valign: "middle", objectName: A(1 + i * 2, "fade", "l" + i) });
      const n = r.steps.length, bw = 2.35, gap = (CW - 2.1 - n * bw) / (n - 1);
      r.steps.forEach((t, j) => {
        const x = MX + 2.1 + j * (bw + gap);
        s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x, y, w: bw, h: 1.3, fill: { color: r.col, transparency: j === n - 1 ? 0 : 88 }, line: { color: r.col, width: 1 },
          color: j === n - 1 ? WHITE : INK, bold: j === n - 1, fontSize: 13, align: "center", valign: "middle", margin: 6, objectName: A(1 + i * 2 + (j > 1 ? 1 : 0), "wipe", "b" + i + j) });
        if (j < n - 1) s.addShape(pres.shapes.LINE, { x: x + bw + 0.06, y: y + 0.65, w: gap - 0.12, h: 0, line: { color: r.col, width: 2, endArrowType: "triangle" }, objectName: A(1 + i * 2 + (j > 0 ? 1 : 0), "wipe", "a" + i + j) });
      });
    });
    card(s, MX, 5.75, CW, 0.95, { fill: { color: NAVY }, line: { color: NAVY, width: 0 }, objectName: A(5, "fade", "ans") });
    tx(s, [{ text: "Our answer:  ", options: { bold: true, color: ICE } }, { text: "depth is not the problem — a badly conditioned backward signal is. The identity shortcut keeps every layer's gradient on a common scale, so all layers can be trained together.", options: { color: WHITE } }],
      { x: MX + 0.35, y: 5.75, w: CW - 0.7, h: 0.95, fontSize: 15, valign: "middle", objectName: A(5, "fade", "anst") });
    s.addNotes(`[~60 s] Putting the evidence together. In a deep plain network the backward signal is a product of many Jacobians. With batch norm it doesn't vanish at the start — it explodes toward the input, so layers live on wildly different scales. After warm-up the early layers of the deepest nets receive almost no gradient and stop learning. The result is rising training error: degradation.
In a ResNet of the same depth, every factor contains the identity. All layers stay within about two orders of magnitude, every layer keeps learning, and training error falls with depth.
So our answer: depth itself is not the problem; a badly conditioned backward signal is. The shortcut fixes the conditioning. This is our interpretation — consistent with the measurements and with theory, but not a controlled causal proof.`);
  }

  // ---------------- 31. PAPER vs OURS ----------------
  {
    const s = slideContent("Discussion  ·  paper vs our findings", "What we confirmed, refined and added", "Discussion");
    const V = (t, c) => ({ text: t, options: { bold: true, color: c } });
    table(s, [
      ["Claim", "Paper (He et al., 2016)", "Our evidence", "Verdict"],
      ["Deeper plain nets degrade", "plain-56 worse than plain-20", "train 21.98% vs 8.65% (3 seeds)", V("Confirmed", TEAL)],
      ["Shortcuts fix it", "ResNets gain from depth", "train error falls 8 → 164 (matched sweep); ResNet-218 trains (separate 182-epoch run)", V("Confirmed", TEAL)],
      ["CIFAR-10 error levels", "8.75 / 7.51 / 7.17 / 6.97", "8.48 / 7.76 / 7.35 / 7.60", V("Close (≤ 0.63)", TEAL)],
      ["Not vanishing gradients", "BN keeps signals healthy", "no vanishing at init: weight and block-output gradients both explode toward the input; first-layer weight gradients collapse later", V("Refined", BLUE)],
      ["ResNet responses smaller", "generally smaller", "clear at 110, not at 20 or 56", V("Partly", ORANGE)],
      ["Critical depth", "not measured", "observed between tested depths 20 and 32 (depth 32: 1 seed)", V("New", NAVY)],
      ["Other datasets / other fixes", "not studied", "holds on CIFAR-100 and SVHN; no tested alternative matched ResNet-56 (1 seed each)", V("New", NAVY)],
    ], { x: MX, y: 1.75, w: CW, colW: [2.7, 2.9, 4.83, 1.7], fontSize: 12.5, rowH: 0.56, objectName: A(1, "fade", "tbl") });
    s.addNotes(`[~45 s] To be clear about what is the paper's and what is ours. We confirmed degradation and the ResNet fix, and our reproduction is close to the paper's numbers.
We refined the paper's claim about gradients: they don't vanish at initialisation, as the paper said, but they are far from healthy — they explode toward the input, and later the early layers starve.
The paper's claim about smaller responses we reproduce only in part. And the critical depth, the cross-dataset study and the alternative fixes are new contributions of this project.`);
  }

  // ---------------- 32. CHALLENGES ----------------
  {
    const s = slideContent("Honest assessment  ·  part 1 of 2", "Challenges, Limitations & Lessons Learned", "Discussion");
    tx(s, "Challenges we hit, and how we handled them", { x: MX, y: 1.6, w: CW, h: 0.35, fontSize: 15, bold: true, color: BLUE, objectName: A(1, "fade", "h") });
    const rows = [
      ["FiZap", "float16 overflow in deep plain nets", "plain-110's first gradient (2.9 × 10⁵) overflowed float16; 2 smoke runs died.", "Added a guard: measure the gradient in float32 first; if too large, train in float32. Checked plain-110 also fails in float32."],
      ["FiAlertTriangle", "Our first guard threshold was wrong", "Set at 10⁴ from only two data points; plain-80 (6,623) slipped under it and diverged.", "Lowered to 10³, re-ran plain-80 in float32, kept the failed run on record."],
      ["FiWifiOff", "Laptop sleep killed cloud jobs", "Downloads cancelled 2× when Windows turned Wi-Fi off.", "Switched to deployed jobs owned by the cloud (modal deploy + spawn)."],
      ["FiDollarSign", "A $25 total budget", "Full-recipe runs for everything would cost several times more.", "Timed every config first, 40-epoch schedule, launcher refuses runs over $24. Used ≈ $15.6."],
      ["FiTool", "Tooling bugs", "Launcher showed running jobs as crashed; laptop could not read numpy/torch objects.", "Fixed and documented; re-scored saved results instead of re-running."],
    ];
    const y0 = 2.05, rh = 0.93;
    rows.forEach(([ic, h, p, f], i) => {
      const y = y0 + i * rh;
      if (i % 2 === 0) card(s, MX, y, CW, rh - 0.06, { objectName: A(2 + i, "fade", "bg" + i) });
      iconDot(s, ic, MX + 0.2, y + 0.17, 0.52, i < 2 ? ORANGE : NAVY, A(2 + i, "fade", "i" + i));
      tx(s, h, { x: MX + 0.9, y: y + 0.08, w: 3.0, h: rh - 0.2, fontSize: 13.5, bold: true, valign: "middle", objectName: A(2 + i, "fade", "h" + i) });
      tx(s, p, { x: MX + 4.0, y: y + 0.08, w: 3.9, h: rh - 0.2, fontSize: 12, color: SLATE, valign: "middle", objectName: A(2 + i, "fade", "p" + i) });
      tx(s, [{ text: "→  ", options: { bold: true, color: BLUE } }, { text: f, options: {} }], { x: MX + 8.1, y: y + 0.08, w: CW - 8.25, h: rh - 0.2, fontSize: 12, valign: "middle", objectName: A(2 + i, "fade", "f" + i) });
    });
    s.addNotes(`[~75 s] Now the honest part. These are real problems we hit.
The biggest: float16 overflow. Deep plain nets have huge gradients at initialisation — 290,000 for plain-110 — which overflow half precision, so training stopped. We added a guard that measures the gradient in float32 first and switches that run to float32. We also checked that plain-110 fails in float32 too, so float16 is not what we're blaming as degradation.
Our first threshold was wrong — set from only two points — and plain-80 slipped through and diverged. We lowered it, re-ran plain-80 in float32, and kept the failed run in our records.
Others: the laptop going to sleep killed cloud jobs, so we moved to cloud-owned jobs; a 25-dollar budget forced the 40-epoch schedule and a budget guard; and some tooling bugs, all fixed and documented.`);
  }

  // ---------------- 33. LIMITATIONS & LESSONS ----------------
  {
    const s = slideContent("Honest assessment  ·  part 2 of 2", "Challenges, Limitations & Lessons Learned", "Discussion");
    const cw = (CW - 0.4) / 2;
    card(s, MX, 1.7, cw, 5.0, { fill: { color: ORANGE, transparency: 92 }, line: { color: WHITE, width: 0, transparency: 100 }, objectName: A(1, "fade", "l") });
    tx(s, "Limitations of our results", { x: MX + 0.3, y: 1.85, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true, color: ORANGE, objectName: A(1, "fade", "lh") });
    const lim = [
      "40-epoch schedule outside the reproduction: fair between families, but absolute errors are above the paper's",
      "Few seeds: 3 for main comparisons; 1 for other depths, the reproduction and every ablation",
      "Ablations: one depth (56), one setting per technique, no tuning; no lower LR tried for the unnormalised ResNet",
      "ResNet-110 at the full recipe and ResNet-1202 not run (budget)",
      "Plain-80/110/164 trained in float32, the rest in float16 (Gate 5 shows plain-110 fails in float32 too)",
      "Gradient evidence is correlational; activation gradients analysed at initialisation only (training-time claims use weight gradients)",
    ];
    tx(s, lim.map((t, j) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: j < lim.length - 1 } })), { x: MX + 0.3, y: 2.35, w: cw - 0.6, h: 4.25, fontSize: 13, paraSpaceAfter: 7, objectName: A(2, "fade", "lt") });
    const rx = MX + cw + 0.4;
    card(s, rx, 1.7, cw, 5.0, { fill: { color: BLUE, transparency: 92 }, line: { color: WHITE, width: 0, transparency: 100 }, objectName: A(3, "fade", "r") });
    tx(s, "Lessons learned", { x: rx + 0.3, y: 1.85, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true, color: BLUE, objectName: A(3, "fade", "rh") });
    const les = [
      ["Measure before you plan", "a 6-cent timing test set the whole budget"],
      ["Gate before you spend", "the smoke runs found the float16 problem before the real runs did"],
      ["Numerics can fake a result", "always check that a failure is not caused by precision"],
      ["Failures are data", "diverged runs are recorded, never silently retried"],
      ["Protect the test set", "choose on validation, test once; an audit script checked every number on our slides"],
    ];
    const runs = [];
    les.forEach(([h, b], j) => {
      runs.push({ text: h + ":  ", options: { bold: true, bullet: { indent: 14 } } });
      runs.push({ text: b, options: { breakLine: j < les.length - 1 } });
    });
    tx(s, runs, { x: rx + 0.3, y: 2.35, w: cw - 0.6, h: 4.25, fontSize: 13, paraSpaceAfter: 9, objectName: A(4, "fade", "rt") });
    s.addNotes(`[~60 s] The limitations, stated before you have to ask. Most experiments used a 40-epoch schedule, so absolute errors are higher than the paper's — but identical for both families. Seeds are few: three for the main comparisons, one elsewhere, including every ablation. The ablations cover one depth and one setting each. We could not afford ResNet-1202 or a full-recipe ResNet-110. The deepest plain nets trained in float32, the rest in float16 — our Gate 5 check suggests this doesn't change conclusions. And the gradient evidence is correlational.
What we learned: measure before you plan, gate before you spend, check that numerics aren't faking a result, treat failures as data, and protect the test set. Every number on these slides was checked by an audit script against our result files.`);
  }

  // ---------------- 34. CONCLUSION ----------------
  pres.addSection({ title: "Closing" });
  {
    const s = withNotes(pres.addSlide({ masterName: "Dark", sectionTitle: "Closing" }), "conclusion");
    tx(s, "CONCLUSION", { x: MX, y: 0.45, w: 6, h: 0.32, fontSize: 12, bold: true, color: ICE, charSpacing: 3 });
    tx(s, "Conclusion & Key Takeaways", { x: MX, y: 0.8, w: CW, h: 0.8, fontSize: 32, bold: true, color: WHITE, valign: "middle" });
    const tk = [
      ["FiTrendingDown", "Plain nets degrade early", "Observed between tested depths 20 and 32 on CIFAR-10; at 110 layers they fail on all three datasets."],
      ["FiLayers", "ResNets turn depth into an asset", "Same parameters as plain; training error falls up to 164 layers. A separate 182-epoch ResNet-218 trains to 0.01%."],
      ["FiActivity", "The gradient story", "With BN, plain weight and activation gradients explode toward the input; later first-layer weight gradients collapse."],
      ["FiSliders", "No tested substitute", "At depth 56 (1 setting, 1 seed each) no alternative matched ResNet-56; tuning might change this."],
      ["FiCheckCircle", "Reproducible and honest", "Close to the paper (≤ 0.63 points); every run logged, failures included."],
    ];
    tk.forEach(([ic, h, b], i) => {
      const y = 1.85 + i * 0.83;
      iconDot(s, ic, MX, y + 0.05, 0.56, BLUE, A(1 + i, "fade", "i" + i));
      tx(s, [{ text: h + "   ", options: { bold: true, color: WHITE, fontSize: 16 } }, { text: b, options: { color: HEX.mutedOnDark, fontSize: 14 } }],
        { x: MX + 0.85, y: y, w: CW - 0.85, h: 0.7, valign: "middle", objectName: A(1 + i, "fade", "t" + i) });
    });
    s.addShape(pres.shapes.LINE, { x: MX, y: 6.15, w: 1.2, h: 0, line: { color: BLUE, width: 3 }, objectName: A(6, "wipe", "rule") });
    tx(s, "Depth was never the enemy — a badly conditioned backward signal was. One “+ x” fixes the conditioning, and depth becomes an asset.",
      { x: MX, y: 6.3, w: CW, h: 0.75, fontSize: 18, italic: true, bold: true, color: WHITE, objectName: A(6, "fade", "final") });
    s.addNotes(`[~60 s] To conclude. Plain networks degrade early — between 20 and 32 layers on CIFAR-10 — and fail completely at 110 layers on every dataset we tried. ResNets with exactly the same parameters turn depth into an asset, down to 0.01 % training error at 218 layers.
The gradients explain why: with batch norm, plain gradients don't vanish at first — they explode toward the input, spreading over ten orders of magnitude, and later the early layers starve. Common remedies don't replace the shortcut.
Our reproduction is close to the paper, and every run, including the failures, is on record.
Final message: depth was never the enemy — a badly conditioned backward signal was. One "+ x" fixes the conditioning, and depth becomes an asset.`);
  }

  // ---------------- 35. REFERENCES ----------------
  {
    const s = slideContent("References", "References", "Closing");
    const refs = [
      "Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. arXiv:1607.06450.",
      "Balduzzi, D., Frean, M., Leary, L., Lewis, J. P., Ma, K. W.-D., & McWilliams, B. (2017). The shattered gradients problem: If resnets are the answer, then what is the question? ICML.",
      "Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. IEEE Trans. Neural Networks, 5(2).",
      "Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32.",
      "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20, 273–297.",
      "Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. CVPR.",
      "Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. ICLR.",
      "Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS.",
      "Goyal, P., et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. arXiv:1706.02677.",
      "He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers. ICCV.",
      "He, K., Zhang, X., Ren, S., & Sun, J. (2016a). Deep residual learning for image recognition. CVPR.",
      "He, K., Zhang, X., Ren, S., & Sun, J. (2016b). Identity mappings in deep residual networks. ECCV.",
      "Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415.",
      "Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. ICML.",
      "Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Tech. report, University of Toronto.",
      "Micikevicius, P., et al. (2018). Mixed precision training. ICLR.",
      "Netzer, Y., Wang, T., Coates, A., Bissacco, A., Wu, B., & Ng, A. Y. (2011). Reading digits in natural images with unsupervised feature learning. NIPS Workshop.",
      "Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. ICML.",
      "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS.",
      "Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. Psychological Review, 65(6), 386–408.",
      "Saxe, A. M., McClelland, J. L., & Ganguli, S. (2014). Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. ICLR.",
      "Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway networks. arXiv:1505.00387.",
      "Veit, A., Wilber, M., & Belongie, S. (2016). Residual networks behave like ensembles of relatively shallow networks. NeurIPS.",
      "Wu, Y., & He, K. (2018). Group normalization. ECCV.",
      "Yang, G., Pennington, J., Rao, V., Sohl-Dickstein, J., & Schoenholz, S. S. (2019). A mean field theory of batch normalization. ICLR.",
    ];
    const half = 13, cw = (CW - 0.4) / 2;
    [refs.slice(0, half), refs.slice(half)].forEach((col, i) => {
      tx(s, col.map((t, j) => ({ text: t, options: { breakLine: j < col.length - 1, indentLevel: 0 } })),
        { x: MX + i * (cw + 0.4), y: 1.7, w: cw, h: 5.15, fontSize: 9.5, color: INK, paraSpaceAfter: 4.5, objectName: A(1 + i, "fade", "r" + i) });
    });
    s.addNotes(`References in APA style. The foundational paper is He et al. 2016a; Identity Mappings (2016b) and Veit et al. support the gradient-path view; Balduzzi et al. and Yang et al. give the theory for exploding gradients in batch-normalised plain networks; the remaining entries are the methods, datasets and baselines we used.`);
  }

  // ---------------- 36. THANK YOU ----------------
  {
    const s = withNotes(pres.addSlide({ masterName: "Dark", sectionTitle: "Closing" }), "thanks");
    tx(s, "Thank You", { x: MX, y: 2.6, w: CW, h: 1.4, fontSize: 60, bold: true, color: WHITE, align: "center", valign: "middle", objectName: A(1, "fade", "t") });
    s.addShape(pres.shapes.LINE, { x: W / 2 - 0.6, y: 4.2, w: 1.2, h: 0, line: { color: BLUE, width: 3 }, objectName: A(2, "wipe", "r") });
    tx(s, "Questions?", { x: MX, y: 4.4, w: CW, h: 0.6, fontSize: 20, color: HEX.mutedOnDark, align: "center", objectName: A(2, "fade", "q") });
    s.addNotes(`Thank you. We're happy to take questions — backup slides with every table, every failed run and the full training details follow after this slide.`);
  }

  // ================= APPENDIX =================
  pres.addSection({ title: "Backup" });
  {
    const s = pres.addSlide({ masterName: "Dark", sectionTitle: "Backup" });
    tx(s, "BACKUP SLIDES", { x: MX, y: 2.7, w: CW, h: 0.35, fontSize: 13, bold: true, color: ICE, charSpacing: 3 });
    tx(s, "Details for questions", { x: MX, y: 3.1, w: CW, h: 0.9, fontSize: 40, bold: true, color: WHITE });
    tx(s, "Training details and deviations · every failed run · gate results · timing and cost · full result tables · extra figures · how to reproduce",
      { x: MX, y: 4.1, w: 10, h: 0.8, fontSize: 15, color: HEX.mutedOnDark });
    s.addNotes("Backup slides: not presented unless asked.");
  }
  deferred.forEach((f) => f());
  // B1 deviations
  {
    const s = slideContent("Backup  ·  method details", "Every deviation from the paper, and why", "Backup");
    table(s, [
      ["#", "Paper (He et al., 2016)", "Ours", "Why"],
      ["D1", "schedule chosen on 45k/5k split; final training set unclear", "45,000 training images everywhere", "validation set never touches training"],
      ["D2", "warm-up (LR 0.01) only for ResNet-110, until train error < 80%", "400 iterations at LR × 0.1 for every run", "same rule for every depth and family; fair"],
      ["D3", "subtract the per-pixel mean", "subtract per-pixel mean, then divide by per-channel std", "standard practice; padding value is still the mean image"],
      ["D4", "float32", "float16 (AMP), float32 if the init gradient > 10³", "speed; guard prevents overflow failures"],
      ["—", "64k iterations (182 epochs) everywhere", "182 epochs for reproduction only; 40 epochs elsewhere", "budget; same for plain and ResNet"],
      ["—", "ResNet-1202", "ResNet-218 instead", "budget"],
      ["—", "ResNet-164 (bottleneck, Identity Mappings)", "basic-block 164, named 'basic-164'", "same builder as all other depths"],
    ], { x: MX, y: 1.75, w: CW, colW: [0.6, 3.9, 3.9, 3.73], fontSize: 12, rowH: 0.56 });
    s.addNotes("If asked about differences from the paper: these are all documented, and plain and ResNet always share the same settings.");
  }
  // B2 every failure
  {
    const s = slideContent("Backup  ·  transparency", "Every failed run and attempt, on record", "Backup");
    table(s, [
      ["What", "Outcome", "Cause", "What we did"],
      ["Dataset download, attempts 1 & 3", "cancelled", "laptop sleep turned Wi-Fi off; job owned by laptop", "deploy + spawn (cloud-owned jobs)"],
      ["Dataset download, attempt 2", "cancelled", "laptop could not deserialize a PyTorch version object", "convert to str"],
      ["Dataset download, attempt 4", "stopped by us", "switch CIFAR to MD5-verified Hugging Face copies (official server ≈ 30–60 KB/s)", "attempt 5: all passed in < 1 min"],
      ["Split job, first run", "summary unreadable", "numpy floats; numpy not on laptop", "plain floats; identical deterministic re-run"],
      ["Smoke: CIFAR-100 & SVHN plain-110", "diverged", "float16 overflow (every step skipped)", "float32 guard (Gate 5)"],
      ["Gate 3, first version", "tested nothing", "runs finished before the cancel", "longer runs; passed"],
      ["plain-80, step 2, seed 0", "diverged", "init gradient 6,623 < guard 10⁴ → float16", "guard → 10³; re-run in float32 (59.66% val)"],
      ["ResNet-56, no normalisation", "diverged in epoch 1", "LR 0.1 without normalisation (also in float32)", "kept as an R4 result"],
    ], { x: MX, y: 1.75, w: CW, colW: [3.0, 1.7, 4.2, 3.23], fontSize: 11.5, rowH: 0.52 });
    s.addNotes("Every failure is reported in the project log and the report. The two diverged training runs are results, not hidden.");
  }
  // B3 gates
  {
    const s = slideContent("Backup  ·  safety gates", "Gate results in detail", "Backup");
    table(s, [
      ["Gate", "What it checked", "Result"],
      ["1  Unit tests", "split stratified/disjoint/reproducible; stats from train only; parameter counts = paper's table; probe = autograd; LR schedule; augmentation; resume gives the same model; divergence detection; trainer never loads the test set; ViT and ablation options train", "14 / 14 passed on a T4"],
      ["2  Smoke runs", "every variant × dataset, 2 epochs on 1,280 images, incl. checkpoint + resume; timing of depths 80 / 164 and ViT", "25 / 27; 2 plain-110 float16 failures"],
      ["3  Interruptions", "(a) cancel ResNet-56 after epoch 2 and relaunch; (b) run hits its own time limit, then resumes", "passed: resumed once, every epoch exactly once"],
      ["4  Pilot", "full 182-epoch ResNet-20 vs paper; speed vs forecast", "8.44% val: rough check only, the paper's 8.75% is test error on a different split; 4.08 s/epoch"],
      ["5  AMP vs float32", "plain-56, plain-110, unnormalised ResNet-56, 5 epochs each in both precisions", "plain-56 agrees (62.46 vs 62.14% val); plain-110 only trains in float32 (89.62%)"],
    ], { x: MX, y: 1.75, w: CW, colW: [2.0, 6.73, 3.4], fontSize: 12, rowH: 0.75 });
    s.addNotes("Gate 5 is the key check that float16 is not what we are measuring as degradation: plain-110 also fails in float32.");
  }
  // B4 timing/cost
  {
    const s = slideContent("Backup  ·  compute", "Timing test: why a T4, and what the project cost", "Backup");
    table(s, [
      ["Config (seconds per epoch)", "T4", "L4"],
      ["ResNet 8 / 20 / 44", "2.3 / 4.4 / 9.2", "2.1 / 4.4 / 8.6"],
      ["ResNet 56 / 110 / 218", "11.4 / 21.9 / 42.1", "10.7 / 20.4 / 40.5"],
      ["plain 56 / 110", "10.4 / 20.0", "9.9 / 19.6"],
      ["ResNet-56 in float32", "25.9", "10.3"],
      ["ResNet-56 + per-step gradient norms", "11.5", "11.3"],
      ["ResNet-56 with GroupNorm", "16.5", "11.4"],
    ], { x: MX, y: 1.75, w: 7.3, colW: [3.7, 1.8, 1.8], fontSize: 12.5, rowH: 0.5 });
    const rx = MX + 7.7, rw = MX + CW - rx;
    const st = [["$0.057", "cost of the whole timing test"], ["T4", "lower cost per epoch with float16 (≈ $0.73/h incl. CPU + memory)"], ["≈ $15.6 / $24", "spent by the end of test evaluation"]];
    st.forEach(([v, l], i) => {
      const y = 1.8 + i * 1.55;
      card(s, rx, y, rw, 1.35);
      tx(s, v, { x: rx + 0.3, y: y + 0.12, w: rw - 0.6, h: 0.65, fontSize: 30, bold: true, color: BLUE });
      tx(s, l, { x: rx + 0.3, y: y + 0.8, w: rw - 0.6, h: 0.45, fontSize: 12, color: SLATE });
    });
    tx(s, "Measured: 20 warm-up + 100 timed iterations per config, batch 128, data and augmentation on the GPU.", { x: MX, y: 5.45, w: 7.3, h: 0.6, fontSize: 12, color: SLATE });
    s.addNotes("The T4 is slower in float32 but cheaper per epoch in float16, which most runs used. The budget guard in the launcher refused any launch that could take the total over $24.");
  }
  // B5 degradation table
  {
    const s = slideContent("Backup  ·  R1 / R2 full table", "CIFAR-10 depth sweep, all numbers (40 epochs)", "Backup");
    const d = [["8", "1", "13.12", "15.30", "15.20", "13.49", "15.04", "15.12"], ["14", "1", "8.44", "12.36", "12.38", "7.61", "11.84", "11.93"], ["20", "3", "8.65", "12.40", "12.92 ± 0.19", "6.26", "10.71", "10.88 ± 0.15"],
      ["32", "1", "10.53", "14.22", "14.41", "5.01", "10.60", "10.00"], ["44", "1", "15.96", "17.74", "18.82", "4.36", "9.74", "10.43"], ["56", "3", "21.98", "23.00", "23.23 ± 1.38", "3.93", "9.75", "9.90 ± 0.38"],
      ["80", "1", "61.32", "59.66", "59.50", "3.68", "9.28", "10.10"], ["110", "1", "82.34", "83.06", "82.93", "3.42", "9.16", "9.75"], ["164", "1", "89.91", "89.80", "89.77", "3.08", "9.96", "10.00"]];
    table(s, [["Depth", "Seeds", "plain train", "plain val", "plain test", "ResNet train", "ResNet val", "ResNet test"], ...d],
      { x: MX, y: 1.75, w: CW, colW: [1.1, 1.0, 1.6, 1.6, 1.85, 1.65, 1.6, 1.73], fontSize: 12.5, rowH: 0.47 });
    tx(s, "Error (%). Plain-80/110/164 trained in float32 by the guard. Plain-80 seed 0 first diverged in float16; the float32 re-run is shown.", { x: MX, y: 6.6, w: CW, h: 0.35, fontSize: 11, color: SLATE });
    s.addNotes("Full numbers behind the depth charts. ± is the standard deviation of test error over three seeds.");
  }
  // B6 ablation table
  {
    const s = slideContent("Backup  ·  R4 full table", "All ablations at depth 56 (CIFAR-10, 40 epochs)", "Backup");
    const r = [
      ["default: BN, ReLU, He (3 seeds)", "21.98 / 23.23", "3.93 / 9.90"], ["GroupNorm", "47.96 / 46.89", "18.57 / 20.76"], ["LayerNorm", "53.96 / 52.59", "16.70 / 18.36"],
      ["no normalisation", "90.35 / 90.00", "diverged"], ["Xavier init", "32.06 / 31.69", "3.89 / 9.84"], ["orthogonal init", "20.19 / 21.42", "3.53 / 9.96"],
      ["zero-init last BN of block", "n/a (ResNet only)", "6.58 / 11.64"], ["gradient clipping 1.0", "28.72 / 29.25", "3.75 / 9.41"], ["GELU", "16.12 / 18.01", "3.52 / 9.44"],
      ["tanh", "34.20 / 33.30", "17.08 / 18.99"], ["learning rate 0.01", "32.02 / 32.60", "10.12 / 14.42"]];
    table(s, [["Setting (one change)", "plain-56 train / test", "ResNet-56 train / test"], ...r], { x: MX, y: 1.75, w: 9.5, colW: [3.9, 2.8, 2.8], fontSize: 12.5, rowH: 0.42 });
    tx(s, "Error (%). All variants single seed (0) unless noted. Depth 56 was chosen from validation results: the deepest depth where plain still trains but is clearly degraded.",
      { x: MX + 9.85, y: 1.8, w: CW - 9.85, h: 2.5, fontSize: 12, color: SLATE });
    s.addNotes("Full ablation table. Remember the seed spread: plain sd 1.38, ResNet sd 0.38.");
  }
  // B7 cross-dataset table
  {
    const s = slideContent("Backup  ·  R3 full table", "Cross-dataset results with train, validation and test", "Backup");
    const rows = [
      ["CIFAR-10", "20", "8.65 / 12.40 / 12.92", "6.26 / 10.71 / 10.88"], ["CIFAR-10", "56", "21.98 / 23.00 / 23.23", "3.93 / 9.75 / 9.90"], ["CIFAR-10", "110 (1 seed)", "82.34 / 83.06 / 82.93", "3.42 / 9.16 / 9.75"],
      ["CIFAR-100", "20", "34.65 / 42.40 / 41.48", "27.85 / 37.92 / 37.59"], ["CIFAR-100", "56", "62.23 / 63.59 / 63.43", "17.69 / 34.08 / 33.60"], ["CIFAR-100", "110", "96.26 / 96.40 / 96.21", "14.23 / 33.34 / 33.07"],
      ["SVHN", "20", "1.28 / 4.91 / 3.74", "1.20 / 4.74 / 3.88"], ["SVHN", "56", "3.08 / 5.66 / 4.14", "0.77 / 4.51 / 3.68"], ["SVHN", "110", "80.95 / 80.95 / 80.20", "0.54 / 4.34 / 3.40"]];
    table(s, [["Dataset", "Depth", "plain train / val / test", "ResNet train / val / test"], ...rows], { x: MX, y: 1.75, w: 9.6, colW: [1.8, 1.6, 3.1, 3.1], fontSize: 12.5, rowH: 0.45 });
    tx(s, "Error (%), mean of 3 seeds unless noted, 40 epochs. SVHN test error is about 1 point below validation for the convolutional networks only (e.g. ResNet-56: 4.51 val, 3.68 test).",
      { x: MX + 9.95, y: 1.8, w: CW - 9.95, h: 3, fontSize: 12, color: SLATE });
    s.addNotes("Full cross-dataset numbers.");
  }
  // B8 balanced error
  {
    const s = slideContent("Backup  ·  per-class view", "Balanced and worst-class error", "Backup");
    const rows = [
      ["CIFAR-10", "plain-56", "23.23", "23.23", "44.50"], ["CIFAR-10", "ResNet-56", "9.90", "9.90", "22.07"], ["CIFAR-10", "plain-110", "82.93", "82.93", "100.00"], ["CIFAR-10", "ResNet-110", "9.75", "9.75", "21.10"],
      ["CIFAR-100", "plain-110", "96.21", "96.21", "100.00"], ["CIFAR-100", "ResNet-110", "33.07", "33.07", "66.33"],
      ["SVHN", "plain-56", "4.14", "4.42", "6.50"], ["SVHN", "ResNet-56", "3.68", "3.89", "5.44"], ["SVHN", "plain-110", "80.20", "89.80", "100.00"], ["SVHN", "ResNet-110", "3.40", "3.57", "5.15"]];
    table(s, [["Dataset", "Model", "Test error", "Balanced error", "Worst class"], ...rows], { x: MX, y: 1.75, w: 9.0, colW: [1.9, 1.9, 1.7, 1.8, 1.7], fontSize: 12.5, rowH: 0.42 });
    tx(s, "CIFAR is balanced, so balanced error equals test error. On imbalanced SVHN, plain-110's balanced error (89.80%) shows it mostly predicts frequent digits; a worst class of 100% means some class is never predicted correctly.",
      { x: MX + 9.35, y: 1.8, w: CW - 9.35, h: 3.2, fontSize: 12, color: SLATE });
    s.addNotes("Per-class view, mainly for SVHN's class imbalance.");
  }
  // B9 heatmap
  {
    const s = slideContent("Backup  ·  R5 extra figure", "Gradient heatmap during training, depth 56", "Backup");
    fig(s, "fig7_gradient_heatmap_56.png", MX, 1.75, CW, 4.5, "Heatmap of weight-gradient norm per layer over training for plain-56 and ResNet-56");
    tx(s, "Darker = larger gradient. Plain-56 starts with a strong gradient concentrated near the input (left column, bottom) that disappears after warm-up; ResNet-56 gradients are spread more evenly over layers.",
      { x: MX, y: 6.3, w: CW, h: 0.55, fontSize: 12.5, color: SLATE });
    s.addNotes("Heatmap version of the per-layer gradients at depth 56.");
  }
  // B10 loss curves
  {
    const s = slideContent("Backup  ·  R1 extra figure", "Loss curves, CIFAR-10", "Backup");
    fig(s, "fig10_loss_curves_cifar10.png", MX, 1.75, CW, 4.5, "Training and validation loss curves for plain and ResNet at depths 20, 56 and 110");
    tx(s, "Plain-110 stays at loss ≈ 2.3 = ln 10 (uniform guessing over 10 classes) for the whole run.", { x: MX, y: 6.35, w: CW, h: 0.45, fontSize: 12.5, color: SLATE });
    s.addNotes("Loss curves behind the error curves.");
  }
  // B11 gradient spread table
  {
    const s = slideContent("Backup  ·  R5 full table", "Per-layer weight-gradient spread at initialisation", "Backup");
    const rows = [["8", "0.24 / 0.10 / 2.41", "0.85 / 0.12 / 6.88"], ["20", "0.44 / 0.08 / 5.59", "2.01 / 0.13 / 15.74"], ["32", "3.15 / 0.09 / 35.91", "3.82 / 0.15 / 26.06"], ["44", "16.07 / 0.11 / 148.40", "8.82 / 0.17 / 50.60"],
      ["56", "246.70 / 0.10 / 2,392", "11.10 / 0.17 / 66.76"], ["80", "6,623 / 0.09 / 7.75e4", "12.43 / 0.17 / 71.54"], ["110", "3.29e5 / 0.10 / 3.4e6", "12.90 / 0.17 / 76.69"], ["164", "2.65e9 / 0.09 / 2.83e10", "26.81 / 0.20 / 137.40"]];
    table(s, [["Depth", "plain: max / min / ratio", "ResNet: max / min / ratio"], ...rows], { x: MX, y: 1.75, w: 8.4, colW: [1.2, 3.6, 3.6], fontSize: 12.5, rowH: 0.47 });
    tx(s, "Weight-gradient L2 norm ‖∂L/∂Wₗ‖ per layer (not activation gradients), float32, one fixed batch of 256 CIFAR-10 training images, seed 0. Plain max is at layer 2 for every depth ≥ 20; ResNet max is at the output layer (fc).",
      { x: MX + 8.75, y: 1.8, w: CW - 8.75, h: 3, fontSize: 12, color: SLATE });
    s.addNotes("Exact numbers behind the gradient-spread chart.");
  }
  // B11b activation gradients
  {
    const s = slideContent("Backup  ·  R5 full table", "Block-output (activation) gradients at initialisation", "Backup");
    const rows = [["8", "0.00907 / 0.00435 / 2.08", "0.00679 / 0.00441 / 1.54"], ["14", "0.0192 / 0.00432 / 4.44", "0.0113 / 0.00437 / 2.58"], ["20", "0.0657 / 0.00427 / 15.4", "0.0185 / 0.00436 / 4.24"], ["32", "0.438 / 0.0043 / 102", "0.0408 / 0.00452 / 9.04"], ["44", "2.96 / 0.0043 / 687", "0.0752 / 0.00489 / 15.4"], ["56", "27 / 0.00431 / 6,264", "0.0823 / 0.00494 / 16.9"], ["80", "812 / 0.00441 / 1.84e5", "0.121 / 0.0049 / 25"], ["110", "4.41e4 / 0.0044 / 1.00e7", "0.163 / 0.00487 / 34"], ["164", "4.23e8 / 0.00437 / 9.68e10", "0.402 / 0.00563 / 74"]];
    table(s, [["Depth", "plain: first / last block / max÷min", "ResNet: first / last block / max÷min"], ...rows], { x: MX, y: 1.75, w: 8.4, colW: [1.2, 3.6, 3.6], fontSize: 12.5, rowH: 0.47 });
    tx(s, "‖∂L/∂x‖ at each residual / plain block output (after the block's last ReLU), CIFAR-10, seed 0, 256 training images, float32, at initialisation. Re-measured on CPU with the project's probe (analysis/block_grad_init.py, table block_output_grad_init); in the same pass its weight gradients matched the logged runs (ResNets exactly, plain within 9%). Each later stage has 4× fewer pixels and 2× more channels, so block outputs shrink by 2× in size per stage; this moves norms by only ~2× overall, far below the plain spreads.",
      { x: MX + 8.75, y: 1.8, w: CW - 8.75, h: 4.8, fontSize: 11.5, color: SLATE });
    s.addNotes("Activation-gradient numbers behind the right-hand chart on the activation-gradients slide.");
  }
  // B12 reproduce
  {
    const s = slideContent("Backup  ·  reproducibility", "Code structure and how to reproduce", "Backup");
    table(s, [
      ["Folder", "Contents"],
      ["models/", "cifar_resnet.py (plain/ResNet builder + ablation switches), baselines.py (MLP, small CNN), vit.py"],
      ["training/", "data.py (splits, GPU augmentation), trainer.py (schedule, AMP guard, probe, checkpoints), classical.py"],
      ["experiments/", "download_datasets.py, make_splits.py, timing_test.py, runs.py (launcher with budget guard)"],
      ["tests/", "test_core.py — the 14 Gate-1 unit tests"],
      ["analysis/", "make_figures.py — reads result files only; writes 13 figures and the tables"],
      ["reports/", "report (28 pages), audit_numbers.py (checks every number on report and slides)"],
      ["demo/, notebooks/", "Gradio + Tkinter demo; research notebook (CPU, validation data only)"],
    ], { x: MX, y: 1.75, w: 8.4, colW: [2.0, 6.4], fontSize: 12, rowH: 0.52 });
    const rx = MX + 8.8, rw = MX + CW - rx;
    card(s, rx, 1.75, rw, 4.2);
    tx(s, [
      { text: "Rerun", options: { bold: true, fontSize: 15, breakLine: true } },
      { text: "modal deploy experiments/runs.py", options: { fontFace: "Courier New", fontSize: 11, breakLine: true } },
      { text: "python experiments/runs.py launch …", options: { fontFace: "Courier New", fontSize: 11, breakLine: true } },
      { text: "python analysis/make_figures.py", options: { fontFace: "Courier New", fontSize: 11, breakLine: true } },
      { text: " ", options: { fontSize: 8, breakLine: true } },
      { text: "Each run id names everything that defines it, records the git commit, and is never launched twice.", options: { fontSize: 12, color: SLATE } },
    ], { x: rx + 0.3, y: 1.95, w: rw - 0.6, h: 3.8, paraSpaceAfter: 6 });
    s.addNotes("Where everything lives, and how the results can be regenerated.");
  }

  const unused = Object.keys(NOTES).filter((k) => !USED.has(k));
  if (unused.length) throw new Error("notes not used: " + unused.join(" / "));
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

build().catch((e) => { console.error(e); process.exit(1); });
