"""Demo in the browser (Gradio): plain network vs ResNet on CIFAR-10 images.

  python demo/app_gradio.py        (first run: python demo/prepare_demo.py)

Then open the address it prints (http://127.0.0.1:7860). Same models, preprocessing and features as the
Tkinter demo (demo/app.py); only the interface differs. Everything runs locally on the CPU and uses
validation images only.
"""
import numpy as np
import gradio as gr
from PIL import Image

from model_io import CLASSES, DEPTHS, NETS, load_model, load_val, predict

ZOOM = 8  # 32 x 32 image shown at 256 x 256
X_VAL, Y_VAL = load_val()
_models = {}


def model(net: str, depth: int):
    key = (net, int(depth))
    if key not in _models:
        _models[key] = load_model(net, int(depth))
    return _models[key]


def enlarge(img: np.ndarray) -> np.ndarray:
    """uint8 (3, 32, 32) -> (256, 256, 3) with sharp pixels, for display."""
    return img.transpose(1, 2, 0).repeat(ZOOM, 0).repeat(ZOOM, 1)


def classify(img, label, net, depth):
    if img is None:
        return None, ""
    p = predict(model(net, depth), img)[0]
    k = int(p.argmax())
    verdict = "" if label is None else (" — correct" if k == label else f" — wrong (true: {CLASSES[label]})")
    return ({c: float(q) for c, q in zip(CLASSES, p)},
            f"### {net}-{depth}: **{CLASSES[k]}** ({100 * p[k]:.1f} %){verdict}")


def random_image(net, depth):
    i = int(np.random.randint(len(Y_VAL)))
    img, label = X_VAL[i], int(Y_VAL[i])
    probs, title = classify(img, label, net, depth)
    info = f"Validation image {i} of {len(Y_VAL)} (not used for training). True class: **{CLASSES[label]}**"
    return img, label, enlarge(img), info, probs, title, None


def own_image(pil, net, depth):
    if pil is None:
        return gr.skip()
    pil = pil.convert("RGB")
    side = min(pil.size)  # centre square crop, then shrink to 32 x 32 like CIFAR-10
    l, t = (pil.width - side) // 2, (pil.height - side) // 2
    pil = pil.crop((l, t, l + side, t + side)).resize((32, 32), Image.BICUBIC)
    img = np.asarray(pil).transpose(2, 0, 1).copy()
    probs, title = classify(img, None, net, depth)
    return img, None, enlarge(img), "Your own image, shrunk to 32 x 32 pixels (no true class).", probs, title, None


def compare(img, label):
    if img is None:
        return None
    rows = []
    for net in NETS:
        for depth in DEPTHS:
            p = predict(model(net, depth), img)[0]
            k = int(p.argmax())
            right = "" if label is None else ("yes" if k == label else "no")
            rows.append([f"{net}-{depth}", CLASSES[k], f"{100 * p[k]:.1f} %", right])
    return rows


def accuracy(net, depth):
    idx = np.random.choice(len(Y_VAL), 200, replace=False)
    pred = predict(model(net, depth), X_VAL[idx]).argmax(1)
    return (f"**{net}-{depth}: {100 * (pred == Y_VAL[idx]).mean():.1f} % correct** on 200 random validation "
            f"images (chance = 10 %)")


with gr.Blocks(title="Plain vs ResNet demo") as demo:
    gr.Markdown("# Why do residual networks work? — plain vs ResNet\n"
                "CIFAR-10 models of the depth study (seed 0, 40 epochs). Plain-N and ResNet-N have the same "
                "number of parameters; the only difference is the shortcut `+ x` in every block.")
    img_state, label_state = gr.State(None), gr.State(None)
    with gr.Row():
        net = gr.Radio(list(NETS), value="ResNet", label="Network")
        depth = gr.Radio(list(DEPTHS), value=56, label="Depth")
    with gr.Row():
        with gr.Column(scale=1):
            shown = gr.Image(label="Image (32 x 32, enlarged)", interactive=False, height=280)
            info = gr.Markdown()
            btn_random = gr.Button("Random validation image", variant="primary")
            upload = gr.Image(label="...or upload your own picture", type="pil", sources=["upload"], height=160)
        with gr.Column(scale=1):
            title = gr.Markdown()
            probs = gr.Label(num_top_classes=10, label="Class probabilities")
    with gr.Row():
        btn_compare = gr.Button("Compare all models")
        btn_acc = gr.Button("Accuracy on 200 images")
    acc_text = gr.Markdown()
    table = gr.Dataframe(headers=["model", "prediction", "confidence", "correct?"], interactive=False)

    outs = [img_state, label_state, shown, info, probs, title, table]
    btn_random.click(random_image, [net, depth], outs)
    upload.upload(own_image, [upload, net, depth], outs)
    for ctl in (net, depth):
        ctl.change(classify, [img_state, label_state, net, depth], [probs, title])
    btn_compare.click(compare, [img_state, label_state], table)
    btn_acc.click(accuracy, [net, depth], acc_text)
    demo.load(random_image, [net, depth], outs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")  # local only; add share=True for a temporary public link
