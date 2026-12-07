"""Demo: plain network vs ResNet on CIFAR-10 images.

  python demo/app.py          (first run: python demo/prepare_demo.py)

- Choose a network (plain or ResNet) and a depth (20, 56, 110). These are the CIFAR-10 models of the depth
  study (seed 0, 40 epochs), loaded from demo/models/.
- "Random validation image" picks one of the 5,000 validation images (never used for training) and shows
  its true class; "Open image..." classifies your own picture (shrunk to 32 x 32 pixels, like CIFAR-10).
- The bars show the chosen model's class probabilities. "Compare all models" fills the table with the answer
  of all six models for the same image.
- "Accuracy on 200 images" runs the chosen model on 200 random validation images.
"""
import random
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

from model_io import CLASSES, DEPTHS, NETS, load_model, load_val, predict

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8984", "#222222"
ZOOM = 8  # 32 x 32 image shown at 256 x 256


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Why do residual networks work? — plain vs ResNet demo")
        root.configure(padx=14, pady=12)
        self.x_val, self.y_val = load_val()
        self.models = {}
        self.image, self.label = None, None  # current image (uint8 3x32x32) and its true class (or None)

        top = ttk.Frame(root)
        top.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(top, text="Network:").pack(side="left")
        self.net = tk.StringVar(value="ResNet")
        for n in NETS:
            ttk.Radiobutton(top, text=n, value=n, variable=self.net, command=self.classify).pack(side="left")
        ttk.Label(top, text="   Depth:").pack(side="left")
        self.depth = tk.IntVar(value=56)
        for d in DEPTHS:
            ttk.Radiobutton(top, text=str(d), value=d, variable=self.depth, command=self.classify).pack(side="left")
        ttk.Button(top, text="Random validation image", command=self.random_image).pack(side="left", padx=(18, 4))
        ttk.Button(top, text="Open image...", command=self.open_image).pack(side="left", padx=4)
        ttk.Button(top, text="Compare all models", command=self.compare).pack(side="left", padx=4)
        ttk.Button(top, text="Accuracy on 200 images", command=self.accuracy).pack(side="left", padx=4)

        left = ttk.Frame(root)
        left.grid(row=1, column=0, sticky="n", pady=10)
        self.canvas_img = tk.Label(left, width=32 * ZOOM, height=32 * ZOOM, bg="#eeeeee")
        self.canvas_img.pack()
        self.truth = ttk.Label(left, text="", font=("Segoe UI", 11))
        self.truth.pack(pady=6)

        right = ttk.Frame(root)
        right.grid(row=1, column=1, sticky="n", padx=(18, 0), pady=10)
        self.title = ttk.Label(right, text="", font=("Segoe UI", 13, "bold"))
        self.title.pack(anchor="w")
        self.bars = tk.Canvas(right, width=470, height=10 * 24 + 8, bg="white", highlightthickness=0)
        self.bars.pack(anchor="w", pady=4)

        self.table = ttk.Treeview(root, columns=("model", "pred", "conf", "right"), show="headings", height=6)
        for c, w, t in (("model", 120, "model"), ("pred", 140, "prediction"), ("conf", 110, "confidence"),
                        ("right", 90, "correct?")):
            self.table.heading(c, text=t)
            self.table.column(c, width=w, anchor="center")
        self.table.grid(row=2, column=0, columnspan=2, sticky="we")
        self.status = ttk.Label(root, text="", foreground=GREY)
        self.status.grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.random_image()

    # ---------------------------------------------------------------- models and images
    def model(self, net: str, depth: int):
        key = (net, depth)
        if key not in self.models:
            self.status.config(text=f"loading {net}-{depth} ...")
            self.root.update_idletasks()
            self.models[key] = load_model(net, depth)
        return self.models[key]

    def show(self, img: np.ndarray, label):
        self.image, self.label = img, label
        pil = Image.fromarray(img.transpose(1, 2, 0)).resize((32 * ZOOM, 32 * ZOOM), Image.NEAREST)
        self.photo = ImageTk.PhotoImage(pil)
        self.canvas_img.config(image=self.photo, width=32 * ZOOM, height=32 * ZOOM)
        self.truth.config(text=f"true class: {CLASSES[label]}" if label is not None else "your own image")
        self.table.delete(*self.table.get_children())
        self.classify()

    def random_image(self):
        i = random.randrange(len(self.y_val))
        self.show(self.x_val[i], int(self.y_val[i]))
        self.status.config(text=f"validation image {i} of {len(self.y_val)} (not used for training)")

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("All", "*")])
        if not path:
            return
        pil = Image.open(path).convert("RGB")
        side = min(pil.size)  # centre square crop, then shrink to 32 x 32 like CIFAR-10
        l, t = (pil.width - side) // 2, (pil.height - side) // 2
        pil = pil.crop((l, t, l + side, t + side)).resize((32, 32), Image.BICUBIC)
        self.show(np.asarray(pil).transpose(2, 0, 1).copy(), None)
        self.status.config(text=f"opened {path} (shrunk to 32 x 32)")

    # ---------------------------------------------------------------- actions
    def classify(self):
        if self.image is None:
            return
        net, depth = self.net.get(), self.depth.get()
        p = predict(self.model(net, depth), self.image)[0]
        k = int(p.argmax())
        self.title.config(text=f"{net}-{depth}:  {CLASSES[k]}  ({100 * p[k]:.1f} %)",
                          foreground=BLUE if net == "ResNet" else ORANGE)
        c = self.bars
        c.delete("all")
        for i, (name, q) in enumerate(zip(CLASSES, p)):
            y = 6 + i * 24
            c.create_text(90, y + 9, text=name, anchor="e", fill=INK, font=("Segoe UI", 10))
            colour = (BLUE if net == "ResNet" else ORANGE) if i == k else GREY
            c.create_rectangle(98, y + 2, 98 + max(2, 300 * q), y + 17, fill=colour, outline="")
            c.create_text(106 + 300 * q, y + 9, text=f"{100 * q:.1f} %", anchor="w", fill=INK, font=("Segoe UI", 9))
            if self.label == i:
                c.create_text(462, y + 9, text="true", anchor="e", fill=GREY, font=("Segoe UI", 9, "italic"))
        self.status.config(text=f"{net}-{depth} loaded")

    def compare(self):
        if self.image is None:
            return
        self.table.delete(*self.table.get_children())
        for net in NETS:
            for depth in DEPTHS:
                p = predict(self.model(net, depth), self.image)[0]
                k = int(p.argmax())
                right = "" if self.label is None else ("yes" if k == self.label else "no")
                self.table.insert("", "end", values=(f"{net}-{depth}", CLASSES[k], f"{100 * p[k]:.1f} %", right))
        self.status.config(text="all six models on the same image")

    def accuracy(self):
        net, depth = self.net.get(), self.depth.get()
        idx = np.random.choice(len(self.y_val), 200, replace=False)
        pred = predict(self.model(net, depth), self.x_val[idx]).argmax(1)
        acc = 100 * (pred == self.y_val[idx]).mean()
        self.status.config(text=f"{net}-{depth}: {acc:.1f} % correct on 200 random validation images "
                                f"(chance = 10 %)")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
