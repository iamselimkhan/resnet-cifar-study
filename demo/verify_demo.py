"""Check that the demo runs the models exactly as they were trained.

For each demo model, classify the 5,000 validation images on the CPU and compare the number of correct
answers per class with val_class_correct of the last epoch in results/runs/<id>/result.json (computed on the
GPU during training). Uses validation data only.

  python demo/verify_demo.py
"""
import json

import numpy as np

from model_io import DEPTHS, NETS, ROOT, RUN_ID, load_model, load_val, predict, tag


def main():
    x, y = load_val()
    ok = True
    for net in NETS:
        for depth in DEPTHS:
            run = RUN_ID.format(tag=tag(net), depth=depth)
            last = json.loads((ROOT / "results" / "runs" / run / "result.json").read_text())["history"][-1]
            logged = np.asarray(last["val_class_correct"])
            model = load_model(net, depth)
            pred = np.concatenate([predict(model, x[i:i + 500]).argmax(1) for i in range(0, len(x), 500)])
            ours = np.bincount(y[pred == y], minlength=10)
            err = 100 * (1 - (pred == y).mean())
            diff = int(np.abs(ours - logged).sum())
            ok &= diff <= 2  # CPU vs GPU float rounding may flip an image or two
            print(f"{net:>6}-{depth:<3}  val error {err:5.2f} % (logged {last['val_err']:5.2f})   "
                  f"per-class correct differs by {diff} image(s)")
    print("OK" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
