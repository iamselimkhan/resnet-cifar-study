"""Classical baselines on CPU (algorithm comparison): a Rosenblatt perceptron on raw pixels, and HOG features
with an SVM, a random forest and a decision tree.

Same data as the deep models: the fixed train/validation split of the official training set
(training/data.py). Every setting below is fixed in advance. Where there is a choice (GRIDS), it is made on
the validation part only. The official test set is read only when test=True, after the choice is made, and
the chosen model is scored on it once.

  perceptron  sklearn Perceptron (Rosenblatt's learning rule, one-vs-rest, no penalty, learning rate 1) on
              normalised pixels (same mean image / channel std as the deep models). One pass over the
              shuffled training part per epoch; the number of epochs (up to 50) is chosen on validation.
  hog         HOG features: 9 orientations, 8x8-pixel cells, 2x2-cell blocks (L2-Hys), on the colour channel
              with the largest gradient: 324 numbers per 32x32 image. Standardised with the mean and std of
              the training part.
  svm         SVC with an RBF kernel, gamma="scale"; C chosen on validation from GRIDS["svm"].
  rf          300 trees, sqrt(features) per split, all CPU cores; min_samples_leaf chosen on validation.
  dt          one tree (gini); max_depth chosen on validation.
"""
import time

import numpy as np

from training import data as D

GRIDS = {"svm": [1.0, 10.0], "rf": [1, 5], "dt": [5, 10, 15, 20, None]}
PERCEPTRON_EPOCHS = 50


def _err(pred, y) -> float:
    return float(100.0 * np.mean(pred != y))


def _class_counts(pred, y, k):
    hit = pred == y
    return np.bincount(y[hit], minlength=k).tolist(), np.bincount(y, minlength=k).tolist()


def _pixels(x_uint8, mean, std):
    return ((x_uint8.astype(np.float32) / 255.0 - mean) / std).reshape(len(x_uint8), -1)


def _hog(x_uint8):
    from skimage.feature import hog
    imgs = x_uint8.transpose(0, 2, 3, 1)  # (N, 32, 32, 3)
    return np.stack([hog(im, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                         block_norm="L2-Hys", channel_axis=-1) for im in imgs]).astype(np.float32)


def _model(method: str, value, seed: int):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    if method == "svm":
        return SVC(C=value, kernel="rbf", gamma="scale", cache_size=4000)
    if method == "rf":
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=value,
                                      n_jobs=-1, random_state=seed)
    if method == "dt":
        return DecisionTreeClassifier(max_depth=value, random_state=seed)
    raise ValueError(f"unknown method {method!r}")


def run(dataset: str, method: str, seed: int = 0, n_train: int | None = None, n_val: int | None = None,
        test: bool = False, grid: list | None = None) -> dict:
    """Fit on the training part, choose the setting on validation, and (only if test) score it on the test set.

    n_train / n_val / grid are for timing and smoke checks only."""
    t0 = time.time()
    d = D.load_train_val(dataset, "cpu", n_train, n_val)
    x_tr, y_tr = d["x_train"].numpy(), d["y_train"].numpy()
    x_va, y_va = d["x_val"].numpy(), d["y_val"].numpy()
    k = d["num_classes"]
    mean = d["mean"].numpy().reshape(1, 3, 32, 32)
    std = d["std"].numpy().reshape(1, 3, 1, 1)
    out = {"dataset": dataset, "method": method, "seed": seed, "n_train": len(y_tr), "n_val": len(y_va),
           "candidates": []}

    if method == "perceptron":
        from sklearn.linear_model import Perceptron
        f_tr, f_va = _pixels(x_tr, mean, std), _pixels(x_va, mean, std)
        clf = Perceptron(penalty=None, eta0=1.0, shuffle=True, random_state=seed)
        best = None
        for ep in range(1, PERCEPTRON_EPOCHS + 1):
            clf.partial_fit(f_tr, y_tr, classes=np.arange(k))
            e = {"epochs": ep, "train_err": _err(clf.predict(f_tr), y_tr), "val_err": _err(clf.predict(f_va), y_va)}
            out["candidates"].append(e)
            if best is None or e["val_err"] < best[0]["val_err"]:
                best = (e, clf.coef_.copy(), clf.intercept_.copy())
        out["chosen"], chosen = best[0], clf
        chosen.coef_, chosen.intercept_ = best[1], best[2]
        feats = lambda x: _pixels(x, mean, std)
    else:
        t = time.time()
        h_tr, h_va = _hog(x_tr), _hog(x_va)
        out["hog_dims"], out["hog_s"] = int(h_tr.shape[1]), round(time.time() - t, 1)
        mu, sd = h_tr.mean(0), h_tr.std(0) + 1e-6
        f_tr, f_va = (h_tr - mu) / sd, (h_va - mu) / sd
        best = None
        for v in (grid if grid is not None else GRIDS[method]):
            t = time.time()
            m = _model(method, v, seed).fit(f_tr, y_tr)
            e = {"value": v, "fit_s": round(time.time() - t, 1),
                 "train_err": _err(m.predict(f_tr), y_tr), "val_err": _err(m.predict(f_va), y_va)}
            print(dataset, method, e, flush=True)
            out["candidates"].append(e)
            if best is None or e["val_err"] < best[0]["val_err"]:
                best = (e, m)
        out["chosen"], chosen = best
        feats = lambda x: (_hog(x) - mu) / sd

    if test:  # once, with the setting already chosen on validation
        t = D.load_test(dataset, "cpu")
        x_te, y_te = t["x_test"].numpy(), t["y_test"].numpy()
        pred = chosen.predict(feats(x_te))
        out["test_err"] = _err(pred, y_te)
        out["class_correct"], out["class_total"] = _class_counts(pred, y_te, k)
    out["total_s"] = round(time.time() - t0, 1)
    return out
