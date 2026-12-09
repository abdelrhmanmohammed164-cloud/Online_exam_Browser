"""Paths, metrics and statistics shared by the analysis scripts."""
import json
import os
import sys

import numpy as np

RA = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(RA)                       # Online exam browser
MONITOR = os.path.join(ROOT, "project_monitor")
DSP = os.path.join(ROOT, "project_DSP")
RESULTS = os.path.join(RA, "results")
TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")
CACHE = os.path.join(RESULTS, "cache")
for d in (TABLES, FIGURES, CACHE):
    os.makedirs(d, exist_ok=True)

RNG_SEED = 7


def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------- binary metrics

def confusion(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int(np.sum(y & pred)); fn = int(np.sum(y & ~pred))
    fp = int(np.sum(~y & pred)); tn = int(np.sum(~y & ~pred))
    return tp, fn, fp, tn


def binary_metrics(y, score, threshold):
    """Every metric asked for that applies to a binary decision with a score."""
    from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score,
                                 log_loss, matthews_corrcoef, roc_auc_score)
    y = np.asarray(y, int)
    s = np.clip(np.asarray(score, float), 1e-6, 1 - 1e-6)
    pred = s >= threshold
    tp, fn, fp, tn = confusion(y, pred)
    div = lambda a, b: a / b if b else float("nan")
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    spec, npv = div(tn, tn + fp), div(tn, tn + fn)
    f1_pos = div(2 * prec * rec, prec + rec)
    prec_n, rec_n = npv, spec
    f1_neg = div(2 * prec_n * rec_n, prec_n + rec_n)
    n_pos, n_neg = tp + fn, tn + fp
    return {
        "threshold": threshold, "n_positive": n_pos, "n_negative": n_neg,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "accuracy": div(tp + tn, n_pos + n_neg),
        "precision_PPV": prec, "recall_sensitivity": rec, "specificity": spec,
        "NPV": npv, "F1": f1_pos,
        "macro_F1": (f1_pos + f1_neg) / 2,
        "weighted_F1": div(f1_pos * n_pos + f1_neg * n_neg, n_pos + n_neg),
        "balanced_accuracy": (rec + spec) / 2,
        "FPR": div(fp, fp + tn), "FNR": div(fn, fn + tp),
        "MCC": float(matthews_corrcoef(y, pred)),
        "cohen_kappa": float(cohen_kappa_score(y, pred)),
        "ROC_AUC": float(roc_auc_score(y, s)),
        "PR_AUC_AP": float(average_precision_score(y, s)),
        "log_loss": float(log_loss(y, s, labels=[0, 1])),
        "brier": float(brier_score_loss(y, s)),
    }


def ece(y, score, bins=10):
    """Expected calibration error, equal-width bins."""
    y, s = np.asarray(y, float), np.asarray(score, float)
    edges = np.linspace(0, 1, bins + 1)
    rows, total = [], 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & ((s < b) if b < 1 else (s <= b))
        if m.sum():
            rows.append((float((a + b) / 2), float(s[m].mean()), float(y[m].mean()), int(m.sum())))
            total += m.sum() / len(s) * abs(s[m].mean() - y[m].mean())
    return float(total), rows


# ---------------------------------------------------------------- statistics

def bootstrap_ci(fn, n, clusters=None, reps=2000, seed=RNG_SEED):
    """95% percentile interval of fn(index array). clusters: resample whole clusters
    (photos from one recording minute are not independent)."""
    rng = np.random.default_rng(seed)
    vals = []
    if clusters is None:
        for _ in range(reps):
            idx = rng.integers(0, n, n)
            try:
                vals.append(fn(idx))
            except ValueError:
                pass
    else:
        clusters = np.asarray(clusters)
        groups = [np.where(clusters == c)[0] for c in np.unique(clusters)]
        for _ in range(reps):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[i] for i in pick])
            try:
                vals.append(fn(idx))
            except ValueError:
                pass
    vals = np.array([v for v in vals if v == v])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired right/wrong answers."""
    from scipy.stats import binomtest
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, float(p)


def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, s1, s2):
    """DeLong test for two correlated ROC AUCs (same samples). Returns auc1, auc2, z, p."""
    from scipy.stats import norm
    y = np.asarray(y, bool)
    preds = np.vstack([s1, s2]).astype(float)
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(p) for p in neg])
    tz = np.array([_midrank(p) for p in preds[:, np.r_[np.where(y)[0], np.where(~y)[0]]]])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(z), float(2 * norm.sf(abs(z)))


def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def write_csv(name, rows, header=None):
    import csv
    path = os.path.join(TABLES, name)
    with open(path, "w", newline="") as f:
        if rows and isinstance(rows[0], dict):
            w = csv.DictWriter(f, fieldnames=header or list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        else:
            w = csv.writer(f)
            if header:
                w.writerow(header)
            w.writerows(rows)
    return path


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 12,
                         "axes.labelsize": 10, "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def savefig(fig, name):
    path = os.path.join(FIGURES, name)
    fig.tight_layout()
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


sys.path[:0] = [MONITOR, os.path.join(MONITOR, "training")]
