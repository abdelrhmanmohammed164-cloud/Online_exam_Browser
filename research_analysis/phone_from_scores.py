"""
Model 1 analysis from saved per-photo scores (no photos needed).

The scores are the highest phone score each model gave each labelled photo, saved by the
scoring run (one JSON file per model: {photo: {"s": score, "phone": true/false, "split": "train"/"val"}}).
Put them in results/scores/ (v3.json, v5.json, v6.json, ...). Photos listed in
results/scores/mislabeled.txt are left out (no-phone photos that had a phone in them).

    python3 phone_from_scores.py
"""
import glob
import os
import re
from datetime import datetime

import numpy as np

import common as C

SCORES = os.path.join(C.RESULTS, "scores")
MAIN = "v6"
T_USE, T_INSTANT = 0.45, 0.85
NAMES = {"v3": "v3 (YOLO11n)", "v5": "v5 (YOLO11n)", "v6": "v6 (YOLO11n, in use)",
         "n26": "YOLO26n (ours)", "s26": "YOLO26s (ours)", "y11s": "YOLO11s COCO (not trained on ours)",
         "y26s": "YOLO26s COCO (not trained on ours)"}
STAMP = re.compile(r"(\d{8})_(\d{6})")


def load():
    mis = set()
    p = os.path.join(SCORES, "mislabeled.txt")
    if os.path.exists(p):
        mis = {l.strip() for l in open(p) if l.strip()}
    data = {}
    for f in sorted(glob.glob(os.path.join(SCORES, "*.json"))):
        name = os.path.splitext(os.path.basename(f))[0]
        d = C.load_json(f, {})
        data[name] = {k: v for k, v in d.items() if k not in mis}
    return data, len(mis)


def when(stem):
    m = STAMP.search(stem)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def main():
    from sklearn.metrics import precision_recall_curve, roc_curve
    plt = C.style()
    data, n_mis = load()
    if MAIN not in data:
        print("results/scores/v6.json missing")
        return
    out = {"mislabeled_removed": n_mis}
    full = [m for m in data if len(data[m]) == len(data[MAIN])]            # scored on the final dataset
    older = [m for m in data if m not in full]
    stems = sorted(data[MAIN])
    split = {s: data[MAIN][s]["split"] for s in stems}
    label = {s: bool(data[MAIN][s]["phone"]) for s in stems}
    out["photos"] = len(stems)
    out["by_split"] = {sp: {"phone": sum(label[s] for s in stems if split[s] == sp),
                            "no_phone": sum(not label[s] for s in stems if split[s] == sp)} for sp in ("train", "val")}

    # ---- dataset: when the photos were taken, split balance, leakage in time
    days = {}
    for s in stems:
        t = when(s)
        key = t.strftime("%Y-%m-%d") if t else "unknown"
        d = days.setdefault(key, {"day": key, "phone": 0, "no_phone": 0, "train": 0, "val": 0})
        d["phone" if label[s] else "no_phone"] += 1
        d[split[s]] += 1
    C.write_csv("phone_photos_by_day.csv", list(days.values()))
    train_t = sorted(when(s) for s in stems if split[s] == "train" and when(s))
    gaps = []
    for s in stems:
        if split[s] != "val" or not when(s):
            continue
        t = when(s)
        i = np.searchsorted(train_t, t)
        cand = [abs((t - train_t[j]).total_seconds()) for j in (i - 1, i) if 0 <= j < len(train_t)]
        gaps.append(min(cand))
    gaps = np.array(gaps)
    out["leakage_time"] = {"val_photos": int(len(gaps)), "within_2s": int(np.sum(gaps <= 2)),
                           "within_5s": int(np.sum(gaps <= 5)), "within_60s": int(np.sum(gaps <= 60)),
                           "median_s": float(np.median(gaps))}
    minutes = {s: (when(s).strftime("%Y%m%d%H%M") if when(s) else s) for s in stems}
    val = [s for s in stems if split[s] == "val"]
    out["val_recording_minutes"] = len({minutes[s] for s in val})

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    dd = sorted(days.values(), key=lambda d: d["day"])
    x = np.arange(len(dd))
    axs[0].bar(x, [d["phone"] for d in dd], label="phone")
    axs[0].bar(x, [d["no_phone"] for d in dd], bottom=[d["phone"] for d in dd], label="no phone")
    axs[0].set_xticks(x, [d["day"][5:] for d in dd]); axs[0].set_xlabel("day photographed (month-day)")
    axs[0].set_ylabel("photos"); axs[0].set_title("Labelled photos by day and class"); axs[0].legend()
    axs[1].hist(np.clip(gaps, 0, 120), bins=40, color="#9467bd")
    axs[1].set_title("Validation photo: seconds to the nearest training photo")
    axs[1].set_xlabel("seconds (capped at 120)"); axs[1].set_ylabel("validation photos")
    C.savefig(fig, "phone_s01_dataset_time.png")

    # ---- metrics on the final dataset, train and validation
    rows, curves = [], {}
    for m in full:
        for sp in ("train", "val"):
            sub = [s for s in stems if split[s] == sp]
            y = [label[s] for s in sub]
            sc = [data[m][s]["s"] for s in sub]
            for thr in (T_USE, T_INSTANT):
                rows.append({"model": m, "split": sp, **C.binary_metrics(y, sc, thr)})
            if sp == "val":
                curves[m] = (np.array(y, int), np.array(sc))
    C.write_csv("phone_s_metrics.csv", rows)

    # older, smaller photo set where all seven models were scored
    common = set.intersection(*[set(k for k, v in data[m].items() if v["split"] == "val") for m in data])
    old_rows = []
    for m in data:
        sub = sorted(common)
        y = [bool(data[m][s]["phone"]) for s in sub]
        sc = [data[m][s]["s"] for s in sub]
        old_rows.append({"model": m, "name": NAMES.get(m, m), **C.binary_metrics(y, sc, T_USE)})
    C.write_csv("phone_s_metrics_common_set.csv", old_rows)
    out["common_set_photos"] = len(common)

    # ---- confidence intervals and tests (validation, final dataset)
    yv = np.array([label[s] for s in val])
    clus = np.array([minutes[s] for s in val])
    ci = []
    for m in full:
        sc = np.array([data[m][s]["s"] for s in val])
        for name, fn in [("recall", lambda i: np.mean(sc[i][yv[i]] >= T_USE)),
                         ("specificity", lambda i: np.mean(sc[i][~yv[i]] < T_USE)),
                         ("F1", lambda i: C.binary_metrics(yv[i], sc[i], T_USE)["F1"]),
                         ("MCC", lambda i: C.binary_metrics(yv[i], sc[i], T_USE)["MCC"]),
                         ("ROC_AUC", lambda i: C.binary_metrics(yv[i], sc[i], T_USE)["ROC_AUC"]),
                         ("PR_AUC", lambda i: C.binary_metrics(yv[i], sc[i], T_USE)["PR_AUC_AP"])]:
            lo, hi = C.bootstrap_ci(fn, len(val), reps=1000)
            clo, chi = C.bootstrap_ci(fn, len(val), clusters=clus, reps=1000)
            ci.append({"model": m, "metric": name, "value": fn(np.arange(len(val))), "ci95_photo_low": lo,
                       "ci95_photo_high": hi, "ci95_recording_minute_low": clo, "ci95_recording_minute_high": chi})
    C.write_csv("phone_s_confidence_intervals.csv", ci)
    tests = []
    s6 = np.array([data[MAIN][s]["s"] for s in val])
    for m in full:
        if m == MAIN:
            continue
        sm = np.array([data[m][s]["s"] for s in val])
        a, b, p = C.mcnemar((s6 >= T_USE) == yv, (sm >= T_USE) == yv)
        a2, b2, p2 = C.mcnemar((s6 >= T_INSTANT) == yv, (sm >= T_INSTANT) == yv)
        u1, u2, z, pd = C.delong(yv, s6, sm)
        tests.append({"comparison": f"v6 vs {m}", "only_v6_right_045": a, "only_other_right_045": b,
                      "mcnemar_p_045": p, "only_v6_right_085": a2, "only_other_right_085": b2, "mcnemar_p_085": p2,
                      "auc_v6": u1, "auc_other": u2, "delong_z": z, "delong_p": pd})
    C.write_csv("phone_s_significance.csv", tests)

    # ---- errors of v6 and overlap with the others
    err = []
    for s in val:
        sc = data[MAIN][s]["s"]
        if label[s] != (sc >= T_USE):
            err.append({"photo": s, "type": "missed phone" if label[s] else "false alarm", "v6": round(sc, 3),
                        **{m: round(data[m][s]["s"], 3) for m in full if m != MAIN}})
    err.sort(key=lambda e: (e["type"], -abs(e["v6"] - T_USE)))
    C.write_csv("phone_s_errors_v6.csv", err)
    wrong = {m: {s for s in val if label[s] != (data[m][s]["s"] >= T_USE)} for m in full}
    C.write_csv("phone_s_error_overlap.csv",
                [{"model_a": a, "model_b": b, "errors_a": len(wrong[a]), "errors_b": len(wrong[b]),
                  "shared": len(wrong[a] & wrong[b]), "jaccard": len(wrong[a] & wrong[b]) / max(len(wrong[a] | wrong[b]), 1)}
                 for i, a in enumerate(full) for b in full[i + 1:]])
    hc = [e for e in err if (e["type"] == "false alarm" and e["v6"] >= 0.7) or (e["type"] == "missed phone" and e["v6"] < 0.1)]
    out["v6_errors"] = {"missed": sum(e["type"] == "missed phone" for e in err),
                        "false_alarms": sum(e["type"] == "false alarm" for e in err), "confident_errors": len(hc)}

    # ---- figures
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, (y, sc) in curves.items():
        fpr, tpr, _ = roc_curve(y, sc)
        pr, rc, _ = precision_recall_curve(y, sc)
        r = [x for x in rows if x["model"] == m and x["split"] == "val" and x["threshold"] == T_USE][0]
        lw = 2.4 if m == MAIN else 1.2
        axs[0].plot(fpr, tpr, lw=lw, label=f"{m} (AUC {r['ROC_AUC']:.3f})")
        axs[1].plot(rc, pr, lw=lw, label=f"{m} (AP {r['PR_AUC_AP']:.3f})")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set_title("ROC curve (validation photos)"); axs[0].set_xlabel("false positive rate")
    axs[0].set_ylabel("true positive rate (recall)"); axs[0].legend()
    axs[1].set_title("Precision-recall curve (validation photos)"); axs[1].set_xlabel("recall")
    axs[1].set_ylabel("precision"); axs[1].legend(loc="lower left")
    C.savefig(fig, "phone_s02_roc_pr.png")

    fig, axs = plt.subplots(1, 4, figsize=(15, 3.5))
    for k, thr in enumerate((T_USE, T_INSTANT)):
        r = [x for x in rows if x["model"] == MAIN and x["split"] == "val" and x["threshold"] == thr][0]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        for j, (mat, fmt, t) in enumerate([(cm, "d", "counts"), (cm / cm.sum(1, keepdims=True), ".1%", "normalised by row")]):
            ax = axs[2 * k + j]
            ax.imshow(mat, cmap="Blues"); ax.grid(False)
            for a in range(2):
                for b in range(2):
                    v = mat[a, b]
                    ax.text(b, a, format(v, fmt), ha="center", va="center", fontsize=11,
                            color="white" if v > mat.max() * 0.6 else "black")
            ax.set_xticks([0, 1], ["no phone", "phone"]); ax.set_yticks([0, 1], ["no phone", "phone"])
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"v6, threshold {thr}, {t}", fontsize=10)
    C.savefig(fig, "phone_s03_confusion.png")

    y, sc = curves[MAIN]
    e, bins = C.ece(y, sc)
    out["ECE_v6"] = e
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].hist(sc[y == 1], bins=25, range=(0, 1), alpha=0.7, label="photos with a phone")
    axs[0].hist(sc[y == 0], bins=25, range=(0, 1), alpha=0.7, label="photos without a phone")
    for t in (T_USE, T_INSTANT):
        axs[0].axvline(t, c="k", ls="--", lw=0.8)
    axs[0].set_title("v6: highest score per photo (validation)"); axs[0].set_xlabel("score")
    axs[0].set_ylabel("photos"); axs[0].legend()
    axs[1].plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
    axs[1].plot([b[1] for b in bins], [b[2] for b in bins], "o-", label=f"v6, ECE {e:.3f}")
    for b in bins:
        axs[1].annotate(f"n={b[3]}", (b[1], b[2]), fontsize=7, xytext=(4, -10), textcoords="offset points")
    axs[1].set_title("Reliability diagram (validation)"); axs[1].set_xlabel("mean score in the bin")
    axs[1].set_ylabel("share of photos with a phone"); axs[1].legend()
    C.savefig(fig, "phone_s04_scores_calibration.png")

    gap = []
    for m in full:
        g = {sp: [x for x in rows if x["model"] == m and x["split"] == sp and x["threshold"] == T_USE][0] for sp in ("train", "val")}
        gap.append({"model": m, **{f"{k}_{sp}": g[sp][k] for sp in ("train", "val")
                                    for k in ("recall_sensitivity", "specificity", "F1", "ROC_AUC", "MCC")}})
    C.write_csv("phone_s_train_vs_val.csv", gap)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(gap))
    for k, (key, lab) in enumerate([("F1", "F1"), ("recall_sensitivity", "recall"), ("specificity", "specificity"), ("MCC", "MCC")]):
        ax.bar(x + (k - 1.5) * 0.2, [g[f"{key}_train"] - g[f"{key}_val"] for g in gap], 0.2, label=lab)
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(x, [g["model"] for g in gap]); ax.set_ylabel("training minus validation")
    ax.set_title("Generalisation gap at threshold 0.45"); ax.legend()
    C.savefig(fig, "phone_s05_generalisation_gap.png")

    thr = np.round(np.arange(0.05, 0.96, 0.05), 2)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for m, (y, sc) in curves.items():
        line, = ax.plot(thr, [np.mean(sc[y == 1] >= t) for t in thr], lw=2 if m == MAIN else 1, label=f"{m} recall")
        ax.plot(thr, [np.mean(sc[y == 0] >= t) for t in thr], ls="--", color=line.get_color(), lw=2 if m == MAIN else 1,
                label=f"{m} false positive rate")
    for t in (T_USE, T_INSTANT):
        ax.axvline(t, c="grey", ls=":", lw=1)
    ax.set_xlabel("threshold"); ax.set_ylabel("share"); ax.set_title("Recall and false positive rate by threshold (validation)")
    ax.legend(fontsize=7, ncol=2)
    C.savefig(fig, "phone_s06_thresholds.png")

    C.save_json(os.path.join(C.TABLES, "phone_scores_summary.json"), out)
    print("phone (scores) analysis written to results/")


if __name__ == "__main__":
    main()
