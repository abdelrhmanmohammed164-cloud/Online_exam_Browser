"""
Model 1: the phone detector (YOLO11n v6, ONNX), with v3, v5, YOLO26n and YOLO26s as comparison.

Stages (each saves its results in results/cache and can be stopped and run again):
    python3 phone_eval.py score        every model on every labelled photo (train + validation)
    python3 phone_eval.py hashes       image hashes for the leakage check
    python3 phone_eval.py robust       v6 and v3 on changed validation photos (light, blur, noise...)
    python3 phone_eval.py occlusion    occlusion maps of v6 for a few photos
    python3 phone_eval.py analyze      tables and figures from the saved results
    python3 phone_eval.py all          everything in order
Option --budget N stops a scoring stage after N seconds (it continues next time).
"""
import argparse
import glob
import os
import re
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

import common as C

WEB_MODEL = os.path.join(C.ROOT, "web", "models", "best.onnx")
COMPARE = os.path.join(C.MONITOR, "models", "compare")
MODELS = {"v6": WEB_MODEL, "v3": os.path.join(COMPARE, "v3.onnx"), "v5": os.path.join(COMPARE, "v5.onnx"),
          "YOLO26n": os.path.join(COMPARE, "yolo26n.onnx"), "YOLO26s": os.path.join(COMPARE, "yolo26s.onnx")}
MAIN = "v6"
T_USE, T_INSTANT = 0.45, 0.85                  # web/config.js: OUR_PHONE_MIN_SCORE, PHONE_INSTANT_SCORE
IOU = 0.5
PERTURB = ["original", "darker -40%", "brighter +40%", "blur 9px", "noise sd 15", "JPEG q20",
           "half resolution", "mirrored"]


# ---------------------------------------------------------------- data

def items():
    import evaluate as E
    out = E.load_data()
    for it in out:
        m = re.search(r"(\d{8})_(\d{6})_(\d+)", it["stem"])
        it["time"] = m.group(1) + m.group(2) if m else ""
        it["minute"] = (m.group(1) + m.group(2)[:4]) if m else it["stem"]     # one recording minute
    return out


def available_models():
    return {k: v for k, v in MODELS.items() if os.path.exists(v)}


def gt_pixels(it, W, H):
    import evaluate as E
    return [E.to_pixels(b, W, H) for b in it["boxes"]]


# ---------------------------------------------------------------- stage: score

def stage_score(budget):
    from phone_model import PhoneDetector
    data = items()
    start = time.time()
    for name, path in available_models().items():
        cache = os.path.join(C.CACHE, f"scores_{name}.json")
        res = C.load_json(cache, {})
        todo = [it for it in data if it["stem"] not in res]
        if not todo:
            continue
        det = PhoneDetector(path, conf=0.05)
        det.detect(cv2.imread(todo[0]["path"]))
        for i, it in enumerate(todo):
            img = cv2.imread(it["path"])
            t = time.perf_counter()
            boxes = det.detect(img)
            ms = (time.perf_counter() - t) * 1000
            res[it["stem"]] = {"boxes": [list(b) for b in boxes], "ms": ms, "W": img.shape[1], "H": img.shape[0]}
            if time.time() - start > budget:
                C.save_json(cache, res)
                print(f"{name}: {len(res)}/{len(data)} (stopped for time, run again)")
                return False
        C.save_json(cache, res)
        print(f"{name}: {len(res)}/{len(data)} done")
    return True


# ---------------------------------------------------------------- stage: hashes

def dhash(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def stage_hashes(budget):
    cache = os.path.join(C.CACHE, "hashes.json")
    res = C.load_json(cache, {})
    start = time.time()
    for it in items():
        if it["stem"] in res:
            continue
        g = cv2.imread(it["path"], cv2.IMREAD_GRAYSCALE)
        res[it["stem"]] = {"dhash": dhash(it["path"]), "brightness": float(g.mean()), "contrast": float(g.std())}
        if time.time() - start > budget:
            C.save_json(cache, res)
            print(f"hashes: {len(res)} (stopped for time)")
            return False
    C.save_json(cache, res)
    print(f"hashes: {len(res)} done")
    return True


# ---------------------------------------------------------------- stage: robustness

def perturb(img, kind):
    if kind == "darker -40%":
        return np.clip(img * 0.6, 0, 255).astype(np.uint8)
    if kind == "brighter +40%":
        return np.clip(img * 1.4, 0, 255).astype(np.uint8)
    if kind == "blur 9px":
        return cv2.GaussianBlur(img, (9, 9), 0)
    if kind == "noise sd 15":
        rng = np.random.default_rng(abs(hash(img.tobytes()[:64])) % 2**32)
        return np.clip(img + rng.normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    if kind == "JPEG q20":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], cv2.IMREAD_COLOR)
    if kind == "half resolution":
        h, w = img.shape[:2]
        return cv2.resize(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h))
    if kind == "mirrored":
        return img[:, ::-1].copy()
    return img


def stage_robust(budget):
    from phone_model import PhoneDetector
    val = [it for it in items() if it["split"] == "val"]
    start = time.time()
    for name in (MAIN, "v3"):
        path = available_models().get(name)
        if not path:
            continue
        cache = os.path.join(C.CACHE, f"robust_{name}.json")
        res = C.load_json(cache, {})
        det = PhoneDetector(path, conf=0.05)
        for it in val:
            done = res.setdefault(it["stem"], {})
            if all(k in done for k in PERTURB):
                continue
            img = cv2.imread(it["path"])
            for kind in PERTURB:
                if kind not in done:
                    done[kind] = max((b[4] for b in det.detect(perturb(img, kind))), default=0.0)
            if time.time() - start > budget:
                C.save_json(cache, res)
                print(f"robust {name}: {sum(len(v) == len(PERTURB) for v in res.values())}/{len(val)} (stopped)")
                return False
        C.save_json(cache, res)
        print(f"robust {name}: done")
    return True


# ---------------------------------------------------------------- stage: occlusion

def stage_occlusion(budget):
    """Grey square slid over the photo: how much the phone score drops shows where the
    model looks (works on the ONNX file, which has no gradients for Grad-CAM)."""
    from phone_model import PhoneDetector
    scores = C.load_json(os.path.join(C.CACHE, f"scores_{MAIN}.json"), {})
    if not scores:
        print("run 'score' first")
        return False
    val = [it for it in items() if it["split"] == "val"]
    top = lambda st: max((b[4] for b in scores[st]["boxes"]), default=0.0)
    pick = []
    tp = sorted([it for it in val if it["boxes"] and top(it["stem"]) >= T_USE], key=lambda it: -top(it["stem"]))
    fn = sorted([it for it in val if it["boxes"] and top(it["stem"]) < T_USE], key=lambda it: top(it["stem"]))
    fp = sorted([it for it in val if not it["boxes"]], key=lambda it: -top(it["stem"]))
    pick = [("correct", tp[0]), ("correct", tp[len(tp) // 2]), ("missed", fn[0]) if fn else None,
            ("missed", fn[-1]) if len(fn) > 1 else None, ("false alarm", fp[0]), ("false alarm", fp[1])]
    pick = [p for p in pick if p]
    cache = os.path.join(C.CACHE, "occlusion.json")
    res = C.load_json(cache, {})
    det = PhoneDetector(available_models()[MAIN], conf=0.01)
    start = time.time()
    for kind, it in pick:
        if it["stem"] in res:
            continue
        img = cv2.imread(it["path"])
        H, W = img.shape[:2]
        base = max((b[4] for b in det.detect(img)), default=0.0)
        size, step = 96, 48
        ys, xs = list(range(0, H - size + 1, step)), list(range(0, W - size + 1, step))
        heat = np.zeros((len(ys), len(xs)))
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                im = img.copy()
                im[y:y + size, x:x + size] = 114
                heat[i, j] = base - max((b[4] for b in det.detect(im)), default=0.0)
        res[it["stem"]] = {"kind": kind, "path": it["path"], "base": base, "heat": heat.tolist(),
                           "size": size, "step": step, "boxes": it["boxes"]}
        C.save_json(cache, res)
        if time.time() - start > budget:
            print(f"occlusion: {len(res)}/{len(pick)} (stopped)")
            return False
    print(f"occlusion: {len(res)} done")
    return True


# ---------------------------------------------------------------- stage: analyze

def detection_ap(data, scores, split):
    """Box level AP@0.5 (all boxes of the split, VOC-style all-point interpolation)."""
    import evaluate as E
    preds, n_gt = [], 0
    for it in data:
        if it["split"] != split or it["stem"] not in scores:
            continue
        s = scores[it["stem"]]
        gts = gt_pixels(it, s["W"], s["H"])
        n_gt += len(gts)
        used = set()
        for b in sorted(s["boxes"], key=lambda b: -b[4]):
            best, bi = 0, -1
            for i, g in enumerate(gts):
                if i not in used and E.iou(g, b) > best:
                    best, bi = E.iou(g, b), i
            hit = best >= IOU
            if hit:
                used.add(bi)
            preds.append((b[4], hit))
    preds.sort(key=lambda p: -p[0])
    tp = np.cumsum([p[1] for p in preds])
    fp = np.cumsum([not p[1] for p in preds])
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1)
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[1, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), n_gt


def box_level(data, scores, split, thr):
    import evaluate as E
    tp = fp = fn = 0
    ious = []
    for it in data:
        if it["split"] != split or it["stem"] not in scores:
            continue
        s = scores[it["stem"]]
        gts = gt_pixels(it, s["W"], s["H"])
        preds = [b for b in s["boxes"] if b[4] >= thr]
        a, b, c = E.match(gts, preds, IOU)
        tp, fp, fn = tp + a, fp + b, fn + c
        for g in gts:
            best = max((E.iou(g, p) for p in preds), default=0.0)
            if best > 0:
                ious.append(best)
    return tp, fp, fn, ious


def stage_analyze():
    from sklearn.metrics import precision_recall_curve, roc_curve
    plt = C.style()
    data = items()
    models = available_models()
    scores = {m: C.load_json(os.path.join(C.CACHE, f"scores_{m}.json"), {}) for m in models}
    scores = {m: s for m, s in scores.items() if len(s) == len(data)}
    if MAIN not in scores:
        print("scoring not finished: run 'score' again")
        return
    hashes = C.load_json(os.path.join(C.CACHE, "hashes.json"), {})
    top = {m: {st: max((b[4] for b in v["boxes"]), default=0.0) for st, v in s.items()} for m, s in scores.items()}
    out = {}

    # ---- 1. dataset
    rows = []
    for split in ("train", "val"):
        for batch in sorted({it["batch"] for it in data}):
            sub = [it for it in data if it["split"] == split and it["batch"] == batch]
            rows.append({"split": split, "batch": batch, "phone_photos": sum(bool(it["boxes"]) for it in sub),
                         "no_phone_photos": sum(not it["boxes"] for it in sub),
                         "boxes": sum(len(it["boxes"]) for it in sub)})
    C.write_csv("phone_dataset_counts.csv", rows)
    n_phone = sum(bool(it["boxes"]) for it in data)
    n_empty = len(data) - n_phone
    sizes = Counter((scores[MAIN][it["stem"]]["W"], scores[MAIN][it["stem"]]["H"]) for it in data)
    boxes = [(it["split"], *b) for it in data for b in it["boxes"]]
    bw = np.array([b[3] for b in boxes]); bh = np.array([b[4] for b in boxes])
    area = bw * bh
    cx = np.array([b[1] for b in boxes]); cy = np.array([b[2] for b in boxes])
    edge = np.mean((cx - bw / 2 < 0.02) | (cx + bw / 2 > 0.98) | (cy - bh / 2 < 0.02) | (cy + bh / 2 > 0.98))
    stems = [it["stem"] for it in data]
    dup_exact = len(stems) - len(set(stems))
    desc = lambda a: {"mean": float(np.mean(a)), "std": float(np.std(a)), "min": float(np.min(a)),
                      "q25": float(np.percentile(a, 25)), "median": float(np.median(a)),
                      "q75": float(np.percentile(a, 75)), "max": float(np.max(a))}
    stats = []
    for name, arr in [("box width (share of photo)", bw), ("box height (share of photo)", bh),
                      ("box area (share of photo)", area)]:
        stats.append({"feature": name, **desc(arr)})
    if hashes:
        for name, key in [("brightness (0-255)", "brightness"), ("contrast (std of grey)", "contrast")]:
            for grp, cond in [("phone photos", True), ("no-phone photos", False)]:
                arr = [hashes[it["stem"]][key] for it in data if bool(it["boxes"]) == cond and it["stem"] in hashes]
                stats.append({"feature": f"{name}, {grp}", **desc(arr)})
    C.write_csv("phone_feature_stats.csv", stats)
    # outliers: IQR rule on box area and brightness
    q1, q3 = np.percentile(area, [25, 75])
    out_area = int(np.sum((area < q1 - 1.5 * (q3 - q1)) | (area > q3 + 1.5 * (q3 - q1))))
    out["dataset"] = {"photos": len(data), "phone_photos": n_phone, "no_phone_photos": n_empty,
                      "boxes": len(boxes), "photos_with_2plus_boxes": sum(len(it["boxes"]) > 1 for it in data),
                      "image_sizes": {f"{w}x{h}": c for (w, h), c in sizes.items()},
                      "edge_touching_boxes_share": float(edge), "duplicate_file_names": dup_exact,
                      "box_area_outliers_IQR": out_area,
                      "train": sum(it["split"] == "train" for it in data),
                      "val": sum(it["split"] == "val" for it in data)}

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    batches = sorted({it["batch"] for it in data})
    for k, (split, off) in enumerate([("train", -0.2), ("val", 0.2)]):
        p = [sum(1 for it in data if it["batch"] == b and it["split"] == split and it["boxes"]) for b in batches]
        e = [sum(1 for it in data if it["batch"] == b and it["split"] == split and not it["boxes"]) for b in batches]
        x = np.arange(len(batches)) + off
        axs[0].bar(x, p, 0.38, label=f"{split}: phone", color=["#1f77b4", "#ff7f0e"][k])
        axs[0].bar(x, e, 0.38, bottom=p, label=f"{split}: no phone", color=["#aec7e8", "#ffbb78"][k])
    axs[0].set_xticks(range(len(batches)), batches, rotation=30)
    axs[0].set_title("Photos per batch, class and split"); axs[0].set_ylabel("photos"); axs[0].legend(fontsize=7)
    axs[1].hist(area * 100, bins=30, color="#1f77b4")
    axs[1].set_title("Phone box size"); axs[1].set_xlabel("box area (% of the photo)"); axs[1].set_ylabel("boxes")
    h2 = axs[2].hist2d(cx, cy, bins=12, range=[[0, 1], [0, 1]], cmap="Blues")
    axs[2].invert_yaxis(); axs[2].set_title("Where the phones are"); axs[2].set_xlabel("box centre x (0-1)")
    axs[2].set_ylabel("box centre y (0-1)"); fig.colorbar(h2[3], ax=axs[2], label="boxes")
    C.savefig(fig, "phone_01_dataset.png")

    if hashes:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        for cond, lab in [(True, "phone"), (False, "no phone")]:
            axs[0].hist([hashes[it["stem"]]["brightness"] for it in data if bool(it["boxes"]) == cond], bins=30,
                        alpha=0.6, label=lab)
            axs[1].hist([hashes[it["stem"]]["contrast"] for it in data if bool(it["boxes"]) == cond], bins=30,
                        alpha=0.6, label=lab)
        axs[0].set_title("Brightness by class"); axs[0].set_xlabel("mean grey level"); axs[0].set_ylabel("photos")
        axs[1].set_title("Contrast by class"); axs[1].set_xlabel("std of grey level"); axs[1].set_ylabel("photos")
        axs[0].legend(); axs[1].legend()
        C.savefig(fig, "phone_02_brightness.png")

        # correlation of the simple photo features and the label / score
        feats = {"brightness": [], "contrast": [], "has_phone": [], "box_area": [], "v6_score": []}
        for it in data:
            h = hashes[it["stem"]]
            feats["brightness"].append(h["brightness"]); feats["contrast"].append(h["contrast"])
            feats["has_phone"].append(float(bool(it["boxes"])))
            feats["box_area"].append(sum(b[2] * b[3] for b in it["boxes"]))
            feats["v6_score"].append(top[MAIN][it["stem"]])
        names = list(feats)
        M = np.corrcoef(np.array([feats[k] for k in names]))
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right"); ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.grid(False); ax.set_title("Correlation of photo features (Pearson)")
        fig.colorbar(im, ax=ax)
        C.savefig(fig, "phone_03_correlation.png")
        C.write_csv("phone_correlation.csv", [[n] + [round(v, 3) for v in M[i]] for i, n in enumerate(names)],
                    header=["feature"] + names)

        # ---- leakage: nearest training photo for every validation photo
        train = [it for it in data if it["split"] == "train"]
        tr_hash = np.array([hashes[it["stem"]]["dhash"] for it in train], dtype=np.uint64)
        tr_time = [it["time"] for it in train]
        leak = []
        for it in data:
            if it["split"] != "val":
                continue
            hv = np.uint64(hashes[it["stem"]]["dhash"])
            x = np.bitwise_xor(tr_hash, hv)
            ham = np.array([bin(int(v)).count("1") for v in x])
            j = int(ham.argmin())
            gap = None
            if it["time"] and tr_time[j]:
                from datetime import datetime
                f = "%Y%m%d%H%M%S"
                gaps = [abs((datetime.strptime(it["time"], f) - datetime.strptime(t, f)).total_seconds())
                        for t in tr_time if t]
                gap = min(gaps)
            leak.append({"val_photo": it["stem"], "has_phone": bool(it["boxes"]), "nearest_train_hamming": int(ham[j]),
                         "nearest_train_photo": train[j]["stem"], "seconds_to_nearest_train_frame": gap})
        C.write_csv("phone_leakage_check.csv", leak)
        hams = np.array([r["nearest_train_hamming"] for r in leak])
        gaps = np.array([r["seconds_to_nearest_train_frame"] for r in leak if r["seconds_to_nearest_train_frame"] is not None])
        out["leakage"] = {"val_photos": len(leak), "near_duplicate_le5bits": int(np.sum(hams <= 5)),
                          "near_duplicate_le10bits": int(np.sum(hams <= 10)),
                          "median_hamming": float(np.median(hams)),
                          "within_5s_of_train_frame": int(np.sum(gaps <= 5)),
                          "within_60s_of_train_frame": int(np.sum(gaps <= 60)), "median_gap_s": float(np.median(gaps))}
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        axs[0].hist(hams, bins=range(0, 34), color="#d62728")
        axs[0].axvline(5.5, ls="--", c="k", lw=1)
        axs[0].set_title("Validation photo vs nearest training photo"); axs[0].set_xlabel("dHash distance (bits of 64)")
        axs[0].set_ylabel("validation photos")
        axs[1].hist(np.clip(gaps, 0, 120), bins=40, color="#9467bd")
        axs[1].set_title("Time to the nearest training frame"); axs[1].set_xlabel("seconds (capped at 120)")
        axs[1].set_ylabel("validation photos")
        C.savefig(fig, "phone_04_leakage.png")

    # ---- 2. metrics, every model, validation + train
    metric_rows, curves = [], {}
    split_items = {s: [it for it in data if it["split"] == s] for s in ("train", "val")}
    for m in scores:
        for split in ("train", "val"):
            sub = split_items[split]
            y = [bool(it["boxes"]) for it in sub]
            s = [top[m][it["stem"]] for it in sub]
            for thr in (T_USE, T_INSTANT):
                r = C.binary_metrics(y, s, thr)
                metric_rows.append({"model": m, "split": split, **r})
            if split == "val":
                curves[m] = (np.array(y, int), np.array(s))
        ap, ngt = detection_ap(data, scores[m], "val")
        tp, fp, fn, ious = box_level(data, scores[m], "val", T_USE)
        ms = [v["ms"] for v in scores[m].values()]
        out.setdefault("box_level", {})[m] = {"AP50_val": ap, "gt_boxes": ngt, "TP": tp, "FP": fp, "FN": fn,
                                              "mean_IoU_matched": float(np.mean(ious)) if ious else None,
                                              "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
                                              "file_MB": os.path.getsize(models[m]) / 1e6}
    C.write_csv("phone_metrics_all.csv", metric_rows)
    C.write_csv("phone_box_level.csv", [{"model": m, **v} for m, v in out["box_level"].items()])

    # ---- confidence intervals (photo bootstrap and recording-minute bootstrap) for v6
    val = split_items["val"]
    y = np.array([bool(it["boxes"]) for it in val])
    clusters = np.array([it["minute"] for it in val])
    ci_rows = []
    for m in scores:
        s = np.array([top[m][it["stem"]] for it in val])
        for name, fn in [("recall", lambda i: np.mean(s[i][y[i]] >= T_USE)),
                         ("specificity", lambda i: np.mean(s[i][~y[i]] < T_USE)),
                         ("F1", lambda i: C.binary_metrics(y[i], s[i], T_USE)["F1"]),
                         ("MCC", lambda i: C.binary_metrics(y[i], s[i], T_USE)["MCC"]),
                         ("ROC_AUC", lambda i: C.binary_metrics(y[i], s[i], T_USE)["ROC_AUC"])]:
            point = fn(np.arange(len(val)))
            lo, hi = C.bootstrap_ci(fn, len(val), reps=1000)
            clo, chi = C.bootstrap_ci(fn, len(val), clusters=clusters, reps=1000)
            ci_rows.append({"model": m, "metric": name, "value": point, "ci95_photos_low": lo, "ci95_photos_high": hi,
                            "ci95_recordings_low": clo, "ci95_recordings_high": chi})
    C.write_csv("phone_confidence_intervals.csv", ci_rows)
    out["recording_minutes_in_val"] = int(len(np.unique(clusters)))

    # ---- statistical tests, v6 against every other model
    tests = []
    s6 = np.array([top[MAIN][it["stem"]] for it in val])
    for m in scores:
        if m == MAIN:
            continue
        sm = np.array([top[m][it["stem"]] for it in val])
        a, b, p = C.mcnemar((s6 >= T_USE) == y, (sm >= T_USE) == y)
        a1, a2, z, pd = C.delong(y, s6, sm)
        tests.append({"comparison": f"{MAIN} vs {m}", "only_v6_right": a, f"only_other_right": b,
                      "mcnemar_p": p, "auc_v6": a1, "auc_other": a2, "delong_z": z, "delong_p": pd})
    C.write_csv("phone_significance.csv", tests)

    # ---- figures: ROC, PR, confusion, probability distribution, calibration
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, (yy, ss) in curves.items():
        fpr, tpr, _ = roc_curve(yy, ss)
        pr, rc, _ = precision_recall_curve(yy, ss)
        r = [x for x in metric_rows if x["model"] == m and x["split"] == "val" and x["threshold"] == T_USE][0]
        axs[0].plot(fpr, tpr, lw=2 if m == MAIN else 1.2, label=f"{m} (AUC {r['ROC_AUC']:.3f})")
        axs[1].plot(rc, pr, lw=2 if m == MAIN else 1.2, label=f"{m} (AP {r['PR_AUC_AP']:.3f})")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set_title("ROC curve, validation photos"); axs[0].set_xlabel("false positive rate"); axs[0].set_ylabel("true positive rate")
    axs[1].set_title("Precision-recall curve, validation photos"); axs[1].set_xlabel("recall"); axs[1].set_ylabel("precision")
    axs[0].legend(); axs[1].legend(loc="lower left")
    C.savefig(fig, "phone_05_roc_pr.png")

    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for k, thr in enumerate((T_USE, T_INSTANT)):
        r = [x for x in metric_rows if x["model"] == MAIN and x["split"] == "val" and x["threshold"] == thr][0]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        for j, (mat, fmt, ttl) in enumerate([(cm, "d", "counts"), (cm / cm.sum(1, keepdims=True), ".1%", "row %")]):
            ax = axs[k * 2 + j]
            ax.imshow(mat, cmap="Blues"); ax.grid(False)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, format(mat[a, b], fmt), ha="center", va="center", fontsize=11)
            ax.set_xticks([0, 1], ["no phone", "phone"]); ax.set_yticks([0, 1], ["no phone", "phone"])
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"v6 at {thr}, {ttl}")
    C.savefig(fig, "phone_06_confusion.png")

    yy, ss = curves[MAIN]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].hist(ss[yy == 1], bins=25, range=(0, 1), alpha=0.7, label="photos with a phone")
    axs[0].hist(ss[yy == 0], bins=25, range=(0, 1), alpha=0.7, label="photos without")
    for t in (T_USE, T_INSTANT):
        axs[0].axvline(t, c="k", ls="--", lw=0.8)
    axs[0].set_title("v6 score distribution (validation)"); axs[0].set_xlabel("highest phone score in the photo")
    axs[0].set_ylabel("photos"); axs[0].legend()
    e, bins = C.ece(yy, ss)
    axs[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[1].plot([b[1] for b in bins], [b[2] for b in bins], "o-", label=f"v6 (ECE {e:.3f})")
    for b in bins:
        axs[1].annotate(str(b[3]), (b[1], b[2]), fontsize=7, xytext=(3, -9), textcoords="offset points")
    axs[1].set_title("Reliability diagram (validation)"); axs[1].set_xlabel("mean score in bin")
    axs[1].set_ylabel("share of photos with a phone"); axs[1].legend()
    C.savefig(fig, "phone_07_scores_calibration.png")
    out["ECE_v6"] = e

    # train vs val (generalisation gap)
    gap = []
    for m in scores:
        g = {sp: [x for x in metric_rows if x["model"] == m and x["split"] == sp and x["threshold"] == T_USE][0]
             for sp in ("train", "val")}
        gap.append({"model": m, **{f"{k}_{sp}": g[sp][k] for sp in ("train", "val")
                                    for k in ("recall_sensitivity", "specificity", "F1", "ROC_AUC")}})
    C.write_csv("phone_train_vs_val.csv", gap)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(gap))
    for k, (key, lab) in enumerate([("F1", "F1"), ("recall_sensitivity", "recall"), ("specificity", "specificity")]):
        ax.bar(x + (k - 1) * 0.27, [g[f"{key}_train"] - g[f"{key}_val"] for g in gap], 0.27, label=lab)
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(x, [g["model"] for g in gap]); ax.set_ylabel("train minus validation")
    ax.set_title("Generalisation gap at threshold 0.45"); ax.legend()
    C.savefig(fig, "phone_08_generalisation_gap.png")

    # ---- error analysis
    err = []
    for it in val:
        s = top[MAIN][it["stem"]]
        if bool(it["boxes"]) != (s >= T_USE):
            area_ = sum(b[2] * b[3] for b in it["boxes"])
            err.append({"photo": it["stem"], "batch": it["batch"], "type": "missed phone" if it["boxes"] else "false alarm",
                        "v6_score": round(s, 3), "box_area_pct": round(100 * area_, 2),
                        "brightness": round(hashes[it["stem"]]["brightness"], 1) if hashes else "",
                        **{f"{m}_score": round(top[m][it["stem"]], 3) for m in scores if m != MAIN}})
    C.write_csv("phone_errors_v6.csv", err)
    # recall by box size bin and by batch
    by = []
    for lo, hi in [(0, 0.01), (0.01, 0.03), (0.03, 0.06), (0.06, 0.12), (0.12, 1)]:
        sub = [it for it in val if it["boxes"] and lo <= max(b[2] * b[3] for b in it["boxes"]) < hi]
        if sub:
            by.append({"group": f"box area {lo * 100:.0f}-{hi * 100:.0f}%", "phones": len(sub),
                       **{f"recall_{m}": np.mean([top[m][it['stem']] >= T_USE for it in sub]) for m in scores}})
    for b in batches:
        sub = [it for it in val if it["boxes"] and it["batch"] == b]
        if sub:
            by.append({"group": f"batch {b}", "phones": len(sub),
                       **{f"recall_{m}": np.mean([top[m][it['stem']] >= T_USE for it in sub]) for m in scores}})
    sub = [it for it in val if it["boxes"] and any(b[0] - b[2] / 2 < 0.02 or b[0] + b[2] / 2 > 0.98 or
                                                  b[1] - b[3] / 2 < 0.02 or b[1] + b[3] / 2 > 0.98 for b in it["boxes"])]
    if sub:
        by.append({"group": "phone touching the edge", "phones": len(sub),
                   **{f"recall_{m}": np.mean([top[m][it['stem']] >= T_USE for it in sub]) for m in scores}})
    C.write_csv("phone_recall_by_group.csv", by)
    # do the models make the same mistakes?
    wrong = {m: set(it["stem"] for it in val if bool(it["boxes"]) != (top[m][it["stem"]] >= T_USE)) for m in scores}
    overlap = [{"model_a": a, "model_b": b, "errors_a": len(wrong[a]), "errors_b": len(wrong[b]),
                "shared_errors": len(wrong[a] & wrong[b]),
                "jaccard": len(wrong[a] & wrong[b]) / max(len(wrong[a] | wrong[b]), 1)}
               for i, a in enumerate(scores) for b in list(scores)[i + 1:]]
    C.write_csv("phone_error_overlap.csv", overlap)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    groups = [r for r in by if r["group"].startswith("box area")]
    x = np.arange(len(groups))
    for k, m in enumerate(scores):
        axs[0].bar(x + (k - len(scores) / 2) * 0.16 + 0.08, [r[f"recall_{m}"] for r in groups], 0.16, label=m)
    axs[0].set_xticks(x, [r["group"].replace("box area ", "") + f"\n(n={r['phones']})" for r in groups])
    axs[0].set_xlabel("phone box area (% of photo)"); axs[0].set_ylabel("recall at 0.45")
    axs[0].set_title("Recall by phone size (validation)"); axs[0].legend(fontsize=7)
    errs = [e for e in err]
    axs[1].scatter([e["box_area_pct"] for e in errs if e["type"] == "missed phone"],
                   [e["v6_score"] for e in errs if e["type"] == "missed phone"], label="missed phones", c="#d62728")
    fa = [e for e in errs if e["type"] == "false alarm"]
    axs[1].scatter([0] * len(fa), [e["v6_score"] for e in fa], marker="x", c="k", label="false alarms (no box)")
    axs[1].axhline(T_USE, ls="--", c="grey", lw=0.8)
    axs[1].set_xlabel("phone box area (% of photo)"); axs[1].set_ylabel("v6 score")
    axs[1].set_title("v6 errors: size and confidence"); axs[1].legend()
    C.savefig(fig, "phone_09_errors.png")

    # ---- robustness
    rob_rows = []
    for m in (MAIN, "v3"):
        rob = C.load_json(os.path.join(C.CACHE, f"robust_{m}.json"), {})
        if not rob or any(len(v) < len(PERTURB) for v in rob.values()):
            continue
        for kind in PERTURB:
            yy_ = np.array([bool(it["boxes"]) for it in val if it["stem"] in rob])
            ss_ = np.array([rob[it["stem"]][kind] for it in val if it["stem"] in rob])
            r = C.binary_metrics(yy_, ss_, T_USE)
            rob_rows.append({"model": m, "change": kind, "recall": r["recall_sensitivity"],
                             "specificity": r["specificity"], "F1": r["F1"], "ROC_AUC": r["ROC_AUC"]})
    if rob_rows:
        C.write_csv("phone_robustness.csv", rob_rows)
        fig, ax = plt.subplots(figsize=(10, 3.8))
        x = np.arange(len(PERTURB))
        for k, m in enumerate(sorted({r["model"] for r in rob_rows}, key=lambda v: v != MAIN)):
            rr = [r for r in rob_rows if r["model"] == m]
            ax.bar(x + (k - 0.5) * 0.36, [r["recall"] for r in rr], 0.36, label=f"{m} recall")
            ax.plot(x + (k - 0.5) * 0.36, [r["specificity"] for r in rr], "o", label=f"{m} specificity")
        ax.set_xticks(x, PERTURB, rotation=20); ax.set_ylim(0, 1.05); ax.set_ylabel("share")
        ax.set_title("Robustness: validation photos changed before the model sees them (threshold 0.45)")
        ax.legend(fontsize=7, ncol=2)
        C.savefig(fig, "phone_10_robustness.png")

    # ---- occlusion maps
    occ = C.load_json(os.path.join(C.CACHE, "occlusion.json"), {})
    if occ:
        fig, axs = plt.subplots(1, len(occ), figsize=(3.4 * len(occ), 3.2))
        axs = np.atleast_1d(axs)
        for ax, (stem, o) in zip(axs, occ.items()):
            img = cv2.cvtColor(cv2.imread(o["path"]), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            heat = np.array(o["heat"])
            big = cv2.resize(np.maximum(heat, 0).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            ax.imshow(img); ax.imshow(big, cmap="jet", alpha=0.45, vmin=0, vmax=max(0.05, heat.max()))
            for b in o["boxes"]:
                x0, y0 = (b[0] - b[2] / 2) * W, (b[1] - b[3] / 2) * H
                ax.add_patch(plt.Rectangle((x0, y0), b[2] * W, b[3] * H, fill=False, ec="lime", lw=1.5))
            ax.set_title(f"{o['kind']}, score {o['base']:.2f}", fontsize=9); ax.axis("off")
        fig.suptitle("v6 occlusion sensitivity: red = covering this area lowers the phone score most (green = label)")
        C.savefig(fig, "phone_11_occlusion.png")

    # ---- model cost
    cost = []
    try:
        import onnx
        for m, p in models.items():
            mdl = onnx.load(p)
            params = int(sum(np.prod(t.dims) for t in mdl.graph.initializer))
            cost.append({"model": m, "parameters": params, "file_MB": round(os.path.getsize(p) / 1e6, 1),
                         "median_ms_cpu": round(out["box_level"][m]["median_ms"], 1),
                         "p95_ms_cpu": round(out["box_level"][m]["p95_ms"], 1)})
    except ImportError:
        for m, p in models.items():
            cost.append({"model": m, "parameters": "onnx package not installed",
                         "file_MB": round(os.path.getsize(p) / 1e6, 1),
                         "median_ms_cpu": round(out["box_level"][m]["median_ms"], 1),
                         "p95_ms_cpu": round(out["box_level"][m]["p95_ms"], 1)})
    C.write_csv("phone_model_cost.csv", cost)

    # ---- training logs, if someone saved them
    logs = sorted(glob.glob(os.path.join(C.RA, "training_logs", "*.csv")))
    out["training_logs"] = [os.path.basename(p) for p in logs]
    for p in logs:
        import csv
        rows_ = list(csv.DictReader(open(p)))
        rows_ = [{k.strip(): v for k, v in r.items()} for r in rows_]
        if not rows_ or "epoch" not in rows_[0]:
            continue
        ep = [float(r["epoch"]) for r in rows_]
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        for k in ("train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss"):
            if k in rows_[0]:
                axs[0].plot(ep, [float(r[k]) for r in rows_], label=k)
        for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            if k in rows_[0]:
                axs[1].plot(ep, [float(r[k]) for r in rows_], label=k)
        axs[0].set_title(f"Loss curves ({os.path.basename(p)})"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("loss")
        axs[1].set_title("Validation metrics"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("value")
        axs[0].legend(fontsize=7); axs[1].legend(fontsize=7)
        C.savefig(fig, f"phone_12_training_{os.path.splitext(os.path.basename(p))[0]}.png")

    C.save_json(os.path.join(C.TABLES, "phone_summary.json"), out)
    print("phone analysis written to results/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["score", "hashes", "robust", "occlusion", "analyze", "all"])
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    if a.stage == "all":
        for st in (stage_score, stage_hashes, stage_robust, stage_occlusion):
            st(a.budget)
        stage_analyze()
    elif a.stage == "analyze":
        stage_analyze()
    else:
        {"score": stage_score, "hashes": stage_hashes, "robust": stage_robust, "occlusion": stage_occlusion}[a.stage](a.budget)


if __name__ == "__main__":
    main()
