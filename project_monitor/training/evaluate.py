"""
Evaluates the phone models on our own labelled photos and writes an HTML report:
    training/eval_report/report.html

What it measures, for every .onnx phone model in models/ (best.onnx, best_v1.onnx, ...):
  1. Precision / recall / F1 (a box counts as correct when it overlaps the label by IoU >= 0.5),
     separately for photos the model trained on and validation photos it never saw.
  2. Exam view: % of phone photos where it found a phone, % of no-phone photos with a false alarm.
  3. Small parts: the photo is cut so only 60 / 40 / 25 / 15 % of the phone is left at the edge.
  4. Confidence threshold sweep, to pick the best OUR_PHONE_MIN_SCORE for web/config.js.
  5. Pictures of every miss and false alarm (green = your label, red = the model).
  6. Suggestions based on the numbers.

Run from the project_monitor folder (with the .venv active):
    python training/evaluate.py                       # every model in models/, and all of them combined
    python training/evaluate.py --models models/best.onnx models/best.onnx,models/best_v1.onnx
    (a comma joins models into one combined model: a phone counts if either sees it)
"""

import argparse
import glob
import html
import os
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_model import PhoneDetector  # noqa: E402

OUT = os.path.join(ROOT, "training", "eval_report")
FRACTIONS = (0.6, 0.4, 0.25, 0.15)
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)


# ---------------------------------------------------------------- data

def load_data():
    """Every batch folder (to_label, to_label_2, ...) with labels from every makesense export.
    Same train/val split as prepare_dataset.py."""
    import prepare_dataset as P
    raw = P.load_labels()
    labels = {stem: [tuple(map(float, l.split()[1:5])) for l in text.splitlines() if l.strip()]
              for stem, text in raw.items()}
    split = lambda i: "val" if (i // 10) % 5 == 0 else "train"
    items = []
    for folder in P.batches():
        if "synth" in folder:
            continue                      # generated photos are for training only, never for testing
        for group in ("phone", "no_phone"):
            paths = sorted(glob.glob(os.path.join(folder, group, "*.jpg")))
            for i, p in enumerate(paths):
                stem = os.path.splitext(os.path.basename(p))[0]
                boxes = labels.get(stem, []) if group == "phone" else []
                if group == "phone" and not boxes:
                    continue              # phone photo without a box: not used (same as prepare_dataset.py)
                items.append(dict(path=p, stem=stem, split=split(i), boxes=boxes, batch=os.path.basename(folder)))
    return items


def to_pixels(box, W, H):
    cx, cy, w, h = box
    return ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)


def iou(a, b):
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def match(gts, preds, thr=0.5):
    """Greedy matching. Returns tp, fp, fn."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda b: -b[4]):
        best, bi = 0, -1
        for i, g in enumerate(gts):
            if i not in used and iou(g, p) > best:
                best, bi = iou(g, p), i
        if best >= thr:
            used.add(bi)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def cut_to_fraction(img, gt, frac):
    """Cut the frame so only `frac` of the phone's width is left, at the edge."""
    x, y, w, h = gt
    W = img.shape[1]
    if x + w / 2 < W / 2:   # phone on the left half: keep the right part of the frame
        return img[:, int(x + w - frac * w):]
    return img[:, :int(x + frac * w)]


# ---------------------------------------------------------------- evaluation

def evaluate(model_path, items, conf):
    # "a.onnx,b.onnx" = the models combined (a phone counts if either sees it)
    paths = model_path.split(",")
    det = PhoneDetector(paths, conf=min(THRESHOLDS))   # low threshold, filtered below
    name = " + ".join(os.path.splitext(os.path.basename(p))[0] for p in paths)
    folder = name.replace(" + ", "+")
    err_dir = os.path.join(OUT, "errors", folder)
    os.makedirs(err_dir, exist_ok=True)

    r = dict(name=name, errors=[])
    stats = {s: dict(tp=0, fp=0, fn=0) for s in ("train", "val", "all")}
    exam = {s: dict(pos=0, found=0, neg=0, alarm=0) for s in ("train", "val", "all")}
    sweep = {t: dict(found=0, pos=0, alarm=0, neg=0) for t in THRESHOLDS}
    partial = {f: [0, 0] for f in FRACTIONS}
    times = []

    for it in items:
        img = cv2.imread(it["path"])
        H, W = img.shape[:2]
        t0 = time.time()
        all_preds = det.detect(img)
        times.append(time.time() - t0)
        preds = [p for p in all_preds if p[4] >= conf]
        gts = [to_pixels(b, W, H) for b in it["boxes"]]
        is_phone = bool(gts)

        tp, fp, fn = match(gts, preds)
        for s in (it["split"], "all"):
            stats[s]["tp"] += tp; stats[s]["fp"] += fp; stats[s]["fn"] += fn
            if is_phone:
                exam[s]["pos"] += 1; exam[s]["found"] += bool(preds)
            else:
                exam[s]["neg"] += 1; exam[s]["alarm"] += bool(preds)
        for t in THRESHOLDS:
            hit = any(p[4] >= t for p in all_preds)
            if is_phone:
                sweep[t]["pos"] += 1; sweep[t]["found"] += hit
            else:
                sweep[t]["neg"] += 1; sweep[t]["alarm"] += hit

        # Pictures of the mistakes
        kind = "missed" if is_phone and not preds else "false alarm" if not is_phone and preds else \
               "bad box" if fn or fp else None
        if kind:
            pic = img.copy()
            for g in gts:
                cv2.rectangle(pic, (int(g[0]), int(g[1])), (int(g[0] + g[2]), int(g[1] + g[3])), (0, 200, 0), 3)
            for p in preds:
                cv2.rectangle(pic, (p[0], p[1]), (p[0] + p[2], p[1] + p[3]), (0, 0, 255), 3)
                cv2.putText(pic, f"{p[4]:.2f}", (p[0], max(18, p[1] - 6)), 0, 0.7, (0, 0, 255), 2)
            best = max([q[4] for q in all_preds], default=0)
            fname = f"{kind.replace(' ', '_')}_{it['stem']}.jpg"
            cv2.imwrite(os.path.join(err_dir, fname), cv2.resize(pic, (480, 360)))
            r["errors"].append(dict(kind=kind, file=f"errors/{folder}/{fname}", split=it["split"],
                                    stem=it["stem"], best=best))

        # Small parts of the phone
        if is_phone and len(gts) == 1:
            for f in FRACTIONS:
                crop = cut_to_fraction(img, gts[0], f)
                if crop.shape[1] < W * 0.4:
                    continue
                partial[f][1] += 1
                partial[f][0] += any(p[4] >= conf for p in det.detect(crop))

    def prf(s):
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        p = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        return dict(precision=p, recall=rc, f1=2 * p * rc / (p + rc) if p + rc else 0, **s)

    r["prf"] = {s: prf(v) for s, v in stats.items()}
    r["exam"] = exam
    r["sweep"] = sweep
    r["partial"] = partial
    r["ms"] = 1000 * float(np.median(times[1:] or times))
    return r


# ---------------------------------------------------------------- suggestions

def suggestions(r, conf):
    s = []
    tr, va = r["prf"]["train"], r["prf"]["val"]
    ex = r["exam"]["all"]
    if tr["recall"] - va["recall"] > 0.10:
        s.append(f"Recall is {tr['recall']:.0%} on training photos but {va['recall']:.0%} on photos it never saw: "
                 "the model partly memorised our photos. More varied photos (other phones, rooms, lighting) will help.")
    p25 = r["partial"][0.25]
    p15 = r["partial"][0.15]
    if p25[1] and p25[0] / p25[1] < 0.8:
        s.append(f"With 25% of the phone visible it finds only {p25[0]}/{p25[1]}. "
                 "Record more photos with just the edge of a phone at the sides and bottom of the frame.")
    if p15[1] and p15[0] / p15[1] < 0.5:
        s.append(f"With 15% visible it finds {p15[0]}/{p15[1]}. Very thin slivers are the weakest point; "
                 "add photos where only a corner or the thin side of the phone shows.")
    if ex["alarm"]:
        s.append(f"{ex['alarm']} no-phone photo(s) gave a false alarm (see the pictures below). "
                 "Add more photos of those objects to dataset/no_phone and retrain, or raise the threshold.")
    # best threshold: the highest recall with no false alarms
    ok = [(t, v) for t, v in r["sweep"].items() if v["alarm"] == 0]
    now = r["sweep"].get(conf)
    if ok and now:
        # highest threshold among those that find the most phones with no false alarms
        most = max(v["found"] for _, v in ok)
        t = max(t for t, v in ok if v["found"] == most)
        if most > now["found"] or (now["alarm"] and most >= now["found"]):
            s.append(f"Threshold {t} finds {most}/{now['pos']} phone photos with no false alarms "
                     f"(now {conf}: {now['found']} found, {now['alarm']} false alarms). "
                     f"Consider OUR_PHONE_MIN_SCORE: {t} in web/config.js.")
        else:
            s.append(f"The threshold {conf} is already the best for these photos.")
    missed = [e for e in r["errors"] if e["kind"] == "missed"]
    near = [e for e in missed if e["best"] >= 0.1]
    if near:
        s.append(f"{len(near)} of the {len(missed)} missed photos had a box just below the threshold "
                 "(see 'best score' below): a slightly lower threshold would catch them.")
    s.append("These photos are all of the same room and mostly one phone. To know how it does on any phone, "
             "also look at the 'coco' result of notebook cell 6 (photos it never saw).")
    return s


# ---------------------------------------------------------------- report

def pct(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def write_report(results, items, conf):
    n_pos = sum(bool(i["boxes"]) for i in items)
    n_neg = len(items) - n_pos
    n_val = sum(i["split"] == "val" for i in items)
    h = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Phone model report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 28px; color: #222; max-width: 1200px; }}
table {{ border-collapse: collapse; margin: 8px 0 22px; }}
th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: center; }}
th {{ background: #f2f2f2; }} td.l {{ text-align: left; }}
.good {{ color: #1b7f2a; font-weight: bold; }} .bad {{ color: #c62828; font-weight: bold; }}
.gallery {{ display: flex; flex-wrap: wrap; gap: 10px; }}
.gallery div {{ width: 240px; font-size: 12px; }} .gallery img {{ width: 240px; border-radius: 4px; }}
li {{ margin-bottom: 6px; }}
</style></head><body>
<h1>Phone model report</h1>
<p>{n_pos} photos with a phone, {n_neg} without. {n_val} of them are validation photos (never used in training).
Confidence threshold: {conf}. A box is correct when it overlaps the label by IoU &ge; 0.5.</p>"""]

    h.append("<h2>1. Precision, recall, F1</h2><table><tr><th>Model</th><th>Photos</th><th>Precision</th>"
             "<th>Recall</th><th>F1</th><th>Correct boxes</th><th>Wrong boxes</th><th>Missed phones</th></tr>")
    for r in results:
        for s in ("val", "train", "all"):
            m = r["prf"][s]
            label = {"val": "validation (never seen)", "train": "training", "all": "all"}[s]
            h.append(f"<tr><td>{r['name']}</td><td class='l'>{label}</td><td>{m['precision']:.2f}</td>"
                     f"<td>{m['recall']:.2f}</td><td>{m['f1']:.2f}</td><td>{m['tp']}</td><td>{m['fp']}</td><td>{m['fn']}</td></tr>")
    h.append("</table>")

    h.append("<h2>2. What the exam sees</h2><p>Per photo: did it find a phone at all?</p><table><tr><th>Model</th>"
             "<th>Phone found (validation)</th><th>Phone found (all)</th><th>False alarms (no-phone photos)</th>"
             "<th>Speed</th></tr>")
    for r in results:
        v, a = r["exam"]["val"], r["exam"]["all"]
        cls = "good" if a["alarm"] == 0 else "bad"
        h.append(f"<tr><td>{r['name']}</td><td>{pct(v['found'], v['pos'])}</td><td>{pct(a['found'], a['pos'])}</td>"
                 f"<td class='{cls}'>{pct(a['alarm'], a['neg'])}</td><td>{r['ms']:.0f} ms/frame</td></tr>")
    h.append("</table>")

    h.append("<h2>3. Small part of the phone</h2><p>Each photo is cut so only part of the phone is left at the "
             "edge of the frame.</p><table><tr><th>Model</th>" +
             "".join(f"<th>{int(f * 100)}% visible</th>" for f in FRACTIONS) + "</tr>")
    for r in results:
        h.append(f"<tr><td>{r['name']}</td>" +
                 "".join(f"<td>{pct(*r['partial'][f])}</td>" for f in FRACTIONS) + "</tr>")
    h.append("</table>")

    h.append("<h2>4. Confidence threshold</h2><p>Lower = catches more phones but more false alarms. "
             "The exam uses <code>OUR_PHONE_MIN_SCORE</code> in web/config.js.</p><table><tr><th>Model</th>" +
             "".join(f"<th>{t}</th>" for t in THRESHOLDS) + "</tr>")
    for r in results:
        cells = []
        for t in THRESHOLDS:
            v = r["sweep"][t]
            cells.append(f"<td>found {v['found']}/{v['pos']}<br>"
                         f"<span class='{'bad' if v['alarm'] else 'good'}'>alarms {v['alarm']}</span></td>")
        h.append(f"<tr><td>{r['name']}</td>{''.join(cells)}</tr>")
    h.append("</table>")

    h.append("<h2>5. Suggestions</h2>")
    for r in results:
        h.append(f"<h3>{r['name']}</h3><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in suggestions(r, conf)) + "</ul>")

    h.append("<h2>6. Mistakes</h2><p>Green = your label, red = the model (with its score).</p>")
    for r in results:
        h.append(f"<h3>{r['name']}: {len(r['errors'])} photos</h3><div class='gallery'>")
        for e in sorted(r["errors"], key=lambda e: e["kind"]):
            h.append(f"<div><img src='{e['file']}'><br><b>{e['kind']}</b> ({e['split']})<br>"
                     f"best score {e['best']:.2f}<br>{e['stem']}</div>")
        h.append("</div>")
    h.append("</body></html>")

    path = os.path.join(OUT, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="onnx files (default: every phone model in models/)")
    ap.add_argument("--conf", type=float, default=0.3, help="confidence threshold (default 0.3)")
    args = ap.parse_args()

    models = args.models or sorted(p for p in glob.glob(os.path.join(ROOT, "models", "*.onnx")))
    if not models:
        sys.exit("No .onnx model found in models/")
    if not args.models and len(models) > 1:
        models.append(",".join(models))     # also test all of them combined
    items = load_data()
    print(f"{sum(bool(i['boxes']) for i in items)} phone photos, {sum(not i['boxes'] for i in items)} without")

    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT, exist_ok=True)
    results = []
    for m in models:
        print("evaluating", " + ".join(os.path.relpath(p, ROOT) for p in m.split(",")), "...")
        r = evaluate(m, items, args.conf)
        v, a = r["prf"]["val"], r["exam"]["all"]
        print(f"  validation: precision {v['precision']:.2f}  recall {v['recall']:.2f}  F1 {v['f1']:.2f}  |  "
              f"false alarms {a['alarm']}/{a['neg']}  |  25% visible {pct(*r['partial'][0.25])}")
        results.append(r)
    path = write_report(results, items, args.conf)
    print("\nReport:", path)


if __name__ == "__main__":
    main()
