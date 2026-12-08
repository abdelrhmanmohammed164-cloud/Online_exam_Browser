# ======================================================================
# Analysis of our face recognition model, with charts
#
# Trains a model on part of the photos (same split as Test 6 in test_model.py),
# runs every other photo through it, and saves:
#   results/*.png        one chart per question (DSP pipeline, scores, ROC,
#                        FAR / FRR, results per group, metrics, speed, sunglasses)
#   results/report.html  all charts with the numbers and a short analysis
#
# The real model (live_model.pkl) and your photos are NOT changed.
#
# Run from the terminal, inside the project folder (takes about 3 minutes):
#   python3.14 analyze_model.py
# then open results/report.html in Chrome or Safari.
# ======================================================================


# %% Section 1: Imports and settings
import html
import os
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                         # save the charts to files, no windows
import matplotlib.pyplot as plt

import live_camera as lc
import test_model as tm

OUT_DIR = os.path.join(lc.BASE_DIR, "results")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # series colors, always in this order
INK, INK_LIGHT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_LIGHT, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT, "legend.frameon": False,
})
FIGURES = []                                   # (file name, title, analysis text) for the report


def save(fig, name, title, text):
    """Save one chart as PNG and remember it for the report."""
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), facecolor="white")
    plt.close(fig)
    FIGURES.append((name, title, text))
    print(f"  saved results/{name}")


def pct(x):
    return f"{100 * x:.1f}%"


# %% Section 2: Collect the results (same split as Test 6)
def collect(det):
    """Train on part of the photos, then run the rest through both stages.
    Returns the model, the registered people and one row (dict) per test photo."""
    yunet, deep = lc.load_yunet(), lc.load_deep()
    friends = tm.camera_people()
    folders, tests = {}, []                    # tests: (group, person or None = stranger, path)
    for p in tm.ORL_PEOPLE:
        if p in tm.STRANGERS:
            tests += [("strangers", None, f) for f in tm.person_images(p)]
        else:
            folders[p] = tm.person_images(p)[:tm.TRAIN_PER_PERSON]
            tests += [("ORL", p, f) for f in tm.person_images(p)[tm.TRAIN_PER_PERSON:]]
    for p in tm.YALE_PEOPLE:                   # registered without their glasses photos
        if p in tm.STRANGERS:
            tests += [("strangers", None, f) for f in tm.person_images(p)]
            continue
        glasses = [f for f in tm.person_images(p) if os.path.basename(f) in ("glasses.png", "noglasses.png")]
        folders[p] = [f for f in tm.person_images(p) if f not in glasses]
        if p == "yale03":                      # his "glasses" are dark sunglasses
            glasses = [f for f in glasses if not f.endswith("/glasses.png")]
        tests += [("glasses on / off", p, f) for f in glasses]
    for p in friends:
        photos = sorted(tm.real_photos(p), key=lambda f: int(os.path.basename(f).split(".")[0]))
        if p in friends[:2]:                   # 2 camera people play strangers
            tests += [("strangers", None, f) for f in photos]
        else:
            folders[p] = photos[:10]
            tests += [("camera, head turned", p, f) for f in photos[10:]]
    print(f"Training on {len(folders)} people...")
    model = tm.train_on(folders)

    print(f"Testing {len(tests)} photos...")
    rows = []
    for group, p, f in tests:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        label, dist, margin = lc.recognize(model, lc.face_from_image(gray, det))   # stage 1
        d, vec = tm.deep_result(gray, yunet, deep, model)                       # stage 2
        own = -1.0                             # similarity to the right person (strangers: to anyone)
        if vec is not None:
            own = d["sim"] if p is None else d["scores"].get(p, -1.0)
        rows.append({"group": group, "person": p, "label": label, "dist": dist, "sim": own,
                     "dsp": label if lc.accept(label, dist, margin, lc.THRESHOLD) else None,
                     "final": lc.decide(label, dist, margin, d, lc.THRESHOLD)})
    return model, folders, rows


# %% Section 3: Metrics
def metrics(rows, key):
    """key = "dsp" (DSP alone) or "final" (two stages)."""
    no = (None, "unsure", "sunglasses")                     # answers that let nobody in
    members = [r for r in rows if r["person"] is not None]
    strangers = [r for r in rows if r["person"] is None]
    tp = sum(r[key] == r["person"] for r in members)
    wrong = sum(r[key] not in no + (r["person"],) for r in members)
    fps = sum(r[key] not in no for r in strangers)
    precision = tp / max(tp + wrong + fps, 1)
    recall = tp / len(members)
    return {"Accuracy": (tp + len(strangers) - fps) / len(rows), "Precision": precision,
            "Recall (TAR)": recall, "F1": 2 * precision * recall / max(precision + recall, 1e-9),
            "FAR": fps / len(strangers), "FRR": 1 - recall, "Wrong person": wrong / len(members)}


def far_frr(genuine, strangers, thresholds):
    """For every threshold (score >= t means accept): FAR and FRR."""
    far = np.array([np.mean(strangers >= t) for t in thresholds])
    frr = np.array([np.mean(genuine < t) for t in thresholds])
    return far, frr


def eer_point(genuine, strangers):
    t = np.unique(np.concatenate([genuine, strangers]))
    far, frr = far_frr(genuine, strangers, t)
    i = int(np.argmin(np.abs(far - frr)))
    return (far[i] + frr[i]) / 2, t[i]


def stage_scores(rows):
    """Scores, higher = more similar. DSP: 1 - distance (wrong nearest person = worst score)."""
    members = [r for r in rows if r["person"] is not None]
    strangers = [r for r in rows if r["person"] is None]
    g_dsp = np.array([1 - r["dist"] if r["label"] == r["person"] else 0.0 for r in members])
    s_dsp = np.array([1 - r["dist"] for r in strangers])
    g_deep = np.array([r["sim"] for r in members])
    s_deep = np.array([r["sim"] for r in strangers])
    return g_dsp, s_dsp, g_deep, s_deep


# %% Section 4: Charts of the DSP pipeline
def chart_pipeline():
    """One face through every DSP step."""
    face = lc.face_from_image(cv2.imread(tm.person_images("u1")[0], cv2.IMREAD_GRAYSCALE),
                              lc.load_detector())             # an ORL face (public dataset)
    small = cv2.resize(face, (lc.IMG_W, lc.IMG_H), interpolation=cv2.INTER_AREA)
    homo = lc.homomorphic_filter(small)
    eq = cv2.equalizeHist(homo)
    img = eq.astype(np.float32) / 255.0
    padded = cv2.copyMakeBorder(img, lc.KR, lc.KR, lc.KR, lc.KR, cv2.BORDER_REFLECT_101)
    F = np.fft.fft2(padded, s=(lc.FFT_H, lc.FFT_W))
    def gabor(k):
        r = np.abs(np.fft.ifft2(F * lc.GABOR_FFT[k]))
        r = r[2 * lc.KR:2 * lc.KR + lc.IMG_H, 2 * lc.KR:2 * lc.KR + lc.IMG_W]
        return r / r.max()                                     # brightest response = white
    steps = [("1. face crop", face), ("2. 92 x 112", small), ("3. homomorphic", homo),
             ("4. equalized", eq), ("5. Gabor 0°", gabor(16)), ("6. Gabor 90°", gabor(20))]
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.9))
    for ax, (title, im) in zip(axes, steps):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10, loc="center")
        ax.axis("off")
    save(fig, "01_pipeline.png", "The DSP pipeline on one face",
         "The homomorphic filter removes slow light changes (shadows) and keeps the details, "
         "histogram equalization spreads the gray levels, and the Gabor filters (computed with the "
         "FFT) answer where the face has edges at each angle. Step 5 reacts to vertical edges "
         "(nose sides), step 6 to horizontal ones (eyes, mouth).")


def chart_gabor_bank():
    fig, axes = plt.subplots(5, 8, figsize=(8, 5.2))
    k = 0
    for i, lam in enumerate([4, 5.66, 8, 11.3, 16]):
        for j in range(8):
            kernel = np.real(np.fft.ifft2(lc.GABOR_FFT[k]))[:lc.KSIZE, :lc.KSIZE]
            axes[i, j].imshow(kernel, cmap="gray")
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(f"{j * 22.5:g}°", fontsize=9, loc="center")
            k += 1
        axes[i, 0].text(-8, lc.KR, f"λ={lam:g}", ha="right", va="center", fontsize=9, color=INK_LIGHT)
    save(fig, "02_gabor_bank.png", "The 40 Gabor filters (5 sizes x 8 angles)",
         "Each row is one wavelength λ (small = fine details, big = coarse shapes), each column one "
         "angle. Together they describe the face at every scale and direction, like the cells of "
         "the visual cortex. This gives 6,720 numbers per face.")


def chart_pca(model):
    var = np.cumsum(model["pca"].explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(1, len(var) + 1), 100 * var, color=BLUE, linewidth=2)
    n90 = int(np.searchsorted(var, 0.90)) + 1 if var[-1] >= 0.90 else None
    if n90:
        ax.scatter([n90], [90], s=50, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{n90} components = 90%", (n90, 90), xytext=(12, -18),
                    textcoords="offset points", color=INK)
    ax.set_xlabel("number of PCA components")
    ax.set_ylabel("variance kept (%)")
    ax.set_ylim(0, 100)
    save(fig, "03_pca_variance.png", "PCA: how much information the components keep",
         f"The {len(var)} PCA components keep {pct(var[-1])} of the variance of the 6,720 Gabor "
         f"features. " + (f"The first {n90} already keep 90%. " if n90 else "") +
         "The rest is mostly noise, so dropping it makes the model faster and LDA possible.")


def chart_lda(model):
    """The LDA space: every point is one training photo (with augmentation)."""
    people = ["u1", "u2", "u3"]                                  # 3 ORL people (public dataset)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for p, color in zip(people, [BLUE, ORANGE, AQUA]):          # 3 people at most: colors stay clear
        pts = model["gallery"][model["labels"] == p]
        ax.scatter(pts[:, 0], pts[:, 1], s=28, color=color, edgecolor="white", linewidth=0.8,
                   label=f"ORL person {p[1:]}")
    others = model["gallery"][~np.isin(model["labels"], people)]
    ax.scatter(others[:, 0], others[:, 1], s=8, color="#c8c8c8", zorder=0, label="everyone else")
    ax.set_xlabel("LDA direction 1")
    ax.set_ylabel("LDA direction 2")
    ax.legend(loc="best")
    save(fig, "04_lda_space.png", "LDA space: photos of the same person stay together",
         "Every point is a training photo (with mirror, tilt, shift and light changes) shown on the "
         "first two LDA directions. LDA chooses directions where different people are far apart "
         "and photos of one person are close, which is why a nearest-neighbour search works. "
         "Only 2 of the many directions are drawn, so some groups still overlap here.")


# %% Section 5: Charts of the results
def chart_scores(rows):
    g_dsp, s_dsp, g_deep, s_deep = stage_scores(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, g, s, lines, title in [
            (axes[0], 1 - g_dsp, 1 - s_dsp, [(lc.THRESHOLD, "threshold")], "Stage 1: DSP distance (lower = closer)"),
            (axes[1], g_deep, s_deep, [(lc.DEEP_MIN, "confirm"), (lc.DEEP_RESCUE, "alone")],
             "Stage 2: SFace similarity (higher = closer)")]:
        bins = np.linspace(min(g.min(), s.min()), max(g.max(), s.max()), 30)
        ax.hist(g, bins=bins, color=BLUE, alpha=0.85, label="registered person", edgecolor="white")
        ax.hist(s, bins=bins, color=ORANGE, alpha=0.85, label="stranger", edgecolor="white")
        top = ax.get_ylim()[1]
        for x, name in lines:
            ax.axvline(x, color=INK, linewidth=1.2, linestyle="--")
            ax.text(x, top * 0.55, f" {name} {x:g} ", color=INK, rotation=90, va="center",
                    ha="right", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("photos")
        ax.legend(loc="upper right" if ax is axes[0] else "upper left")
    save(fig, "05_score_distributions.png", "How far apart are members and strangers?",
         f"Left: the DSP distance. Members (blue) are mostly below the threshold {lc.THRESHOLD}, but "
         f"{pct(np.mean(1 - g_dsp >= lc.THRESHOLD))} of them are above it (rejected), and the closest "
         f"stranger had {1 - s_dsp.max():.2f}. Right: the SFace similarity. The lowest member had "
         f"{g_deep.min():.2f} and the highest stranger {s_deep.max():.2f}, so there is a gap between "
         "the two colors: this is why the second stage removes almost all the errors.")


def chart_roc(rows):
    g_dsp, s_dsp, g_deep, s_deep = stage_scores(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for g, s, color, name in [(g_dsp, s_dsp, BLUE, "DSP"), (g_deep, s_deep, ORANGE, "SFace")]:
        t = np.concatenate([[np.inf], np.unique(np.concatenate([g, s]))[::-1], [-np.inf]])
        far, frr = far_frr(g, s, t)                         # strict to loose: both go up
        e, _ = eer_point(g, s)
        ax.plot(100 * far, 100 * (1 - frr), color=color, linewidth=2, label=f"{name} (EER {pct(e)})")
    ax.set_xlabel("FAR: strangers let in (%)")
    ax.set_ylabel("TAR: members accepted (%)")
    ax.set_xlim(-1, 30)
    ax.set_ylim(60, 101)
    ax.legend(loc="lower right")
    e1, e2 = eer_point(g_dsp, s_dsp)[0], eer_point(g_deep, s_deep)[0]
    save(fig, "06_roc.png", "ROC curve of each stage alone",
         f"Each curve tries every threshold. Up and to the left is better. The EER (where the "
         f"error on members equals the error on strangers) is {pct(e1)} for the DSP model and "
         f"{pct(e2)} for SFace on this data. With only {len(s_dsp)} stranger photos, a FAR smaller "
         f"than about {pct(1 / len(s_dsp))} cannot be measured here.")


def chart_far_frr(rows):
    g_dsp, s_dsp, _, _ = stage_scores(rows)
    d = np.linspace(0.0, 0.6, 121)                          # distance thresholds
    far, frr = far_frr(g_dsp, s_dsp, 1 - d)
    e, t = eer_point(g_dsp, s_dsp)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(d, 100 * far, color=ORANGE, linewidth=2, label="FAR (strangers let in)")
    ax.plot(d, 100 * frr, color=BLUE, linewidth=2, label="FRR (members rejected)")
    ax.axvline(lc.THRESHOLD, color=INK, linewidth=1.2, linestyle="--")
    ax.text(lc.THRESHOLD, 95, f" our threshold {lc.THRESHOLD}", color=INK, va="top", fontsize=9)
    ax.scatter([1 - t], [100 * e], s=50, color=INK, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"EER {pct(e)}", (1 - t, 100 * e), xytext=(10, 8), textcoords="offset points")
    ax.set_xlabel("DSP distance threshold")
    ax.set_ylabel("error (%)")
    ax.legend(loc="upper center")
    i = int(np.argmin(np.abs(d - lc.THRESHOLD)))
    save(fig, "07_far_frr.png", "Choosing the DSP threshold: FAR against FRR",
         f"A bigger threshold lets more people in: FRR goes down and FAR goes up. At our threshold "
         f"{lc.THRESHOLD}, FAR = {pct(far[i])} and FRR = {pct(frr[i])}. We chose a strict value "
         f"(no stranger in) and let the second stage pick up the members the DSP misses.")


def chart_groups(rows):
    groups = ["ORL", "glasses on / off", "camera, head turned"]
    groups = [g for g in groups if any(r["group"] == g for r in rows)]
    dsp = [np.mean([r["dsp"] == r["person"] for r in rows if r["group"] == g]) for g in groups]
    both = [np.mean([r["final"] == r["person"] for r in rows if r["group"] == g]) for g in groups]
    x, w = np.arange(len(groups)), 0.36
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    for xs, vals, color, name in [(x - w / 2 - 0.01, dsp, BLUE, "DSP alone"),
                                  (x + w / 2 + 0.01, both, ORANGE, "two stages")]:
        bars = ax.bar(xs, [100 * v for v in vals], w, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, 100 * v + 1, f"{100 * v:.0f}%", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, [f"{g}\n({sum(r['group'] == g for r in rows)} photos)" for g in groups])
    ax.set_ylabel("right person accepted (%)")
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    k = groups.index("glasses on / off") if "glasses on / off" in groups else 0
    save(fig, "08_groups.png", "Right person accepted, by kind of photo",
         f"The hardest case for the DSP model is glasses: people registered without glasses and "
         f"tested with them (or the other way). The DSP model alone accepts {pct(dsp[k])} of these, "
         f"the two stages {pct(both[k])}. The DSP features describe the picture (edges, light), "
         "so glasses change them a lot. SFace was trained on millions of faces to ignore that.")


def chart_metrics(rows):
    m1, m2 = metrics(rows, "dsp"), metrics(rows, "final")
    names = list(m1)
    x, w = np.arange(len(names)), 0.36
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for xs, m, color, label in [(x - w / 2 - 0.01, m1, BLUE, "DSP alone"),
                                (x + w / 2 + 0.01, m2, ORANGE, "two stages")]:
        bars = ax.bar(xs, [100 * m[n] for n in names], w, color=color, label=label)
        for b, n in zip(bars, names):
            ax.text(b.get_x() + b.get_width() / 2, 100 * m[n] + 1, f"{100 * m[n]:.1f}",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylabel("%")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "09_metrics.png", "All the metrics, before and after the second stage",
         f"Higher is better for the first four, lower for FAR, FRR and wrong person. F1 goes from "
         f"{pct(m1['F1'])} to {pct(m2['F1'])} and FRR from {pct(m1['FRR'])} to {pct(m2['FRR'])}, "
         f"while FAR stays {pct(m2['FAR'])} and nobody is taken for someone else "
         f"({pct(m2['Wrong person'])}).")
    return m1, m2


def chart_speed(model, det):
    """Time of each step on one camera-size frame (median of 20 runs)."""
    frame = cv2.resize(cv2.imread(tm.image_files(os.path.join(tm.TEST_IMAGES, "real"))[0]), (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    yunet, deep, spoof = lc.load_yunet(), lc.load_deep(), lc.load_anti_spoof()
    times = {"find face + DSP": [], "deep check (SFace)": [], "anti-spoofing": []}
    for _ in range(20):
        t = time.time()
        boxes = lc.detect_faces(gray, det)
        for box in boxes:
            lc.recognize(model, lc.crop_face(gray, box))
        times["find face + DSP"].append(time.time() - t)
        t = time.time()
        lc.deep_check_faces(gray, boxes, yunet, deep, model)
        times["deep check (SFace)"].append(time.time() - t)
        t = time.time()
        lc.spoof_check(frame, spoof)
        times["anti-spoofing"].append(time.time() - t)
    ms = {k: 1000 * np.median(v) for k, v in times.items()}
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bars = ax.barh(list(ms)[::-1], list(ms.values())[::-1], color=BLUE, height=0.5)
    for b, v in zip(bars, list(ms.values())[::-1]):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.0f} ms", va="center", fontsize=9)
    ax.set_xlabel("milliseconds per frame (640 x 480)")
    ax.grid(axis="y", visible=False)
    total = sum(ms.values())
    save(fig, "10_speed.png", "Speed of each step",
         f"All steps together take about {total:.0f} ms, so about {1000 / total:.0f} recognitions per "
         "second. They run in their own thread, so the camera window itself does not slow down. "
         "Times depend on the computer: run this on your Mac to get yours.")
    return ms


def chart_sunglasses(folders):
    yunet = lc.load_yunet()
    ratios = {"no glasses / glasses for sight": [], "dark sunglasses (drawn)": []}
    for p in folders:
        for f in tm.real_photos(p):
            if p == "yale03" and f.endswith("/glasses.png"):     # real sunglasses: shown apart
                continue
            big, row = tm.face_row(cv2.imread(f, cv2.IMREAD_GRAYSCALE), yunet)
            if row is not None:
                ratios["no glasses / glasses for sight"].append(lc.eye_darkness(big, row))
        for f in tm.real_photos(p)[-2:]:
            big, row = tm.face_row(cv2.imread(f, cv2.IMREAD_GRAYSCALE), yunet)
            if row is None:
                continue
            big2, row2 = tm.face_row(tm.add_sunglasses(big, row), yunet)
            if row2 is not None:
                ratios["dark sunglasses (drawn)"].append(lc.eye_darkness(big2, row2))
    real_sun = None
    f = os.path.join(tm.YALE_DIR, "yale03", "glasses.png")
    if os.path.exists(f):
        big, row = tm.face_row(cv2.imread(f, cv2.IMREAD_GRAYSCALE), yunet)
        real_sun = None if row is None else lc.eye_darkness(big, row)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.linspace(0, 1.6, 41)
    for (name, vals), color in zip(ratios.items(), [BLUE, ORANGE]):
        ax.hist(np.clip(vals, 0, 1.6), bins=bins, color=color, alpha=0.85, edgecolor="white", label=name)
    ax.axvline(lc.SUNGLASSES_RATIO, color=INK, linewidth=1.2, linestyle="--")
    ax.text(lc.SUNGLASSES_RATIO, ax.get_ylim()[1] * 0.95, f" limit {lc.SUNGLASSES_RATIO}", color=INK,
            va="top", fontsize=9)
    if real_sun is not None:
        ax.scatter([real_sun], [ax.get_ylim()[1] * 0.08], marker="v", s=80, color=AQUA,
                   edgecolor="white", linewidth=1.5, zorder=3, label="real sunglasses (Yale)")
    ax.set_xlabel("eye brightness / cheek brightness")
    ax.set_ylabel("photos")
    ax.legend(loc="upper right")
    normal, sun = np.array(ratios["no glasses / glasses for sight"]), np.array(ratios["dark sunglasses (drawn)"])
    save(fig, "11_sunglasses.png", "Sunglasses: eyes against cheeks",
         f"Open eyes (with or without glasses for sight) are about as bright as the cheeks; dark "
         f"sunglasses make them much darker. Below the limit {lc.SUNGLASSES_RATIO} nobody signs in. "
         f"Photos without sunglasses called sunglasses: {pct(np.mean(normal < lc.SUNGLASSES_RATIO))} "
         f"(Yale photos with a strong light from above). Drawn sunglasses found: "
         f"{pct(np.mean(sun < lc.SUNGLASSES_RATIO))}. Light tinted sunglasses, where the eyes still "
         "show, can pass.")


# %% Section 6: The HTML report
def write_report(rows, m1, m2, ms):
    members = sum(r["person"] is not None for r in rows)
    strangers = len(rows) - members
    tiles = "".join(f'<div class="tile"><div class="label">{n}</div><div class="value">{pct(m2[n])}</div>'
                    f'<div class="sub">DSP alone {pct(m1[n])}</div></div>'
                    for n in ["Accuracy", "F1", "FAR", "FRR"])
    table = "".join(f"<tr><td>{n}</td><td>{pct(m1[n])}</td><td>{pct(m2[n])}</td></tr>" for n in m1)
    figures = "".join(f'<section><h2>{html.escape(t)}</h2><img src="{f}" alt="{html.escape(t)}">'
                      f"<p>{html.escape(x)}</p></section>" for f, t, x in FIGURES)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Face recognition: results and analysis</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", sans-serif; color: #191919; background: #fafafa;
         max-width: 980px; margin: 0 auto; padding: 32px 20px 60px; line-height: 1.55; }}
  h1 {{ font-size: 26px; margin-bottom: 4px; }} h2 {{ font-size: 18px; margin: 0 0 10px; }}
  .lead {{ color: #666; margin-top: 0; }}
  .tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 24px 0; }}
  .tile, section {{ background: #fff; border: 1px solid #e6e6e6; border-radius: 10px; padding: 16px; }}
  .label {{ color: #666; font-size: 13px; }} .value {{ font-size: 28px; font-weight: 700; }}
  .sub {{ color: #666; font-size: 12px; }}
  section {{ margin: 16px 0; }} img {{ width: 100%; height: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #eee; }}
  @media (max-width: 700px) {{ .tiles {{ grid-template-columns: repeat(2, 1fr); }} }}
</style></head><body>
<h1>Face recognition: results and analysis</h1>
<p class="lead">Stage 1: DSP model (homomorphic filter, Gabor bank with the FFT, PCA + LDA).
Stage 2: SFace deep check. Tested on {members} photos of registered people and {strangers}
photos of strangers that the model never saw. One frame per photo (the website votes over 6).
All steps together: about {sum(ms.values()):.0f} ms per camera frame on this computer.</p>
<div class="tiles">{tiles}</div>
<section><h2>All metrics</h2><table><tr><th>metric</th><th>DSP alone</th><th>two stages</th></tr>{table}</table></section>
{figures}
<section><h2>Limits of this test</h2><p>The test set is small ({strangers} stranger photos), so
FAR = 0% means none of these strangers got in, not that no stranger ever will. The SFace limits
(0.55, 0.65) and the sunglasses limit (0.40) were chosen by looking at the same kind of photos.
ORL and Yale photos are small and gray; the real test is the camera. The sunglasses
photos are drawn by code except one.</p></section>
</body></html>"""
    with open(os.path.join(OUT_DIR, "report.html"), "w", encoding="utf-8") as f:
        f.write(page)


# %% Section 7: Run everything
if __name__ == "__main__":
    if lc.load_deep() is None:
        raise SystemExit("face_recognition_sface_2021dec.onnx is missing: put it next to live_camera.py.")
    os.makedirs(OUT_DIR, exist_ok=True)
    start = time.time()
    det = lc.load_detector()
    model, folders, rows = collect(det)
    print("Drawing the charts...")
    chart_pipeline()
    chart_gabor_bank()
    chart_pca(model)
    chart_lda(model)
    chart_scores(rows)
    chart_roc(rows)
    chart_far_frr(rows)
    chart_groups(rows)
    m1, m2 = chart_metrics(rows)
    ms = chart_speed(model, det)
    chart_sunglasses(folders)
    write_report(rows, m1, m2, ms)
    print(f"Done in {time.time() - start:.0f} s. Open results/report.html")
