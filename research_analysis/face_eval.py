"""
Model 2: the face check at the door (project_DSP): the DSP model alone against the DSP model
confirmed by SFace (the two stages the exam uses).

Uses the public ORL and Yale faces only, so anyone with the repository gets the same numbers.
The protocol is the one of project_DSP/test_model.py, Test 6, without the camera-app people
(their photos are private):
    ORL: 36 people registered with their first 6 photos, tested on the other 4; 4 people never
         registered (strangers, all 10 photos each).
    Yale: 13 people registered without their glasses / no-glasses photos, tested on those two;
         2 people never registered.

    python3 face_eval.py run        main protocol, one row per test image (results/cache)
    python3 face_eval.py robust     the same test images changed (light, blur, noise, JPEG, turn)
    python3 face_eval.py cv         5 more random ORL splits (6 photos in, 4 out) for stability
    python3 face_eval.py analyze    tables and figures
    python3 face_eval.py all
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

import common as C

sys.path.insert(0, C.DSP)
import live_camera as lc          # noqa: E402
import test_model as T            # noqa: E402  (its tests only run when it is the main script)

NO = (None, "unsure", "sunglasses")          # answers that let nobody in
CHANGES = ["original", "darker -40%", "brighter +40%", "blur 5px", "noise sd 10", "JPEG q20", "turned 10 deg"]


def protocol(seed=None):
    """folders to register and the test list [(group, person or None, path)]."""
    rng = np.random.default_rng(seed) if seed is not None else None
    folders, tests = {}, []
    for p in T.ORL_PEOPLE:
        imgs = T.person_images(p)
        if p in T.STRANGERS:
            tests += [("ORL stranger", None, f) for f in imgs]
            continue
        if rng is not None:
            imgs = list(rng.permutation(imgs))
        folders[p] = imgs[:T.TRAIN_PER_PERSON]
        tests += [("ORL unseen photos", p, f) for f in imgs[T.TRAIN_PER_PERSON:]]
    if seed is not None:                       # cross-validation: ORL only
        return folders, tests
    for p in T.YALE_PEOPLE:
        imgs = T.person_images(p)
        if p in T.STRANGERS:
            tests += [("Yale stranger", None, f) for f in imgs]
            continue
        glasses = [f for f in imgs if os.path.basename(f) in ("glasses.png", "noglasses.png")]
        folders[p] = [f for f in imgs if f not in glasses]
        if p == "yale03":                      # his "glasses" are dark sunglasses
            glasses = [f for f in glasses if not f.endswith("/glasses.png")]
        tests += [("Yale glasses on/off", p, f) for f in glasses]
    return folders, tests


def answer(model, det, yunet, deep, gray, person):
    t0 = time.perf_counter()
    face = lc.face_from_image(gray, det)
    label, dist, margin = lc.recognize(model, face)
    t1 = time.perf_counter()
    d, vec = T.deep_result(gray, yunet, deep, model)
    t2 = time.perf_counter()
    dsp = label if lc.accept(label, dist, margin, lc.THRESHOLD) else None
    both = lc.decide(label, dist, margin, d, lc.THRESHOLD)
    own = -1.0
    if vec is not None and person is not None:
        own = float((model["deep"]["vecs"][model["deep"]["people"][model["deep"]["index"]] == person] @ vec).max())
    return {"dsp_label": str(label), "dsp_dist": float(dist), "dsp_margin": float(margin),
            "dsp_answer": dsp, "two_stage_answer": both,
            "sface_top": None if d is None else str(d.get("label", d.get("person"))),
            "sface_sim": None if d is None else float(d["sim"]), "sface_own_sim": own,
            "ms_dsp": (t1 - t0) * 1000, "ms_sface": (t2 - t1) * 1000}


def stage_run():
    det, yunet, deep = lc.load_detector(), lc.load_yunet(), lc.load_deep()
    folders, tests = protocol()
    t = time.time()
    model = T.train_on(folders)
    train_s = time.time() - t
    rows = []
    for group, p, f in tests:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        rows.append({"group": group, "person": p, "path": os.path.relpath(f, C.DSP), **answer(model, det, yunet, deep, gray, p)})
    # the same model on its own training photos (generalisation gap)
    train_rows = []
    for p, files in folders.items():
        for f in files:
            gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            train_rows.append({"person": p, **answer(model, det, yunet, deep, gray, p)})
    import pickle
    C.save_json(os.path.join(C.CACHE, "face_rows.json"),
                {"rows": rows, "train_rows": train_rows, "train_seconds": train_s,
                 "registered": len(folders), "model_bytes": len(pickle.dumps(model)),
                 "pca_components": int(getattr(model.get("pca"), "n_components_", 0) or 0),
                 "lda_components": int(getattr(model.get("lda"), "scalings_", np.zeros((0, 0))).shape[1]
                                       if model.get("lda") is not None else 0),
                 "gallery_vectors": int(len(model.get("labels", [])))})
    print(f"face run: {len(rows)} test images, {len(train_rows)} training images, training {train_s:.0f} s")


def change(gray, kind):
    if kind == "darker -40%":
        return np.clip(gray * 0.6, 0, 255).astype(np.uint8)
    if kind == "brighter +40%":
        return np.clip(gray * 1.4, 0, 255).astype(np.uint8)
    if kind == "blur 5px":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if kind == "noise sd 10":
        rng = np.random.default_rng(int(gray.sum()) % 2**32)
        return np.clip(gray + rng.normal(0, 10, gray.shape), 0, 255).astype(np.uint8)
    if kind == "JPEG q20":
        return cv2.imdecode(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], cv2.IMREAD_GRAYSCALE)
    if kind == "turned 10 deg":
        h, w = gray.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 10, 1.0)
        return cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return gray


def stage_robust():
    det, yunet, deep = lc.load_detector(), lc.load_yunet(), lc.load_deep()
    folders, tests = protocol()
    model = T.train_on(folders)
    out = {}
    for kind in CHANGES:
        rows = []
        for group, p, f in tests:
            gray = change(cv2.imread(f, cv2.IMREAD_GRAYSCALE), kind)
            a = answer(model, det, yunet, deep, gray, p)
            rows.append({"person": p, "dsp_answer": a["dsp_answer"], "two_stage_answer": a["two_stage_answer"]})
        out[kind] = rows
        print("robust:", kind)
    C.save_json(os.path.join(C.CACHE, "face_robust.json"), out)


def stage_cv(splits=5):
    det, yunet, deep = lc.load_detector(), lc.load_yunet(), lc.load_deep()
    out = []
    for seed in range(1, splits + 1):
        folders, tests = protocol(seed)
        model = T.train_on(folders)
        rows = []
        for group, p, f in tests:
            gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            a = answer(model, det, yunet, deep, gray, p)
            rows.append({"person": p, "dsp_answer": a["dsp_answer"], "two_stage_answer": a["two_stage_answer"],
                         "dsp_label": a["dsp_label"], "sface_top": a["sface_top"]})
        out.append(rows)
        print("cv split", seed)
    C.save_json(os.path.join(C.CACHE, "face_cv.json"), out)


# ---------------------------------------------------------------- analysis

def decision_metrics(rows, key):
    g = [r for r in rows if r["person"] is not None]
    s = [r for r in rows if r["person"] is None]
    tp = sum(r[key] == r["person"] for r in g)
    wrong = sum(r[key] not in NO and r[key] != r["person"] for r in g)
    fn = len(g) - tp - wrong
    fps = sum(r[key] not in NO for r in s)
    tn = len(s) - fps
    # binary view: should be let in (registered) vs should be kept out (stranger);
    # "let in" counts only when it is the right person, a wrong person counts as a false accept
    y = np.array([1] * len(g) + [0] * len(s))
    pred = np.array([r[key] == r["person"] for r in g] + [r[key] not in NO for r in s])
    from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
    prec = tp / max(tp + wrong + fps, 1)
    rec = tp / len(g)
    spec = tn / max(len(s), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    npv = tn / max(tn + fn, 1)
    f1n = 2 * npv * spec / max(npv + spec, 1e-9)
    return {"registered_tests": len(g), "stranger_tests": len(s), "right_person_in": tp, "wrong_person_in": wrong,
            "member_rejected": fn, "stranger_in": fps, "stranger_out": tn,
            "accuracy": (tp + tn) / len(rows), "precision_PPV": prec, "recall_TAR": rec,
            "specificity_stranger_rejection": spec, "NPV": npv, "F1": f1, "macro_F1": (f1 + f1n) / 2,
            "weighted_F1": (f1 * len(g) + f1n * len(s)) / len(rows), "balanced_accuracy": (rec + spec) / 2,
            "FAR": fps / max(len(s), 1), "FRR": 1 - rec, "wrong_person_rate": wrong / len(g),
            "MCC": float(matthews_corrcoef(y, pred)), "cohen_kappa": float(cohen_kappa_score(y, pred))}


def stage_analyze():
    from sklearn.metrics import roc_auc_score, roc_curve
    plt = C.style()
    data = C.load_json(os.path.join(C.CACHE, "face_rows.json"), None)
    if not data:
        print("run 'run' first")
        return
    rows, train_rows = data["rows"], data["train_rows"]
    out = {"train_seconds": data["train_seconds"], "registered_people": data["registered"],
           "model_bytes": data["model_bytes"], "gallery_vectors": data["gallery_vectors"]}

    # ---- dataset
    ds = []
    for name, folder, people in [("ORL", T.ORL_DIR, T.ORL_PEOPLE), ("Yale", T.YALE_DIR, T.YALE_PEOPLE)]:
        sizes, bright, n = set(), [], 0
        for p in people:
            for f in T.person_images(p):
                g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
                sizes.add(g.shape[::-1]); bright.append(g.mean()); n += 1
        ds.append({"dataset": name, "people": len(people), "images": n, "images_per_person": n / len(people),
                   "image_sizes": " ".join(f"{w}x{h}" for w, h in sorted(sizes)),
                   "brightness_mean": float(np.mean(bright)), "brightness_std": float(np.std(bright)),
                   "strangers_never_registered": sum(p in T.STRANGERS for p in people)})
    C.write_csv("face_dataset.csv", ds)
    # leakage: no test file is a training file, and no near-duplicate across them
    folders, tests = protocol()
    train_files = {f for v in folders.values() for f in v}
    test_files = [f for _, _, f in tests]
    out["test_files_also_in_training"] = sum(f in train_files for f in test_files)
    sys.path.insert(0, os.path.dirname(__file__))
    from phone_eval import dhash
    th = np.array([dhash(f) for f in train_files], dtype=np.uint64)
    near = []
    for f in test_files:
        x = np.bitwise_xor(th, np.uint64(dhash(f)))
        near.append(min(bin(int(v)).count("1") for v in x))
    out["test_near_duplicate_le3bits"] = int(np.sum(np.array(near) <= 3))
    out["test_images"] = len(test_files)
    out["train_images"] = len(train_files)

    # ---- metrics
    m_dsp, m_two = decision_metrics(rows, "dsp_answer"), decision_metrics(rows, "two_stage_answer")
    C.write_csv("face_metrics.csv", [{"metric": k, "DSP_alone": m_dsp[k], "two_stages": m_two[k]} for k in m_dsp])
    m_dsp_tr, m_two_tr = decision_metrics(train_rows, "dsp_answer"), decision_metrics(train_rows, "two_stage_answer")
    C.write_csv("face_train_vs_test.csv", [
        {"stage": "DSP alone", "recall_TAR_train": m_dsp_tr["recall_TAR"], "recall_TAR_test": m_dsp["recall_TAR"]},
        {"stage": "two stages", "recall_TAR_train": m_two_tr["recall_TAR"], "recall_TAR_test": m_two["recall_TAR"]}])
    groups = sorted({r["group"] for r in rows if r["person"] is not None})
    C.write_csv("face_by_group.csv", [{"group": gname, "images": sum(r["group"] == gname for r in rows),
                                       "DSP_alone": np.mean([r["dsp_answer"] == r["person"] for r in rows if r["group"] == gname]),
                                       "two_stages": np.mean([r["two_stage_answer"] == r["person"] for r in rows if r["group"] == gname])}
                                      for gname in groups])
    # closed-set identification (no threshold), registered images only
    g = [r for r in rows if r["person"] is not None]
    out["rank1_DSP"] = float(np.mean([r["dsp_label"] == r["person"] for r in g]))
    out["rank1_SFace"] = float(np.mean([r["sface_top"] == r["person"] for r in g]))

    # ---- verification scores (higher = more similar)
    s_rows = [r for r in rows if r["person"] is None]
    y = np.array([1] * len(g) + [0] * len(s_rows))
    dsp_score = np.array([(-r["dsp_dist"] if r["dsp_label"] == r["person"] else -1.0) for r in g] +
                         [-r["dsp_dist"] for r in s_rows]) + 1
    sf_score = np.array([r["sface_own_sim"] for r in g] + [(-1.0 if r["sface_sim"] is None else r["sface_sim"]) for r in s_rows])
    auc1, auc2, z, p = C.delong(y, dsp_score, sf_score)
    gen = lambda sc: sc[y == 1]; imp = lambda sc: sc[y == 0]
    ver = []
    for name, sc in [("DSP (1 - distance)", dsp_score), ("SFace (similarity)", sf_score)]:
        ver.append({"score": name, "ROC_AUC": roc_auc_score(y, sc), "EER": T.eer(gen(sc), imp(sc)),
                    "TAR_at_FAR_1pct": T.tar_at_far(gen(sc), imp(sc)), "max_stranger_score": float(imp(sc).max()),
                    "min_member_score": float(gen(sc).min())})
    C.write_csv("face_verification.csv", ver)
    out["delong_DSP_vs_SFace"] = {"auc_dsp": auc1, "auc_sface": auc2, "z": z, "p": p}

    # ---- statistics
    correct = lambda key: np.array([r[key] == r["person"] if r["person"] is not None else r[key] in NO for r in rows])
    only_two, only_dsp, pm = C.mcnemar(correct("two_stage_answer"), correct("dsp_answer"))
    out["mcnemar_two_vs_dsp"] = {"only_two_stages_right": only_two, "only_dsp_right": only_dsp, "p": pm}
    persons = np.array([r["person"] or ("stranger:" + r["path"].split("/")[1]) for r in rows])
    ci = []
    for key, name in [("dsp_answer", "DSP alone"), ("two_stage_answer", "two stages")]:
        for metric in ("accuracy", "recall_TAR", "FAR", "F1"):
            f = lambda idx: decision_metrics([rows[i] for i in idx], key)[metric]
            lo, hi = C.bootstrap_ci(f, len(rows), clusters=persons, reps=1000)
            ci.append({"stage": name, "metric": metric, "value": decision_metrics(rows, key)[metric],
                       "ci95_low_person_bootstrap": lo, "ci95_high_person_bootstrap": hi})
        k = decision_metrics(rows, key)
        lo, hi = C.clopper_pearson(k["stranger_in"], k["stranger_tests"])
        ci.append({"stage": name, "metric": "FAR exact (Clopper-Pearson)", "value": k["FAR"],
                   "ci95_low_person_bootstrap": lo, "ci95_high_person_bootstrap": hi})
    C.write_csv("face_confidence_intervals.csv", ci)

    # ---- errors
    errs = []
    for r in rows:
        for key, name in [("dsp_answer", "DSP alone"), ("two_stage_answer", "two stages")]:
            ok = r[key] == r["person"] if r["person"] is not None else r[key] in NO
            if not ok:
                kind = ("stranger let in" if r["person"] is None else
                        "wrong person" if r[key] not in NO else "member rejected")
                errs.append({"stage": name, "type": kind, "group": r["group"], "true": r["person"] or "stranger",
                             "answer": r[key], "dsp_nearest": r["dsp_label"], "dsp_distance": round(r["dsp_dist"], 3),
                             "dsp_margin": round(r["dsp_margin"], 3),
                             "sface_sim": None if r["sface_sim"] is None else round(r["sface_sim"], 3),
                             "image": r["path"]})
    C.write_csv("face_errors.csv", errs)

    # ---- robustness and cross-validation
    rob = C.load_json(os.path.join(C.CACHE, "face_robust.json"), {})
    if rob:
        rr = []
        for kind in CHANGES:
            if kind in rob:
                rr.append({"change": kind, "DSP_alone_accuracy": decision_metrics(rob[kind], "dsp_answer")["accuracy"],
                           "two_stages_accuracy": decision_metrics(rob[kind], "two_stage_answer")["accuracy"],
                           "DSP_alone_TAR": decision_metrics(rob[kind], "dsp_answer")["recall_TAR"],
                           "two_stages_TAR": decision_metrics(rob[kind], "two_stage_answer")["recall_TAR"],
                           "DSP_alone_FAR": decision_metrics(rob[kind], "dsp_answer")["FAR"],
                           "two_stages_FAR": decision_metrics(rob[kind], "two_stage_answer")["FAR"]})
        C.write_csv("face_robustness.csv", rr)
        fig, ax = plt.subplots(figsize=(10, 3.8))
        x = np.arange(len(rr))
        ax.bar(x - 0.2, [r["DSP_alone_TAR"] for r in rr], 0.4, label="DSP alone, members let in (TAR)")
        ax.bar(x + 0.2, [r["two_stages_TAR"] for r in rr], 0.4, label="two stages, members let in (TAR)")
        ax.plot(x - 0.2, [r["DSP_alone_FAR"] for r in rr], "kv", label="DSP alone, strangers let in (FAR)")
        ax.plot(x + 0.2, [r["two_stages_FAR"] for r in rr], "r^", label="two stages, strangers let in (FAR)")
        ax.set_xticks(x, [r["change"] for r in rr], rotation=15); ax.set_ylim(0, 1.05)
        ax.set_title("Face check robustness: test photos changed before the check"); ax.set_ylabel("share")
        ax.legend(fontsize=7)
        C.savefig(fig, "face_05_robustness.png")
    cv = C.load_json(os.path.join(C.CACHE, "face_cv.json"), [])
    if cv:
        accs = [{"split": i + 1, "DSP_alone_accuracy": decision_metrics(r, "dsp_answer")["accuracy"],
                 "two_stages_accuracy": decision_metrics(r, "two_stage_answer")["accuracy"],
                 "DSP_rank1": np.mean([x["dsp_label"] == x["person"] for x in r if x["person"]]),
                 "SFace_rank1": np.mean([x["sface_top"] == x["person"] for x in r if x["person"]])} for i, r in enumerate(cv)]
        C.write_csv("face_cross_validation.csv", accs)
        out["cv"] = {k: [float(np.mean([a[k] for a in accs])), float(np.std([a[k] for a in accs]))]
                     for k in ("DSP_alone_accuracy", "two_stages_accuracy", "DSP_rank1", "SFace_rank1")}

    # ---- figures
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for name, sc in [("DSP (1 - distance)", dsp_score), ("SFace (similarity)", sf_score)]:
        fpr, tpr, _ = roc_curve(y, sc)
        axs[0].plot(fpr, tpr, lw=2, label=f"{name}, AUC {roc_auc_score(y, sc):.3f}")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set_title("Verification ROC (members vs strangers)"); axs[0].set_xlabel("strangers accepted (FAR)")
    axs[0].set_ylabel("members accepted (TAR)"); axs[0].legend(fontsize=8)
    for ax, (name, sc, thr) in zip(axs[1:], [("DSP score (1 - distance)", dsp_score, 1 - lc.THRESHOLD),
                                             ("SFace similarity", sf_score, lc.DEEP_MIN)]):
        ax.hist(gen(sc), bins=30, alpha=0.65, label="registered people (own identity)")
        ax.hist(imp(sc), bins=30, alpha=0.65, label="strangers (best match)")
        ax.axvline(thr, c="k", ls="--", lw=0.8, label="threshold in use")
        ax.set_title(f"{name}: score distribution"); ax.set_xlabel("score"); ax.set_ylabel("test images")
        ax.legend(fontsize=7)
    C.savefig(fig, "face_01_verification.png")

    labels = ["right person in", "wrong person in", "member rejected", "stranger in", "stranger out"]
    keys = ["right_person_in", "wrong_person_in", "member_rejected", "stranger_in", "stranger_out"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [m_dsp[k] for k in keys], 0.4, label="DSP alone")
    ax.bar(x + 0.2, [m_two[k] for k in keys], 0.4, label="two stages")
    for i, k in enumerate(keys):
        ax.text(i - 0.2, m_dsp[k], str(m_dsp[k]), ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, m_two[k], str(m_two[k]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels); ax.set_ylabel("test images"); ax.set_title("Outcome of every test image")
    ax.legend()
    C.savefig(fig, "face_02_outcomes.png")

    met = ["accuracy", "precision_PPV", "recall_TAR", "specificity_stranger_rejection", "F1", "balanced_accuracy", "MCC"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(met))
    ax.bar(x - 0.2, [m_dsp[k] for k in met], 0.4, label="DSP alone")
    ax.bar(x + 0.2, [m_two[k] for k in met], 0.4, label="two stages")
    ax.set_xticks(x, [k.replace("_", " ") for k in met], rotation=15); ax.set_ylim(0, 1.05)
    ax.set_title("Face check metrics on unseen photos"); ax.legend()
    C.savefig(fig, "face_03_metrics.png")

    # error examples: test photo next to the person the DSP model matched
    ex = [e for e in errs if e["stage"] == "two stages"] or [e for e in errs if e["stage"] == "DSP alone"]
    ex = ex[:6]
    if ex:
        fig, axs = plt.subplots(2, len(ex), figsize=(2.3 * len(ex), 5))
        axs = np.array(axs).reshape(2, -1)
        for j, e in enumerate(ex):
            axs[0, j].imshow(cv2.imread(os.path.join(C.DSP, e["image"]), cv2.IMREAD_GRAYSCALE), cmap="gray")
            axs[0, j].set_title(f"{e['stage']}\n{e['type']}\ntrue: {e['true']}", fontsize=7)
            near = T.person_images(e["dsp_nearest"]) if e["dsp_nearest"] not in ("None", "") else []
            if near:
                axs[1, j].imshow(cv2.imread(near[0], cv2.IMREAD_GRAYSCALE), cmap="gray")
            axs[1, j].set_title(f"DSP nearest: {e['dsp_nearest']}\ndist {e['dsp_distance']}", fontsize=7)
            for a in axs[:, j]:
                a.axis("off")
        fig.suptitle("Errors: test photo (top) and the registered person the DSP model found closest (bottom)")
        C.savefig(fig, "face_04_error_examples.png")

    ms_dsp = [r["ms_dsp"] for r in rows]; ms_sf = [r["ms_sface"] for r in rows]
    out["median_ms_dsp"] = float(np.median(ms_dsp)); out["median_ms_sface"] = float(np.median(ms_sf))
    out["metrics_DSP"] = m_dsp; out["metrics_two"] = m_two
    C.save_json(os.path.join(C.TABLES, "face_summary.json"), out)
    print("face analysis written to results/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "robust", "cv", "analyze", "all"])
    a = ap.parse_args()
    if a.stage in ("run", "all"):
        stage_run()
    if a.stage in ("robust", "all"):
        stage_robust()
    if a.stage in ("cv", "all"):
        stage_cv()
    if a.stage in ("analyze", "all"):
        stage_analyze()


if __name__ == "__main__":
    main()
