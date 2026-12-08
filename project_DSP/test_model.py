# ======================================================================
# Test of the whole system after the latest changes
#
#   Test 1  Recognition   (ORL + Yale, people and images the model never saw)
#   Test 2  Look-alikes   (what the margin rule changes)
#   Test 3  Registration  (different poses, one pose, and generated views)
#   Test 4  Anti-spoofing (real faces vs photos / screens)
#   Test 5  Speed         (time per camera frame)
#   Test 6  Two stages    (DSP alone vs DSP + deep check: glasses, camera photos,
#                          strangers, EER, TAR at a fixed FAR)
#   Test 7  Sunglasses    (glasses for sight must pass, dark sunglasses must not)
#   Test 8  Duress signal (a quick double blink: found? and no false alarms?)
#   Test 9  Twins         (worst case: one person registered under two names)
# Every test compares the system BEFORE and AFTER the latest changes, with
# accuracy, precision, recall, F1, FAR, FRR (and APCER, BPCER, ACER for spoofing).
#
# The real model files (live_model.pkl, ORL_faces) are NOT changed:
# every test trains its own model in a temporary folder.
#
# Run from the terminal, inside the project folder (takes about 7 minutes):
#   python3.14 test_model.py
# The results are printed and saved in test_results.txt
# ======================================================================


# %% Section 1: Imports and settings
import csv
import os
import shutil
import tempfile
import time

import cv2
import numpy as np

import live_camera as lc

BASE_DIR = lc.BASE_DIR
ORL_DIR = os.path.join(BASE_DIR, "ORL_faces")
YALE_DIR = os.path.join(BASE_DIR, "Yale_faces")
TEST_IMAGES = os.path.join(BASE_DIR, "test_images")
RESULTS_PATH = os.path.join(BASE_DIR, "test_results.txt")

ORL_PEOPLE = [f"u{i}" for i in range(1, 41)]            # the 40 original ORL people only
YALE_PEOPLE = [f"yale{i:02d}" for i in range(1, 16)]
TRAIN_PER_PERSON = 6                                      # the rest of each person's images = test
STRANGERS = ORL_PEOPLE[-4:] + YALE_PEOPLE[-2:]            # never registered: used as impostors
RNG = np.random.default_rng(0)
LINES = []                                                # everything that is printed, for the file


def report(text=""):
    print(text)
    LINES.append(text)


def recognition_metrics(g, s, use_margin):
    """g: genuine tests (right?, distance, margin), s: strangers (distance, margin).
    Every test image ends in one of these boxes:
      TP  a registered person, accepted as the right person
      FPw a registered person, accepted as a WRONG person
      FN  a registered person, rejected ("Unknown")
      FPs a stranger, accepted as somebody
      TN  a stranger, rejected"""
    acc_g = (g[:, 1] < lc.THRESHOLD) & ((g[:, 2] > lc.MARGIN) | (not use_margin))
    acc_s = (s[:, 0] < lc.THRESHOLD) & ((s[:, 1] > lc.MARGIN) | (not use_margin))
    tp = np.sum(acc_g & (g[:, 0] == 1))
    fpw = np.sum(acc_g & (g[:, 0] == 0))
    fn = np.sum(~acc_g)
    fps, tn = np.sum(acc_s), np.sum(~acc_s)
    precision = tp / max(tp + fpw + fps, 1)                # of all "welcome X", how many were right
    recall = tp / len(g)                                    # of all registered tests, how many got in
    return {"Accuracy (rank-1)": g[:, 0].mean(),            # nearest person is right (no threshold)
            "Accuracy (decision)": (tp + tn) / (len(g) + len(s)),   # right person in, strangers out
            "Precision": precision,
            "Recall (TAR)": recall,
            "F1": 2 * precision * recall / max(precision + recall, 1e-9),
            "FAR (strangers let in)": fps / max(len(s), 1),
            "FRR (members rejected)": (fn + fpw) / len(g),
            "Wrong person accepted": fpw / len(g)}


def print_table(columns):
    """columns: {column name: {metric: value}} -> a table with one row per metric."""
    names = list(columns)
    report(f"{'metric':26s}" + "".join(f"{n:>19s}" for n in names))
    for metric in columns[names[0]]:
        report(f"{metric:26s}" + "".join(f"{columns[n][metric]:>19.1%}" for n in names))


def image_files(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith((".png", ".jpg", ".jpeg", ".pgm")))


def person_images(person):
    folder = os.path.join(YALE_DIR if person.startswith("yale") else ORL_DIR, person)
    return image_files(folder)


def train_on(folders):
    """Train a model on {person: [image paths or images]} in a temporary folder.
    live_camera expects folders called u1, u2, ..., so the people are renamed."""
    tmp = tempfile.mkdtemp()
    ids = {}
    for n, (person, images) in enumerate(folders.items(), start=1):
        os.makedirs(os.path.join(tmp, f"u{n}"))
        ids[f"u{n}"] = person
        for k, img in enumerate(images):
            if isinstance(img, str):
                img = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(os.path.join(tmp, f"u{n}", f"{k}.png"), img)
    lc.DATA_DIR, lc.MODEL_PATH = tmp, os.path.join(tmp, "model.pkl")
    model = lc.train_model()
    model["labels"] = np.array([ids[label] for label in model["labels"]])   # back to real names
    if model.get("deep") is not None:
        model["deep"]["people"] = np.array([ids[p] for p in model["deep"]["people"]])
    shutil.rmtree(tmp)
    return model


# %% Section 2: Test 1, recognition (genuine people and strangers)
def test_recognition(det):
    report("=" * 70)
    report("TEST 1: RECOGNITION (ORL + Yale, images the model never saw)")
    report("=" * 70)
    registered = [p for p in ORL_PEOPLE + YALE_PEOPLE if p not in STRANGERS]
    model = train_on({p: person_images(p)[:TRAIN_PER_PERSON] for p in registered})

    genuine = []                                           # (correct?, distance, margin)
    for p in registered:
        for f in person_images(p)[TRAIN_PER_PERSON:]:
            face = lc.face_from_image(cv2.imread(f, cv2.IMREAD_GRAYSCALE), det)
            label, dist, margin = lc.recognize(model, face)
            genuine.append((label == p, dist, margin))
    strangers = []                                         # (distance, margin)
    for p in STRANGERS:
        for f in person_images(p):
            face = lc.face_from_image(cv2.imread(f, cv2.IMREAD_GRAYSCALE), det)
            _, dist, margin = lc.recognize(model, face)
            strangers.append((dist, margin))
    g, s = np.array(genuine, float), np.array(strangers, float)

    report(f"Registered people: {len(registered)}   test images: {len(g)}")
    report(f"Strangers (never registered): {len(STRANGERS)} people, {len(s)} images")
    report("")
    print_table({"BEFORE (distance)": recognition_metrics(g, s, False),
                 "AFTER (+ margin)": recognition_metrics(g, s, True)})
    report("(one frame. The website votes over 6 frames, which helps even more.)")
    return model, g, s


# %% Section 3: Test 2, look-alikes (what the margin does)
def test_lookalikes(g, s):
    report("")
    report("=" * 70)
    report("TEST 2: LOOK-ALIKES (margin = next person's distance - best distance)")
    report("=" * 70)
    right = g[g[:, 0] == 1, 2]
    report(f"Margin when the answer is right : min {right.min():.3f}   "
           f"5% of cases below {np.percentile(right, 5):.3f}   median {np.median(right):.3f}")
    report(f"Margin for strangers (nearest two people look alike to them): "
           f"median {np.median(s[:, 1]):.3f}")
    for m in [lc.MARGIN, lc.LOOKALIKE_MARGIN]:
        report(f"  margin > {m:.2f}: right answers kept {np.mean(right > m):.1%}")
    report("A small margin means the face is close to two people at the same time.")
    report("Then the website says 'Not sure' instead of guessing.")


# %% Section 4: Test 3, registration before / after (5 photos of one pose, generated views)
def five_same_pose(img):
    """5 photos of the same pose: tiny shifts, light and noise, like 5 camera frames."""
    out = []
    for _ in range(5):
        M = np.float32([[1, 0, RNG.uniform(-3, 3)], [0, 1, RNG.uniform(-3, 3)]])
        j = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        j = j.astype(np.float32) * RNG.uniform(0.95, 1.05) + RNG.normal(0, 2, j.shape)
        out.append(np.clip(j, 0, 255).astype(np.uint8))
    return out


def test_registration(det):
    report("")
    report("=" * 70)
    report("TEST 3: REGISTRATION (different poses / one pose, with / without generated views)")
    report("=" * 70)
    up = lambda f: cv2.resize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), None, fx=3, fy=3,
                              interpolation=cv2.INTER_CUBIC)
    modes = ["BEFORE: poses", "NOW: poses + gen", "one pose", "one pose + gen"]
    results = {m: [] for m in modes}
    for group in [ORL_PEOPLE[28:32], ORL_PEOPLE[32:36], ORL_PEOPLE[36:40]]:
        for mode in modes:
            folders = {p: person_images(p) for p in ORL_PEOPLE if p not in group}
            for p in group:
                if "poses" in mode:                                     # photos 1-5: different poses
                    photos = [up(f) for f in person_images(p)[:5]]
                else:                                                  # photo 1 only, 5 times
                    photos = five_same_pose(up(person_images(p)[0]))
                if mode.endswith("gen"):
                    photos += lc.generate_views(photos)
                folders[p] = photos
            model = train_on(folders)
            for p in group:
                for f in person_images(p)[5:]:                         # photos 6-10, never seen
                    label, dist, margin = lc.recognize(model, lc.face_from_image(up(f), det))
                    results[mode].append((label == p, dist, margin))
    report("12 people, registered with 5 photos in different poses (like the website's")
    report("15-photo registration: normal, smile, turn) or 5 photos of ONE pose,")
    report("without / with the generated views. Test: their 5 other photos.")
    report("NOW = what the website does now (different poses + generated views).")
    empty = np.zeros((0, 2))                                   # no strangers in this test
    table = {}
    for mode, r in results.items():
        m = recognition_metrics(np.array(r, float), empty, True)
        table[mode] = {k: m[k] for k in ["Accuracy (rank-1)", "Precision", "Recall (TAR)", "F1",
                                         "FRR (members rejected)"]}
    print_table(table)
    return results


# %% Section 5: Test 4, anti-spoofing (real faces vs photos and screens)
def fake_screen(img):
    """A face shown on a phone and filmed again: moire lines, blue tint, brighter, a bit blurred."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    angle, period = RNG.uniform(0, np.pi), RNG.uniform(3, 7)
    moire = np.sin(2 * np.pi * (xx * np.cos(angle) + yy * np.sin(angle)) / period)
    out = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    out = out * (1 + 0.06 * moire[..., None]) * np.array([1.08, 1.0, 0.94]) + 12
    return np.clip(out, 0, 255).astype(np.uint8)


def fake_print(img):
    """A face printed on paper and filmed again: fewer colors, paper tone, less contrast, blur."""
    out = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
    out = (out // 32) * 32 + 16                               # fewer colors (printer)
    out = 0.75 * out + 0.25 * np.array([200, 215, 225])        # paper tone, less contrast
    return np.clip(out, 0, 255).astype(np.uint8)


def variants(img, n=10):
    """The same frame with small changes: shift, brightness, JPEG quality."""
    out = []
    for _ in range(n):
        M = np.float32([[1, 0, RNG.uniform(-8, 8)], [0, 1, RNG.uniform(-8, 8)]])
        v = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        v = np.clip(v.astype(np.float32) * RNG.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
        q = int(RNG.uniform(70, 95))
        out.append(cv2.imdecode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR))
    return out


def test_antispoofing(spoof):
    report("")
    report("=" * 70)
    report("TEST 4: ANTI-SPOOFING (MiniFASNet + FFT moire check)")
    report("=" * 70)
    real = [cv2.imread(f) for f in image_files(os.path.join(TEST_IMAGES, "real"))]
    fake = [cv2.imread(f) for f in image_files(os.path.join(TEST_IMAGES, "fake"))]
    groups = {
        "real faces": [v for img in real for v in variants(img)],
        "fake: sample photos (real attacks)": [v for img in fake for v in variants(img)],
        "fake: screen made by code": [fake_screen(v) for img in real for v in variants(img)],
        "fake: print made by code": [fake_print(v) for img in real for v in variants(img)],
    }
    report(f"{'images':38s}{'n':>4s}{'called real':>13s}{'real prob.':>12s}{'moire':>8s}")
    called_real = {}
    for name, images in groups.items():
        checks = [c for c in (lc.spoof_check(img, spoof) for img in images) if c is not None]
        called_real[name] = np.array([c["live"] for c in checks], float)
        report(f"{name:38s}{len(checks):>4d}{called_real[name].mean():>13.0%}"
               f"{np.mean([c['real'] for c in checks]):>12.2f}{np.mean([c['moire'] for c in checks]):>8.2f}")
    report("Good result: real faces close to 100% 'called real', fakes close to 0%.")
    # standard anti-spoofing metrics (ISO/IEC 30107-3):
    #   APCER = attacks accepted as real, BPCER = real faces rejected, ACER = their average
    report("")
    real = called_real["real faces"]
    for title, attack_names in [("real attack samples only", ["fake: sample photos (real attacks)"]),
                                ("all attacks (incl. made by code)", [n for n in groups if n.startswith("fake")])]:
        attacks = np.concatenate([called_real[n] for n in attack_names])
        table = {}
        for system, a_real, r_real in [("BEFORE (none)", np.ones_like(attacks), np.ones_like(real)),
                                       ("AFTER", attacks, real)]:
            apcer, bpcer = a_real.mean(), 1 - r_real.mean()
            correct = np.sum(r_real) + np.sum(1 - a_real)
            table[system] = {"Accuracy": correct / (len(real) + len(attacks)),
                             "APCER (fake let in)": apcer, "BPCER (real rejected)": bpcer,
                             "ACER": (apcer + bpcer) / 2}
        report(f"Anti-spoofing metrics, {title}:")
        print_table(table)
    report("The 'made by code' fakes are only a simulation of a phone / paper.")
    report("A real test needs your camera, your phone and a printed photo.")


# %% Section 6: Test 5, speed
def test_speed(model, det, spoof):
    report("")
    report("=" * 70)
    report("TEST 5: SPEED (one 640 x 480 camera frame)")
    report("=" * 70)
    frame = cv2.imread(image_files(os.path.join(TEST_IMAGES, "real"))[0])
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    times = {"find face + recognize": [], "deep check (stage 2)": [], "anti-spoofing": []}
    yunet, deep = lc.load_yunet(), lc.load_deep()
    for _ in range(20):
        t = time.time()
        boxes = lc.detect_faces(gray, det)
        for box in boxes:
            lc.recognize(model, lc.crop_face(gray, box))
        times["find face + recognize"].append(time.time() - t)
        t = time.time()
        lc.deep_check_faces(gray, boxes, yunet, deep, model)
        times["deep check (stage 2)"].append(time.time() - t)
        t = time.time()
        lc.spoof_check(frame, spoof)
        times["anti-spoofing"].append(time.time() - t)
    for name, t in times.items():
        report(f"{name:28s}{1000 * np.median(t):6.0f} ms")
    total = sum(np.median(t) for t in times.values())
    report(f"{'total':28s}{1000 * total:6.0f} ms   (about {1 / total:.0f} frames per second)")
    report("The camera window itself is not slowed down: recognition runs in its own thread.")


# %% Section 7: Test 6, two stages (DSP alone vs DSP + deep check)
def camera_people():
    """People registered in the camera app (names.json) whose photos are here."""
    return [p for p in lc.load_names() if os.path.isdir(os.path.join(ORL_DIR, p))]


def real_photos(person):
    return [f for f in person_images(person) if not os.path.basename(f).startswith("gen_")]


def face_row(gray, yunet):
    """Small photos made 3x bigger (like the training) + YuNet's biggest face, or None."""
    if gray.shape[0] < 200:
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    yunet.setInputSize((gray.shape[1], gray.shape[0]))
    _, rows = yunet.detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return gray, (None if rows is None else max(rows, key=lambda r: r[2] * r[3]))


def deep_result(gray, yunet, deep, model):
    """What the live camera gets from stage 2 for this photo (or None), and the vector."""
    big, row = face_row(gray, yunet)
    if row is None:
        return None, None
    vec = lc.deep_embedding(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR), row, deep)
    d = lc.deep_match(model, vec)
    d["sunglasses"] = lc.eye_darkness(big, row) < lc.SUNGLASSES_RATIO
    return d, vec


def eer(genuine_scores, stranger_scores):
    """Equal error rate: the threshold where FAR = FRR (higher score = more similar)."""
    best = (1.0, 0.0)
    for t in np.unique(np.concatenate([genuine_scores, stranger_scores])):
        far, frr = np.mean(stranger_scores >= t), np.mean(genuine_scores < t)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]


def tar_at_far(genuine_scores, stranger_scores, far=0.01):
    """Members accepted when the threshold lets in at most 'far' of the strangers."""
    t = np.quantile(stranger_scores, 1 - far, method="higher") + 1e-9
    return np.mean(genuine_scores >= t)


def test_two_stages(det):
    report("")
    report("=" * 70)
    report("TEST 6: TWO STAGES (DSP alone vs DSP + deep check)")
    report("=" * 70)
    yunet, deep = lc.load_yunet(), lc.load_deep()
    if deep is None:
        report("face_recognition_sface_2021dec.onnx not found: test skipped.")
        return
    friends = camera_people()
    friend_strangers = friends[:2]                          # 2 camera people play strangers
    groups = ["ORL (4 unseen photos each)", "Yale: glasses on / off",
              "camera photos, head turned"]
    folders, tests = {}, []                                 # tests: (group, person or None, path)
    for p in ORL_PEOPLE:
        if p in STRANGERS:
            tests += [(None, None, f) for f in person_images(p)]
        else:
            folders[p] = person_images(p)[:TRAIN_PER_PERSON]
            tests += [("ORL (4 unseen photos each)", p, f) for f in person_images(p)[TRAIN_PER_PERSON:]]
    for p in YALE_PEOPLE:                                   # registered WITHOUT the glasses photos
        if p in STRANGERS:
            tests += [(None, None, f) for f in person_images(p)]
            continue
        glasses = [f for f in person_images(p) if os.path.basename(f) in ("glasses.png", "noglasses.png")]
        folders[p] = [f for f in person_images(p) if f not in glasses]
        if p == "yale03":                                   # his "glasses" are dark sunglasses (Test 7)
            glasses = [f for f in glasses if not f.endswith("/glasses.png")]
        tests += [("Yale: glasses on / off", p, f) for f in glasses]
    for p in friends:
        photos = sorted(real_photos(p), key=lambda f: int(os.path.basename(f).split(".")[0]))
        if p in friend_strangers:
            tests += [(None, None, f) for f in photos]
        else:                                               # normal + smile in, head turn = test
            folders[p] = photos[:10]
            tests += [("camera photos, head turned", p, f) for f in photos[10:]]
    model = train_on(folders)

    rows = []                     # (group, person, DSP answer, 2-stage answer, distance, deep result, own similarity, DSP label)
    for group, p, f in tests:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        label, dist, margin = lc.recognize(model, lc.face_from_image(gray, det))
        d, vec = deep_result(gray, yunet, deep, model)
        dsp = label if lc.accept(label, dist, margin, lc.THRESHOLD) else None
        both = lc.decide(label, dist, margin, d, lc.THRESHOLD)
        sim_own = -1.0 if vec is None or p is None else float(
            (model["deep"]["vecs"][model["deep"]["people"][model["deep"]["index"]] == p] @ vec).max())
        rows.append((group, p, dsp, both, dist, d, sim_own, label))

    report(f"Registered: {len(folders)} people. Yale people registered WITHOUT their glasses")
    report(f"photos, camera people with their normal + smile photos only.")
    report(f"Strangers: {len(STRANGERS) + len(friend_strangers)} people "
           f"({sum(r[1] is None for r in rows)} images), 2 of them from the camera app.")
    report("")
    report(f"{'right person accepted':34s}{'n':>5s}{'DSP alone':>12s}{'two stages':>12s}")
    for group in groups:
        r = [x for x in rows if x[0] == group]
        if not r:                                           # e.g. nobody registered in the camera app yet
            continue
        report(f"{group:34s}{len(r):>5d}{np.mean([x[2] == x[1] for x in r]):>12.1%}"
               f"{np.mean([x[3] == x[1] for x in r]):>12.1%}")
    report("")

    def metrics(k):
        g = [x for x in rows if x[1] is not None]
        s = [x for x in rows if x[1] is None]
        tp = sum(x[k] == x[1] for x in g)
        no = (None, "unsure", "sunglasses")                # answers that do not let anyone in
        wrong = sum(x[k] not in no + (x[1],) for x in g)
        fps = sum(x[k] not in no for x in s)
        tn = len(s) - fps
        precision = tp / max(tp + wrong + fps, 1)
        recall = tp / len(g)
        return {"Accuracy (decision)": (tp + tn) / len(rows), "Precision": precision,
                "Recall (TAR)": recall, "F1": 2 * precision * recall / max(precision + recall, 1e-9),
                "FAR (strangers let in)": fps / len(s), "FRR (members rejected)": 1 - recall,
                "Wrong person accepted": wrong / len(g),
                "Not sure (no guess)": sum(x[k] == "unsure" for x in g + s) / len(rows),
                "Called sunglasses": sum(x[k] == "sunglasses" for x in g + s) / len(rows)}
    print_table({"DSP alone": metrics(2), "two stages": metrics(3)})

    # score-level errors of each stage alone (higher score = more similar)
    g_dsp = np.array([-x[4] for x in rows if x[1] is not None and x[7] == x[1]] +
                     [-1.0 for x in rows if x[1] is not None and x[7] != x[1]])
    s_dsp = np.array([-x[4] for x in rows if x[1] is None])
    g_deep = np.array([x[6] for x in rows if x[1] is not None])
    s_deep = np.array([-1.0 if x[5] is None else x[5]["sim"] for x in rows if x[1] is None])
    report("")
    report(f"{'score of one stage':34s}{'EER':>8s}{'TAR@FAR=1%':>12s}{'stranger max':>14s}")
    report(f"{'DSP (1 - distance)':34s}{eer(g_dsp, s_dsp):>8.1%}{tar_at_far(g_dsp, s_dsp):>12.1%}"
           f"{1 + s_dsp.max():>14.2f}")
    report(f"{'deep check (similarity)':34s}{eer(g_deep, s_deep):>8.1%}{tar_at_far(g_deep, s_deep):>12.1%}"
           f"{s_deep.max():>14.2f}")
    report(f"Deep check settings: confirm >= {lc.DEEP_MIN}, alone >= {lc.DEEP_RESCUE}, "
           f"margin >= {lc.DEEP_MARGIN}. Lowest similarity of a member to himself: {g_deep.min():.2f}")
    report(f"Only {len(s_deep)} stranger images: FAR = 0% here means 'none of these got in', "
           "not 'never'. 1% FAR needs 100+ strangers to measure well.")
    return model, folders


# %% Section 8: Test 7, sunglasses (glasses for sight pass, dark sunglasses do not)
def add_sunglasses(gray, row):
    """Draw dark sunglasses on the eyes: two dark lenses, a bridge, sometimes a reflection."""
    out = gray.copy()
    right_eye, left_eye = np.array(row[4:6]), np.array(row[6:8])
    d = np.linalg.norm(left_eye - right_eye)
    dark = RNG.uniform(8, 45)
    axes = (int(RNG.uniform(0.36, 0.44) * d), int(RNG.uniform(0.26, 0.32) * d))
    mask = np.zeros_like(gray)
    for eye in (right_eye, left_eye):
        cv2.ellipse(mask, (int(eye[0]), int(eye[1] + 0.03 * d)), axes, 0, 0, 360, 255, -1)
    cv2.line(mask, tuple(int(v) for v in right_eye), tuple(int(v) for v in left_eye), 255, max(2, int(0.04 * d)))
    lens = dark + 0.08 * gray.astype(np.float32) + RNG.normal(0, 4, gray.shape)   # a little of the eye shows
    if RNG.random() < 0.5:                                                      # light reflection
        cv2.ellipse(lens, (int(right_eye[0] - 0.1 * d), int(right_eye[1] - 0.08 * d)),
                    (int(0.08 * d), int(0.04 * d)), 20, 0, 360, dark + 70, -1)
    return np.where(mask > 0, np.clip(lens, 0, 255), out).astype(np.uint8)


def test_sunglasses(model, folders, det):
    report("")
    report("=" * 70)
    report("TEST 7: SUNGLASSES (eyes vs cheeks brightness, from YuNet's eye points)")
    report("=" * 70)
    yunet, deep = lc.load_yunet(), lc.load_deep()
    groups = {"ORL + Yale, no glasses": [], "camera app people (some wear glasses)": [],
              "glasses for sight (Yale)": [],
              "dark sunglasses (Yale, real photo)": [], "dark sunglasses (drawn by code)": []}
    signed_in = []                                          # drawn sunglasses on registered people
    for p in folders:
        for f in real_photos(p):
            gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            name = os.path.basename(f)
            big, row = face_row(gray, yunet)
            if row is None:
                continue
            if p == "yale03" and name == "glasses.png":     # this person's "glasses" are dark sunglasses
                group = "dark sunglasses (Yale, real photo)"
            elif name == "glasses.png":
                group = "glasses for sight (Yale)"
            elif p in ORL_PEOPLE or p in YALE_PEOPLE:
                group = "ORL + Yale, no glasses"
            else:
                group = "camera app people (some wear glasses)"
            groups[group].append(lc.eye_darkness(big, row) < lc.SUNGLASSES_RATIO)
    for p in folders:                                       # registered people put sunglasses on
        for f in real_photos(p)[-2:]:
            gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            big, row = face_row(gray, yunet)
            if row is None:
                continue
            sun = add_sunglasses(big, row)
            big2, row2 = face_row(sun, yunet)
            if row2 is None:                                # YuNet lost the face: stage 2 cannot say
                groups["dark sunglasses (drawn by code)"].append(False)
                continue
            groups["dark sunglasses (drawn by code)"].append(lc.eye_darkness(big2, row2) < lc.SUNGLASSES_RATIO)
            d, _ = deep_result(sun, yunet, deep, model)
            label, dist, margin = lc.recognize(model, lc.face_from_image(sun, det))
            signed_in.append(lc.decide(label, dist, margin, d, lc.THRESHOLD) == p)
    report(f"{'photos':38s}{'n':>5s}{'called sunglasses':>19s}")
    for name, flags in groups.items():
        if flags:
            report(f"{name:38s}{len(flags):>5d}{np.mean(flags):>19.1%}")
    report(f"Registered people wearing drawn sunglasses who were still let in (one frame): "
           f"{np.mean(signed_in):.1%} of {len(signed_in)}")
    report("Good result: glasses for sight and no glasses close to 0%, sunglasses close to 100%.")
    report("The website needs 4 of 6 frames for a person, so a few missed frames still keep")
    report("someone with sunglasses out. The drawn sunglasses are only a simulation: test real")
    report("ones in front of your camera.")


# %% Section 9: Test 8, duress signal (double blink)
def eye_value(path, yunet):
    big, row = face_row(cv2.imread(path, cv2.IMREAD_GRAYSCALE), yunet)
    return None if row is None else lc.eye_closure(big, row)


def test_duress():
    report("")
    report("=" * 70)
    report("TEST 8: DURESS SIGNAL (two quick blinks while signing in)")
    report("=" * 70)
    yunet = lc.load_yunet()
    false_alarms, streams = 0, 0
    for p in camera_people():                               # normal sign in: no signal wanted
        photos = sorted(real_photos(p), key=lambda f: int(os.path.basename(f).split(".")[0]))
        values = [eye_value(f, yunet) for f in photos]      # normal, smile, head turn
        for stream in (values, values[::-1]):
            counter = lc.BlinkCounter()
            for i, v in enumerate(stream):                  # the website sends about 8 frames a second
                counter.update(v, now=0.12 * i)
            false_alarms += counter.duress()
            streams += 1
    found, people = 0, 0
    for p in YALE_PEOPLE:                                   # open 1.2 s, blink, open, blink, open
        names = ["normal", "noglasses", "happy"] * 3 + ["normal", "sleepy", "normal", "noglasses",
                                                        "sleepy", "normal", "happy", "noglasses"]
        counter = lc.BlinkCounter()
        for i, n in enumerate(names):
            counter.update(eye_value(os.path.join(YALE_DIR, p, n + ".png"), yunet), now=0.12 * i)
        found += counter.duress()
        people += 1
    if streams:
        report(f"False alarms: {false_alarms} of {streams} streams of camera photos "
               "(normal, smile, head turn, eyes open)")
    report(f"Signal found: {found} of {people} Yale people, using their 'sleepy' photo "
           "(eyes HALF closed) as the two blink frames")
    recording = os.path.join(BASE_DIR, "blink_debug", "values.csv")
    if os.path.exists(recording):                           # made by blink_check.py on your camera
        with open(recording) as f:
            rows = [(float(r["time"]), float(r["eye_value"])) for r in csv.DictReader(f) if r["eye_value"]]
        report("Your recording (blink_check.py), double blinks found as the website would see them:")
        for fps in [15, 10, 7]:
            step = max(1, round(len(rows) / rows[-1][0] / fps))
            counter, found = lc.BlinkCounter(), []
            for t, v in rows[::step]:
                counter.update(v, now=t)
                b = counter.blinks()
                for first, second in zip(b, b[1:]):
                    if (lc.BLINK_GAP[0] <= second - first <= lc.BLINK_GAP[1]
                            and (not found or first - found[-1] > 0.5)):
                        found.append(first)
            report(f"  at {fps:2d} frames a second: {len(found)} double blinks, at "
                   + ", ".join(f"{t:.1f}" for t in found) + " s")
    report("The photo tests are a simulation; the recording is real but short.")


# %% Section 10: Test 9, twins
def test_twins(det):
    """Identical twins are the hardest case. Worst case: ONE camera person registered twice,
    as "A" (normal photos 1 to 5) and "B" (smile photos 6 to 10). His head-turn photos 11 to 15
    are then shown: any answer A or B is a guess, the right answer is "Not sure"."""
    report("")
    report("=" * 70)
    report("TEST 9: TWINS (worst case: the same person registered as two people)")
    report("=" * 70)
    people = camera_people()
    if not people:
        report("No camera people: test skipped.")
        return
    yunet, deep = lc.load_yunet(), lc.load_deep()
    folders = {p: person_images(p)[:TRAIN_PER_PERSON] for p in ORL_PEOPLE if p not in STRANGERS}
    guessed = {"normal decision": 0, "twin decision (strict)": 0}
    unsure = dict.fromkeys(guessed, 0)
    unknown = dict.fromkeys(guessed, 0)
    shown = 0
    for p in people[:6]:                                    # 6 people take turns being the twins
        photos = sorted(real_photos(p), key=lambda f: int(os.path.basename(f).split(".")[0]))
        if len(photos) < 15:
            continue
        twin_folders = dict(folders, **{"A": photos[:5], "B": photos[5:10]})
        model = train_on(twin_folders)
        for f in photos[10:15]:
            gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            label, dist, margin = lc.recognize(model, lc.face_from_image(gray, det))
            d, _ = deep_result(gray, yunet, deep, model) if deep is not None else (None, None)
            for name, strict in [("normal decision", False), ("twin decision (strict)", True)]:
                answer = lc.decide(label, dist, margin, d, lc.THRESHOLD, strict)
                guessed[name] += answer in ("A", "B")
                unsure[name] += answer == "unsure"
                unknown[name] += answer is None
            shown += 1
    report(f"{shown} photos of {len(people[:6])} people, each registered as twins A and B.")
    report(f"{'':26s}{'picked A or B (a guess)':>26s}{'Not sure':>12s}{'Unknown':>10s}")
    for name in guessed:
        report(f"{name:26s}{guessed[name] / shown:>26.1%}{unsure[name] / shown:>12.1%}"
               f"{unknown[name] / shown:>10.1%}")
    report("The strict decision is used when the camera app marked two people as twins or")
    report("look-alikes (lookalikes.json). Then a twin gets in only when both stages pick the")
    report("same twin with a clear margin; otherwise the answer is 'Not sure'.")


# %% Section 11: Run all tests
if __name__ == "__main__":
    start = time.time()
    det, spoof = lc.load_detector(), lc.load_anti_spoof()
    model, g, s = test_recognition(det)
    test_lookalikes(g, s)
    test_registration(det)
    test_antispoofing(spoof)
    test_speed(model, det, spoof)
    result = test_two_stages(det)
    if result is not None:
        test_sunglasses(*result, det)
    test_duress()
    test_twins(det)
    report("")
    report(f"All tests done in {time.time() - start:.0f} seconds.")
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"Saved in {RESULTS_PATH}")
