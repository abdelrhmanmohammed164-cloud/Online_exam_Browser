# ======================================================================
# Live face recognition from the webcam
#
# Pipeline (all DSP until the last step):
#   face crop -> anti-aliased resize -> homomorphic filter + histogram equalization
#   -> Gabor filter bank computed with the FFT (convolution theorem)
#   -> PCA + LDA (Fisherfaces) -> nearest neighbour with cosine distance
# Stage 2 (deep check): OpenCV's SFace model turns the aligned face into 128 numbers
#   and confirms the DSP answer (or catches faces the DSP misses, e.g. with glasses)
# Anti-spoofing (photo or screen in front of the camera):
#   MiniFASNet (small trained network) + an FFT check for screen moire patterns
#
# Keys (click on the camera window first):
#   r      register a person: type the name in the camera window, then Enter
#          (typing an existing name adds more photos to that person)
#   + / -  raise / lower the "Unknown" threshold
#   q/ESC  quit
#
# Run from the terminal, inside the project folder:
#   python3.14 live_camera.py
# ======================================================================


# %% Section 1: Imports and settings
import json
import os
import pickle
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np
import scipy.fft as sfft
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

DATA_DIR = os.path.join(BASE_DIR, "ORL_faces")
MODEL_PATH = os.path.join(BASE_DIR, "live_model.pkl")
NAMES_PATH = os.path.join(BASE_DIR, "names.json")   # e.g. {"u41": "Abdelrhman"}
TWINS_PATH = os.path.join(BASE_DIR, "lookalikes.json")   # twins / look-alikes, e.g. {"u56": ["u57"]}
MODEL_VERSION = 4            # 4: the model also keeps the deep check templates

IMG_H, IMG_W = 112, 92
CAMERA_INDEX = 0
CAMERA_SIZE = (1280, 720)    # requested camera resolution
CROP = "inner"               # "inner": eyes, nose, mouth (ignores hair / hijab)  |  "full": whole head
THRESHOLD = 0.22             # max distance to accept a match; above it -> "Unknown"
SMOOTH_RESULTS = 5           # majority vote over the last N recognition results
REGISTER_GAP = 0.25          # seconds between two captured photos
REGISTER_SAME_MAX = 0.50     # registration: max distance between a new photo and the earlier ones
REGISTER_STEPS = [           # guided registration: (instruction, number of photos)
    ("Normal face, look at the camera", 5),
    ("Now smile", 5),
    ("Turn your head a little left and right", 5),
]
GENERATED_VIEWS = [(-30, 0), (30, 0), (-20, 0), (20, 0),       # generated views: (yaw, pitch) degrees
                   (-10, 0), (10, 0), (0, -8), (0, 8),          # left/right, up/down
                   (-15, -8), (15, 8), (-15, 8), (15, -8)]      # and diagonal
GENERATED_TOTAL = 12         # generated views per registration: every angle once, from different photos

MARGIN = 0.10                # look-alikes: the best person must beat the next person by this much
LOOKALIKE_DIST = 0.40        # registration: closer than this to someone else = look-alike
LOOKALIKE_MARGIN = 0.15      # stricter margin for people marked as look-alikes (twins...)

YUNET_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")   # face detector for anti-spoofing
SPOOF_DIR = os.path.join(BASE_DIR, "anti_spoof")
SPOOF_MODELS = [("2.7_80x80_MiniFASNetV2.onnx", 2.7),         # (file, how much around the face it sees)
                ("4_0_0_80x80_MiniFASNetV1SE.onnx", 4.0)]
REAL_MIN = 0.50              # MiniFASNet: probability of "real face" needed
BLINK_RATIO = 1.35           # duress signal: a blink starts above 1.35 x the usual eye value...
BLINK_REOPEN = 0.5           # ...and ends below the middle between the usual value and its peak
BLINK_WINDOW = 2.5           # usual value = 25th percentile of the last 2.5 seconds
BLINK_SKIP = 1.0             # ignore the first second (the camera is still adjusting its light)
BLINK_GAP = (0.2, 0.7)       # double blink: second blink 0.2 to 0.7 seconds after the first
MOIRE_MAX = 1.8              # FFT check: a spectrum peak above this = screen pattern (moire)

SFACE_PATH = os.path.join(BASE_DIR, "face_recognition_sface_2021dec.onnx")   # deep check model (stage 2)
DEEP_MIN = 0.55              # stage 2: similarity needed to confirm the DSP answer
DEEP_RESCUE = 0.65           # stage 2 alone may accept a face the DSP missed, above this similarity
DEEP_MARGIN = 0.10           # ...and only if that person beats the next person by this much
DEEP_QUALITY = 0.80          # training: YuNet score needed to use a photo as a template
SUNGLASSES_RATIO = 0.40      # eyes darker than this x the cheeks = sunglasses (glasses for sight are fine)


# %% Section 2: DSP feature pipeline
def homomorphic_filter(img, d0=15, gamma_l=0.5, gamma_h=1.5):
    """log -> FFT -> high-emphasis filter -> inverse FFT -> exp (illumination correction)."""
    f = np.log1p(img.astype(np.float64))
    F = np.fft.fftshift(np.fft.fft2(f))
    rows, cols = img.shape
    V, U = np.meshgrid(np.arange(cols) - cols / 2, np.arange(rows) - rows / 2)
    H = (gamma_h - gamma_l) * (1 - np.exp(-(U ** 2 + V ** 2) / (2 * d0 ** 2))) + gamma_l
    g = np.expm1(np.real(np.fft.ifft2(np.fft.ifftshift(H * F))))
    return cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def preprocess(face_gray):
    """Resize to 92x112 (low-pass first when shrinking), then fix the lighting."""
    if face_gray.shape[0] > IMG_H or face_gray.shape[1] > IMG_W:
        scale = max(face_gray.shape[0] / IMG_H, face_gray.shape[1] / IMG_W)
        face_gray = cv2.GaussianBlur(face_gray, (0, 0), 0.5 * scale)   # anti-aliasing
    face_gray = cv2.resize(face_gray, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    face_gray = cv2.equalizeHist(homomorphic_filter(face_gray))
    return face_gray.astype(np.float32) / 255.0


# --- Gabor bank in the frequency domain ---
# Convolution in space = multiplication in frequency. Instead of 80 spatial
# convolutions per face, we take ONE FFT of the face, multiply it by the 40
# filters (their FFTs are computed once here), and take 40 inverse FFTs.
KSIZE = 31
KR = KSIZE // 2
FFT_H = cv2.getOptimalDFTSize(IMG_H + 2 * KR)     # pad so the circular convolution
FFT_W = cv2.getOptimalDFTSize(IMG_W + 2 * KR)     # does not wrap around the edges

_bank = []
for lam in [4, 5.66, 8, 11.3, 16]:                # 5 wavelengths
    for k in range(8):                            # 8 orientations
        theta = k * np.pi / 8
        real = cv2.getGaborKernel((KSIZE, KSIZE), 0.56 * lam, theta, lam, 1.0, 0, ktype=cv2.CV_64F)
        imag = cv2.getGaborKernel((KSIZE, KSIZE), 0.56 * lam, theta, lam, 1.0, np.pi / 2, ktype=cv2.CV_64F)
        kernel = np.zeros((FFT_H, FFT_W), np.complex64)
        kernel[:KSIZE, :KSIZE] = real + 1j * imag  # complex Gabor = cosine + j * sine
        _bank.append(sfft.fft2(kernel))
GABOR_FFT = np.array(_bank)                       # shape (40, FFT_H, FFT_W)


def gabor_features(img, step=8):
    padded = cv2.copyMakeBorder(img, KR, KR, KR, KR, cv2.BORDER_REFLECT_101)
    F = sfft.fft2(padded, s=(FFT_H, FFT_W), workers=-1)            # one forward FFT
    resp = sfft.ifft2(F[None] * GABOR_FFT, workers=-1)              # 40 products + inverse FFTs
    mags = np.abs(resp[:, 2 * KR:2 * KR + IMG_H, 2 * KR:2 * KR + IMG_W])   # magnitude, valid part
    # low-pass + downsample by 8 (anti-aliasing), all 40 maps in one call
    stack = np.ascontiguousarray(mags.transpose(1, 2, 0))
    small = cv2.GaussianBlur(stack, (0, 0), step / 2)[::step, ::step].transpose(2, 0, 1)
    m = small.reshape(len(GABOR_FFT), -1)
    m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-8)  # normalize each map
    return m.ravel()


def face_to_features(face_gray):
    return gabor_features(preprocess(face_gray))


def augment(face):
    """Extra training versions of one face, so PCA + LDA learns what to ignore:
    mirror, small tilts, small shifts, darker and brighter lighting."""
    h, w = face.shape
    out = [face, face[:, ::-1]]
    for angle, dx, dy, gain in [(6, 0, 0, 1.0), (-6, 0, 0, 1.0), (0, 0.05 * w, 0, 1.0),
                                (0, -0.05 * w, 0.04 * h, 1.0), (0, 0, 0, 0.7), (0, 0, 0, 1.3)]:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        M[0, 2] += dx
        M[1, 2] += dy
        moved = cv2.warpAffine(face, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out.append(np.clip(moved.astype(np.float32) * gain, 0, 255).astype(np.uint8))
    return out


# %% Section 3: Dataset and training (PCA + LDA)
def person_folders():
    folders = [d for d in os.listdir(DATA_DIR)
               if os.path.isdir(os.path.join(DATA_DIR, d)) and d.startswith("u") and d[1:].isdigit()]
    return sorted(folders, key=lambda d: int(d[1:]))


def dataset_files():
    files = []
    for person in person_folders():
        folder = os.path.join(DATA_DIR, person)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".pgm", ".bmp")):
                files.append((person, os.path.join(person, f)))
    return files


def load_names():
    if os.path.exists(NAMES_PATH):
        with open(NAMES_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_names(names):
    with open(NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False, indent=2)


def load_lookalikes():
    """{person: [people who look like him]}: twins and look-alikes found at registration."""
    if os.path.exists(TWINS_PATH):
        with open(TWINS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def mark_lookalikes(pid, others):
    """Write that pid and each of others look alike (both ways)."""
    pairs = load_lookalikes()
    for other in others:
        pairs[pid] = sorted(set(pairs.get(pid, [])) | {other})
        pairs[other] = sorted(set(pairs.get(other, [])) | {pid})
    with open(TWINS_PATH, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)


def train_model():
    files = dataset_files()
    det = load_detector()             # own detector: training may run in a background thread
    print(f"Training on {len(files)} images of {len(person_folders())} people "
          f"(x{len(augment(np.zeros((IMG_H, IMG_W), np.uint8)))} with augmentation)...")
    X, y = [], []
    t0 = time.time()
    for n, (person, rel) in enumerate(files, start=1):
        img = cv2.imread(os.path.join(DATA_DIR, rel), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        face = face_from_image(img, det)          # crop exactly like a live frame
        for version in augment(face):
            X.append(face_to_features(version))
            y.append(person)
        if n % 100 == 0:
            print(f"  {n}/{len(files)} images ({time.time() - t0:.0f}s)")
    X, y = np.array(X, np.float32), np.array(y)

    # 1) StandardScaler: every feature gets mean 0 and std 1
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    # 2) PCA: keep the 150 strongest directions (removes noise, makes LDA possible)
    pca = PCA(n_components=min(150, len(X) - len(set(y))), random_state=0).fit(Z)
    # 3) LDA: directions that separate people and ignore changes inside one person
    lda = LinearDiscriminantAnalysis().fit(pca.transform(Z), y)

    gallery = lda.transform(pca.transform(Z))
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)    # unit vectors for cosine distance

    model = {"version": MODEL_VERSION, "crop": CROP, "scaler": scaler, "pca": pca, "lda": lda,
             "gallery": gallery.astype(np.float32), "labels": y, "files": [rel for _, rel in files]}
    model["deep"] = deep_templates(files)                         # stage 2 (None if the model file is missing)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"Model ready ({time.time() - t0:.0f}s).")
    return model


def load_or_train():
    """Reuse the saved model unless the dataset or the settings changed."""
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            if (model.get("version") == MODEL_VERSION and model.get("crop") == CROP
                    and model["files"] == [rel for _, rel in dataset_files()]):
                print("Loaded saved model.")
                return model
        except Exception:
            pass
    return train_model()


# %% Section 4: Face detection and recognition
def load_detector():
    """Haar cascade face detector. Uses the copy in the project folder first,
    because some OpenCV versions do not ship the file."""
    cascade_cls = getattr(cv2, "CascadeClassifier", None)        # OpenCV 5 moved it
    if cascade_cls is None and hasattr(cv2, "xobjdetect"):
        cascade_cls = getattr(cv2.xobjdetect, "CascadeClassifier", None)
    if cascade_cls is None:
        raise ImportError(
            f"Your OpenCV ({cv2.__version__}) has no CascadeClassifier. Install OpenCV 4:\n"
            "  python3.14 -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python\n"
            '  python3.14 -m pip install "opencv-python<5"')
    name = "haarcascade_frontalface_default.xml"
    candidates = [os.path.join(BASE_DIR, name)]
    if hasattr(cv2, "data"):
        candidates.append(os.path.join(cv2.data.haarcascades, name))
    for path in candidates:
        if os.path.exists(path):
            det = cascade_cls(path)
            if not det.empty():
                return det
    raise FileNotFoundError(f"{name} not found. Put it next to live_camera.py.")


def detect_faces(gray, det, max_width=480):
    """Detect on a smaller copy for speed, return boxes in full-frame coordinates.
    Each thread must use its own detector (OpenCV's is not thread-safe)."""
    scale = max_width / gray.shape[1] if gray.shape[1] > max_width else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else gray
    boxes = det.detectMultiScale(small, scaleFactor=1.15, minNeighbors=6, minSize=(50, 50))
    return [tuple(int(v / scale) for v in b) for b in boxes]


def crop_face(gray, box):
    """Cut the face out of the frame. 'inner' keeps eyes, nose and mouth and drops most
    of the hair / hijab, so a new hairstyle or hijab wrap changes the crop much less."""
    x, y, w, h = box
    if CROP == "inner":
        y0, y1, x0, x1 = y + 0.08 * h, y + 1.05 * h, x + 0.12 * w, x + 0.88 * w
    else:
        y0, y1, x0, x1 = y - 0.15 * h, y + 1.15 * h, x - 0.05 * w, x + 1.05 * w
    y0, y1 = int(max(0, y0)), int(min(gray.shape[0], y1))
    x0, x1 = int(max(0, x0)), int(min(gray.shape[1], x1))
    return gray[y0:y1, x0:x1]


def face_from_image(img, det):
    """Find the face inside a stored image and crop it the same way as the live feed.
    A border is added first, because the detector needs some space around the face."""
    pad = int(0.35 * max(img.shape))
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    if padded.shape[0] < 400:
        f = 400 / padded.shape[0]
        padded = cv2.resize(padded, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    boxes = detect_faces(padded, det, max_width=10_000)
    if not boxes:
        return img
    return crop_face(padded, max(boxes, key=lambda b: b[2] * b[3]))


def recognize(model, face_gray):
    """Return (label, distance, margin) of the nearest stored face in the LDA space.
    margin = distance to the nearest OTHER person minus our distance. A small margin
    means two people look almost the same to the model (look-alikes, twins)."""
    f = face_to_features(face_gray)[None, :]
    q = model["lda"].transform(model["pca"].transform(model["scaler"].transform(f)))[0]
    q /= np.linalg.norm(q)
    dists = 1 - model["gallery"] @ q              # cosine distance to every stored face
    best = int(np.argmin(dists))
    label = model["labels"][best]
    others = dists[model["labels"] != label]
    margin = float(others.min() - dists[best]) if len(others) else 1.0
    return label, float(dists[best]), margin


def accept(label, dist, margin, threshold, strict=False):
    """The final decision for one face: close enough AND clearly closer than anyone else."""
    return dist < threshold and margin > (LOOKALIKE_MARGIN if strict else MARGIN)


# %% Section 5: Anti-spoofing (is it a real face, or a photo / screen?)
def load_anti_spoof():
    """YuNet finds the face box; two MiniFASNet models decide real or fake."""
    if not hasattr(cv2, "FaceDetectorYN"):
        raise ImportError(f"Your OpenCV ({cv2.__version__}) has no FaceDetectorYN. Install opencv-python 4.8 or newer.")
    for path in [YUNET_PATH] + [os.path.join(SPOOF_DIR, f) for f, _ in SPOOF_MODELS]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found (anti-spoofing model).")
    return {"yunet": cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.7),
            "nets": [(cv2.dnn.readNetFromONNX(os.path.join(SPOOF_DIR, f)), scale) for f, scale in SPOOF_MODELS]}


def find_face_yunet(bgr, spoof):
    """Biggest face box (x, y, w, h) from YuNet, or None."""
    spoof["yunet"].setInputSize((bgr.shape[1], bgr.shape[0]))
    _, faces = spoof["yunet"].detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
    side = (w + h) / 2                    # square box, a bit lower: like the boxes MiniFASNet was trained on
    cx, cy = x + w / 2, y + 0.58 * h
    return int(cx - side / 2), int(cy - side / 2), int(side), int(side)


def spoof_crop(bgr, box, scale, size=80):
    """The face plus 'scale' times its size around it, resized to 80 x 80.
    The background (the edge of a phone or paper) helps the model."""
    H, W = bgr.shape[:2]
    x, y, w, h = box
    scale = min((H - 1) / h, (W - 1) / w, scale)
    nw, nh, cx, cy = w * scale, h * scale, x + w / 2, y + h / 2
    x0 = int(min(max(cx - nw / 2, 0), W - 1 - nw))
    y0 = int(min(max(cy - nh / 2, 0), H - 1 - nh))
    return cv2.resize(bgr[y0:y0 + int(nh) + 1, x0:x0 + int(nw) + 1], (size, size))


def real_probability(bgr, box, spoof):
    """Average of the two MiniFASNet models. Their output has 3 classes, class 1 = real face."""
    p = 0.0
    for net, scale in spoof["nets"]:
        net.setInput(cv2.dnn.blobFromImage(spoof_crop(bgr, box, scale)))   # BGR, 0-255
        z = net.forward()[0]
        e = np.exp(z - z.max())                            # softmax
        p += e[1] / e.sum()
    return float(p / len(spoof["nets"]))


def moire_score(gray_face):
    """DSP check. A screen filmed by a camera adds a fine regular pattern (moire), which is
    a sharp peak in the 2D spectrum. A real face has a smooth spectrum.
    Score = highest peak above the smoothed spectrum (log scale), outside the low frequencies."""
    f = cv2.resize(gray_face, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    f -= f.mean()
    window = np.outer(np.hanning(128), np.hanning(128))   # Hann window: no false edges
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f * window)))).astype(np.float32)
    smooth = cv2.medianBlur(mag, 5)                        # spectrum without its peaks
    yy, xx = np.mgrid[-64:64, -64:64]
    ring = (np.hypot(xx, yy) > 12) & (np.hypot(xx, yy) < 60)
    return float((mag - smooth)[ring].max())


def spoof_check(bgr, spoof, box=None):
    """Real face or not. box: face box to check (None = YuNet finds the biggest face).
    Returns {"live": bool, "real": probability, "moire": score} or None if no face."""
    if box is None:
        box = find_face_yunet(bgr, spoof)
        if box is None:
            return None
    real = real_probability(bgr, box, spoof)
    x, y, w, h = box
    gray = cv2.cvtColor(bgr[max(0, y):y + h, max(0, x):x + w], cv2.COLOR_BGR2GRAY)
    moire = moire_score(gray) if gray.size else 0.0
    return {"live": real >= REAL_MIN and moire <= MOIRE_MAX, "real": real, "moire": moire}


# %% Section 6: Deep check (stage 2: SFace face embeddings)
def load_deep():
    """OpenCV's SFace model (ONNX, Apache 2.0). If the file is missing the system still
    works with the DSP model alone, like before."""
    if not os.path.exists(SFACE_PATH) or not hasattr(cv2, "FaceRecognizerSF"):
        print("Deep check is off: face_recognition_sface_2021dec.onnx not found (DSP model only).")
        return None
    return cv2.FaceRecognizerSF.create(SFACE_PATH, "")


def load_yunet():
    return cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.7)


def deep_embedding(bgr, face_row, deep):
    """128 numbers for one face. face_row = YuNet's result (box + eyes, nose, mouth corners).
    alignCrop rotates and scales the face so the eyes are always at the same place (112 x 112),
    so a tilted head or a face far from the camera gives the same numbers."""
    e = deep.feature(deep.alignCrop(bgr, face_row)).flatten()
    return e / np.linalg.norm(e)


def image_deep_vector(gray, yunet, deep, min_score=0.0):
    """Deep check vector of a stored gray photo, or None when YuNet finds no clear face."""
    if gray.shape[0] < 200:                                  # ORL photos are tiny (112 px)
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    yunet.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, rows = yunet.detect(bgr)
    if rows is None:
        return None
    row = max(rows, key=lambda r: r[2] * r[3])
    if row[14] < min_score:                                  # row[14] = YuNet's face score
        return None
    return deep_embedding(bgr, row, deep)


def deep_templates(files):
    """Stage 2 templates: one vector for every REAL photo of every person (not the generated
    views). A photo is used only when YuNet sees the face clearly (score >= DEEP_QUALITY)."""
    deep = load_deep()
    if deep is None:
        return None
    yunet = load_yunet()
    labels, vecs, skipped = [], [], 0
    for person, rel in files:
        if os.path.basename(rel).startswith("gen_"):
            continue
        gray = cv2.imread(os.path.join(DATA_DIR, rel), cv2.IMREAD_GRAYSCALE)
        vec = None if gray is None else image_deep_vector(gray, yunet, deep, DEEP_QUALITY)
        if vec is None:                                      # no clear face: not a template
            skipped += 1
            continue
        labels.append(person)
        vecs.append(vec)
    people = sorted(set(labels), key=lambda d: int(d[1:]))
    print(f"Deep check: {len(vecs)} templates of {len(people)} people ({skipped} unclear photos skipped).")
    return {"people": np.array(people), "index": np.array([people.index(l) for l in labels]),
            "vecs": np.array(vecs, np.float32)}


def deep_match(model, vec):
    """Stage 2 answer: {"label", "sim", "margin", "scores"}. Every person counts ONCE, with
    his best template, so a person with more photos has no advantage over the others.
    scores = similarity to every person; margin = best minus the next person."""
    d = model["deep"]
    score = np.full(len(d["people"]), -1.0)
    np.maximum.at(score, d["index"], d["vecs"] @ vec)          # best similarity per person
    order = np.argsort(-score)
    return {"label": d["people"][order[0]], "sim": float(score[order[0]]),
            "margin": float(score[order[0]] - score[order[1]]),
            "scores": dict(zip(d["people"], score.astype(float)))}


def eye_darkness(gray, row):
    """Brightness of the two eyes divided by the brightness of the two cheeks.
    Open eyes (with or without glasses for sight): about 0.55 to 1.1 in our photos.
    Dark sunglasses: about 0.1 to 0.4, because the lenses hide the eyes."""
    right_eye, left_eye, nose = np.array(row[4:6]), np.array(row[6:8]), np.array(row[8:10])
    d = np.linalg.norm(left_eye - right_eye)                 # distance between the eyes
    k = max(2, int(0.18 * d))                                # half size of a small square

    def mean_around(p):
        x, y = int(p[0]), int(p[1])
        patch = gray[max(0, y - k):y + k, max(0, x - k):x + k]
        return float(patch.mean()) if patch.size else 0.0
    cheek = lambda eye: eye + (nose - eye) * [0.3, 1.0] + [0, 0.25 * d]   # below the eye, beside the nose
    eyes = mean_around(right_eye) + mean_around(left_eye)
    cheeks = mean_around(cheek(right_eye)) + mean_around(cheek(left_eye))
    return eyes / max(cheeks, 1.0)


def is_lookalike(twins, label, deep_result):
    """Strict decision when the DSP answer or the deep check's answer has a twin / look-alike."""
    best = None if deep_result is None else deep_result.get("label")
    return bool(twins.get(label) or (best is not None and twins.get(best)))


def eye_closure(gray, row):
    """How closed the eyes look: the darkest spot of each eye (the pupil and iris) divided
    by the cheek brightness. Open eyes have a dark pupil, so the value is small. When the
    eyelids close, the pupil is hidden and the value goes UP (in our tests 1.3 to 2.4 times
    for half closed eyes). The value differs from person to person (glasses, light), so
    BlinkCounter compares it with the same person's usual value in this sign in."""
    right_eye, left_eye, nose = np.array(row[4:6]), np.array(row[6:8]), np.array(row[8:10])
    d = np.linalg.norm(left_eye - right_eye)
    k = max(3, int(0.16 * d))

    def patch(p):
        x, y = int(p[0]), int(p[1])
        return gray[max(0, y - k):y + k, max(0, x - k):x + k].astype(np.float32)
    cheek = lambda eye: eye + (nose - eye) * [0.3, 1.0] + [0, 0.25 * d]
    cheeks = np.mean([patch(cheek(e)).mean() for e in (right_eye, left_eye)])
    darkest = [cv2.GaussianBlur(patch(e), (0, 0), max(1.0, 0.04 * d)).min() for e in (right_eye, left_eye)]
    return float(np.mean(darkest) / max(cheeks, 1.0))


def deep_check_faces(gray, boxes, yunet, deep, model):
    """Stage 2 for every Haar box: {"sunglasses": True/False, "eyes": eye_closure} plus deep_match's answer,
    or None when YuNet found no face inside that box. YuNet runs once per frame,
    on a copy 640 pixels wide, for speed. Without the SFace file only the sunglasses check runs."""
    if not boxes:
        return []
    s = min(1.0, 640 / gray.shape[1])
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)                # gray, like the saved photos
    yunet.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, rows = yunet.detect(bgr)
    out = []
    for (x, y, w, h) in boxes:
        row = None
        for r in ([] if rows is None else rows):                 # the YuNet face inside this box
            cx, cy = (r[0] + r[2] / 2) / s, (r[1] + r[3] / 2) / s
            if x < cx < x + w and y < cy < y + h:
                row = r
                break
        if row is None:
            out.append(None)
            continue
        result = {"sunglasses": eye_darkness(small, row) < SUNGLASSES_RATIO,
                  "eyes": eye_closure(small, row)}
        if deep is not None and model.get("deep") is not None:
            result.update(deep_match(model, deep_embedding(bgr, row, deep)))
        out.append(result)
    return out


def decide(label, dist, margin, deep_result, threshold, strict=False):
    """Final answer for one face from the two stages: a person id, "unsure", "sunglasses" or None.
      dark sunglasses hide the eyes                         -> "sunglasses" (no sign in)
      DSP accepts and the deep check confirms that person   -> that person
      DSP accepts, deep check is clearly sure of SOMEONE ELSE -> "unsure" (never guess)
      DSP accepts, deep check does not confirm              -> None
      DSP does not accept, deep check very sure             -> that person (glasses, light...)
      deep_result None (stage 2 could not run)              -> the DSP answer alone, like before.
    strict (twins / look-alikes): a twin gets in only when both stages pick him with a clear
    margin; a face close to the twins but not clearly one of them is "unsure"."""
    if deep_result is not None and deep_result["sunglasses"]:
        return "sunglasses"
    dsp_ok = accept(label, dist, margin, threshold, strict)
    if deep_result is None or "label" not in deep_result:
        return label if dsp_ok else None
    best, sim, d_margin = deep_result["label"], deep_result["sim"], deep_result["margin"]
    need = DEEP_MARGIN * (1.5 if strict else 1)                 # look-alikes: clearer win needed
    if dsp_ok and strict:                       # twins: both stages must pick the same one, clearly
        if best == label and sim >= DEEP_MIN and d_margin >= need:
            return label
        return "unsure"
    if dsp_ok:
        clearly_other = best != label and d_margin >= need
        if deep_result["scores"].get(label, -1) >= DEEP_MIN and not clearly_other:
            return label
        if sim >= DEEP_MIN and clearly_other:
            return "unsure"
        return None
    if sim >= DEEP_RESCUE and d_margin >= need:
        return best
    if strict and dist < threshold:             # close to a twin, but not clearly one of them
        return "unsure"
    return None


class BlinkCounter:
    """Duress signal: a person forced to sign in blinks twice, quickly (double blink).
    Fed with eye_closure once per frame. Limits measured on a real recording of your
    camera (blink_check.py): a blink makes the value jump to about 1.7 to 2.2 x usual,
    and in a quick double blink the eyes do not open fully between the two blinks."""

    def __init__(self):
        self.frames = deque(maxlen=60)          # (time, eye_closure or None) of the last frames
        self.level = 1.0                        # last frame / usual value (shown on the screen)
        self.closed = False                     # eyes closed in the last frame?

    def update(self, value, now=None):
        self.frames.append((time.time() if now is None else now, value))

    def blinks(self):
        """Start time of every blink. A blink starts when the value goes above BLINK_RATIO x
        the usual value, and ends when it falls below the middle between the usual value
        and the highest point of that blink (a valley between two blinks is enough)."""
        frames = [(t, v) for t, v in self.frames if v is not None]
        if len(frames) < 4:
            return []
        first = self.frames[0][0]
        times = np.array([t for t, _ in frames])
        values = np.array([v for _, v in frames])
        starts, closed, peak, usual = [], False, 0.0, 1.0
        for t, v in frames:
            recent = values[(times > t - BLINK_WINDOW) & (times <= t)]
            usual = max(float(np.percentile(recent, 25)), 1e-6)    # eyes are open most of the time
            if not closed:
                if (v > BLINK_RATIO * usual and t - first >= BLINK_SKIP
                        and (not starts or t - starts[-1] >= BLINK_GAP[0])):
                    closed, peak = True, v                      # a blink starts
                    starts.append(t)
            else:
                peak = max(peak, v)
                if v < usual + BLINK_REOPEN * (peak - usual):   # the eyes opened again
                    closed = False
        self.level = values[-1] / usual
        self.closed = closed
        return starts

    def closed_now(self):
        """Eyes closed in the last frame? Then that frame must not vote: with the eyes
        closed the face looks different and is often called Unknown."""
        self.blinks()
        return self.closed

    def duress(self):
        """Two blinks, the second one 0.2 to 0.7 seconds after the first."""
        b = self.blinks()
        return any(BLINK_GAP[0] <= second - first <= BLINK_GAP[1] for first, second in zip(b, b[1:]))

    def waiting(self):
        """A blink just happened: wait a moment, a second one may follow."""
        b = self.blinks()
        return bool(b) and not self.duress() and self.frames[-1][0] - b[-1] < BLINK_GAP[1]


# %% Section 7: Registering a person
def wide_crop(gray, box, margin=0.3):
    """Face plus some background around it (saved to disk; the face is found again at training)."""
    x, y, w, h = box
    mx, my = int(margin * w), int(margin * h)
    y0, y1 = max(0, y - my), min(gray.shape[0], y + h + my)
    x0, x1 = max(0, x - mx), min(gray.shape[1], x + w + mx)
    face = gray[y0:y1, x0:x1]
    return cv2.resize(face, (int(face.shape[1] * 300 / face.shape[0]), 300), interpolation=cv2.INTER_AREA)


def cylinder_shift(t, c, R, angle):
    """Pixel shift that turns a cylinder (centre c, radius R) by 'angle' degrees.
    A point at angle phi on the cylinder is seen at c + R sin(phi); after the turn it comes
    from angle phi - angle. Outside the cylinder the shift fades to zero (no tear)."""
    a = np.radians(angle)
    u = np.clip((t - c) / R, -1, 1)
    src = c + R * np.sin(np.clip(np.arcsin(u) - a, -np.pi / 2, np.pi / 2))   # where each pixel comes from
    edge = np.where(t > c, R * np.cos(a) - R, R - R * np.cos(a))             # shift at the edge
    fade = np.clip(1 - (np.abs(t - c) - R) / R, 0, 1)
    return np.where(np.abs(t - c) <= R, src - t, edge * fade)


def turn_head(gray, box, yaw=0, pitch=0):
    """New view of the face: head turned 'yaw' degrees (left / right) and 'pitch' degrees
    (up / down). Left-right: the face is a vertical cylinder. Up-down: a horizontal one."""
    H, W = gray.shape
    x, y, w, h = box
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    map_x = xs + (cylinder_shift(xs, x + w / 2, 0.55 * w, yaw) if yaw else 0)
    map_y = ys + (cylinder_shift(ys, y + 0.55 * h, 0.7 * h, pitch) if pitch else 0)
    map_x = np.tile(map_x, (H, 1)).astype(np.float32)
    map_y = np.repeat(map_y[:, None], W, axis=1).astype(np.float32)
    return cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def generate_views(faces):
    """GENERATED_TOTAL new views from the registration photos: every angle in
    GENERATED_VIEWS once, each made from a different photo, spread evenly over the
    three steps (normal, smile, turn). So no two views are copies of each other.
    The training also adds mirror, tilt, shift and light to every image."""
    det = load_detector()
    views = []
    for j in range(GENERATED_TOTAL):
        img = faces[(j * len(faces)) // GENERATED_TOTAL]          # spread over all photos
        boxes = detect_faces(img, det, max_width=10_000)
        if not boxes:
            continue
        box = max(boxes, key=lambda b: b[2] * b[3])
        yaw, pitch = GENERATED_VIEWS[j % len(GENERATED_VIEWS)]
        views.append(turn_head(img, box, yaw, pitch))
    return views


def save_person_images(name, faces):
    """New name -> new folder uN. Existing name -> extra photos in that person's folder.
    The real photos are saved as 1.png, 2.png ... and the generated views as gen_1.png ..."""
    names = load_names()
    pid = next((k for k, v in names.items() if v.lower() == name.lower()
                and os.path.isdir(os.path.join(DATA_DIR, k))), None)
    if pid is None:
        ids = [int(d[1:]) for d in person_folders()]
        pid = f"u{max(ids) + 1 if ids else 1}"
        os.makedirs(os.path.join(DATA_DIR, pid))
        names[pid] = name
        save_names(names)
    folder = os.path.join(DATA_DIR, pid)
    for prefix, images in [("", faces), ("gen_", generate_views(faces))]:
        numbers = [int(f[len(prefix):].split(".")[0]) for f in os.listdir(folder)
                   if f.startswith(prefix) and f[len(prefix):].split(".")[0].isdigit()]
        start = max(numbers, default=0) + 1      # after the biggest number, never overwrite
        for i, img in enumerate(images):
            cv2.imwrite(os.path.join(folder, f"{prefix}{start + i}.png"), img)
        print(f"Saved {len(images)} {'generated' if prefix else 'real'} photos of '{name}' in ORL_faces/{pid}")
    return pid


def face_vector(model, face_gray):
    """The face as a unit vector in the LDA space."""
    f = face_to_features(face_gray)[None, :]
    q = model["lda"].transform(model["pca"].transform(model["scaler"].transform(f)))[0]
    return q / np.linalg.norm(q)


def check_register_shot(model, face_gray, ref_vecs, name, names, threshold, lookalike_ok=False):
    """Is this photo really the person being registered?
    Returns (ok, vector, message, look-alike id or None). Rejects the photo when
      1) it is far from the photos already taken in this registration (someone else
         came in front of the camera), or
      2) it matches another registered person better than the threshold
         (skipped when the admin said this person has a twin / look-alike)."""
    vec = face_vector(model, face_gray)
    if ref_vecs:
        ref = np.mean(ref_vecs, axis=0)
        ref /= np.linalg.norm(ref)
        if 1 - float(ref @ vec) > REGISTER_SAME_MAX:
            return False, vec, "This looks like a different person", None
    sims = model["gallery"] @ vec
    best = int(np.argmax(sims))
    other_pid = model["labels"][best]
    other = names.get(other_pid)
    if (other is not None and 1 - sims[best] < threshold and other.lower() != name.lower()
            and not lookalike_ok):
        return False, vec, f"Looks like {other}. Press t if {name} is {other}'s twin", other_pid
    return True, vec, "", None


def look_alikes(model, vecs, pid):
    """Registered people who look very much like the new photos (twins, siblings...).
    Returns {other_pid: distance} for everyone closer than LOOKALIKE_DIST."""
    found = {}
    for vec in vecs:
        dists = 1 - model["gallery"] @ vec
        for label in set(model["labels"]):
            if label == pid:
                continue
            d = float(dists[model["labels"] == label].min())
            if d < LOOKALIKE_DIST:
                found[label] = min(d, found.get(label, 1.0))
    return found


def register_instruction(count):
    done = 0
    for text, n in REGISTER_STEPS:
        done += n
        if count < done:
            return text
    return ""


# %% Section 8: Background workers (recognition and training)
class Recognizer(threading.Thread):
    """Runs detection + recognition on the newest frame, in its own thread, so the
    camera window always shows frames at full speed."""

    def __init__(self, model):
        super().__init__(daemon=True)
        self.model = model
        self.detector = load_detector()
        self.spoof = load_anti_spoof()
        self.deep = load_deep()           # stage 2 (None = DSP only)
        self.yunet = load_yunet()
        self.frame = None                 # newest color frame from the camera
        self.result = {"boxes": [], "labels": [], "dists": [], "margins": [], "deep": [],
                       "live": [], "gray": None, "time": 0.0}
        self.rate = 0.0                   # recognitions per second
        self.lock = threading.Lock()
        self.running = True

    def submit(self, bgr):
        with self.lock:
            self.frame = bgr

    def run(self):
        last = time.time()
        while self.running:
            with self.lock:
                bgr, self.frame = self.frame, None
            if bgr is None:
                time.sleep(0.003)
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            boxes = sorted(detect_faces(gray, self.detector), key=lambda b: b[2] * b[3], reverse=True)
            labels, dists, margins, live = [], [], [], []
            model = self.model                       # may be swapped by the training thread
            deep = deep_check_faces(gray, boxes, self.yunet, self.deep, model)
            for box in boxes:
                label, dist, margin = recognize(model, crop_face(gray, box))
                labels.append(label)
                dists.append(dist)
                margins.append(margin)
                live.append(spoof_check(bgr, self.spoof, box)["live"])
            self.result = {"boxes": boxes, "labels": labels, "dists": dists, "margins": margins,
                           "deep": deep, "live": live, "gray": gray, "time": time.time()}
            now = time.time()
            self.rate = 0.9 * self.rate + 0.1 / max(now - last, 1e-6)
            last = now


def start_training(state):
    def worker():
        try:
            state["new_model"] = train_model()
        except Exception as e:                      # keep the old model if training fails
            print("Training failed:", e)
            state["new_model"] = None
    state["thread"] = threading.Thread(target=worker, daemon=True)
    state["thread"].start()


# %% Section 9: Drawing helpers
def put_label(frame, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (x, y - th - 14), (x + tw + 12, y), color, -1)
    cv2.putText(frame, text, (x + 6, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def put_status(frame, lines):
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 5)
        cv2.putText(frame, line, (12, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)


# %% Section 10: Main loop
def open_camera():
    for index in [CAMERA_INDEX, 0, 1, 2]:          # iPhone can be index 0 on a Mac
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            cap.set(cv2.CAP_PROP_FPS, 30)
            if cap.read()[0]:
                w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Using camera {index} at {w}x{h}")
                return cap
        cap.release()
    raise RuntimeError(
        "Could not open the camera.\n"
        "  1. System Settings > Privacy & Security > Camera: allow Visual Studio Code / Terminal\n"
        "  2. Quit VS Code with Cmd+Q and open it again\n"
        "  3. Close other apps using the camera (Zoom, FaceTime, Photo Booth)\n"
        "  4. Or run from the macOS Terminal app: python3.14 live_camera.py")


def main():
    global THRESHOLD
    model = load_or_train()
    names = load_names()
    cap = open_camera()
    worker = Recognizer(model)
    worker.start()

    window = "Face recognition (DSP)"
    history = deque(maxlen=SMOOTH_RESULTS)
    last_result_time = 0.0
    mode = "recognize"                  # "recognize" | "typing" | "capturing"
    typed_name = ""
    register_name, register_faces, last_shot = None, [], 0.0
    register_vecs, register_msg = [], ""
    twin_of, twin_ok = None, False      # registering a twin: who he looks like, and t was pressed
    total_shots = sum(n for _, n in REGISTER_STEPS)
    training = {"thread": None, "new_model": None}
    fps, t_prev = 0.0, time.time()
    last_check = time.time()            # last look for photos added by the website (app.py)
    blink = BlinkCounter()              # duress signal test: blink twice quickly
    last_face = 0.0                     # last time a face was seen
    twins = load_lookalikes()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received.")
            break
        frame = cv2.flip(frame, 1)                       # mirror view
        worker.submit(frame.copy())                      # a copy: the boxes are drawn on frame below
        res = worker.result                               # newest finished recognition

        # ---------- background training finished? use the new model ----------
        busy_training = training["thread"] is not None and training["thread"].is_alive()
        if training["thread"] is not None and not busy_training:
            if training["new_model"] is not None:
                model = training["new_model"]
                worker.model = model
                names = load_names()
                twins = load_lookalikes()
                history.clear()
                print("New model is active.")
            training["thread"] = None

        # ---------- someone registered on the website? learn the new photos ----------
        if not busy_training and mode == "recognize" and time.time() - last_check > 5:
            last_check = time.time()
            if model["files"] != [rel for _, rel in dataset_files()]:
                print("New photos found (website registration). Training in the background...")
                start_training(training)

        # ---------- capturing photos of a person ----------
        if mode == "capturing":
            if (res["gray"] is not None and len(res["boxes"]) == 1
                    and res["time"] > last_shot + REGISTER_GAP):
                if not res["live"][0]:
                    ok, register_msg = False, "Fake face (photo or screen)"
                elif res["deep"][0] is not None and res["deep"][0]["sunglasses"]:
                    ok, register_msg = False, "Take off your sunglasses"
                else:
                    ok, vec, register_msg, other = check_register_shot(
                        model, crop_face(res["gray"], res["boxes"][0]), register_vecs,
                        register_name, names, THRESHOLD, lookalike_ok=twin_ok)
                    twin_of = other or twin_of
                if ok:
                    register_faces.append(wide_crop(res["gray"], res["boxes"][0]))
                    register_vecs.append(vec)
                last_shot = res["time"]
            for (x, y, w, h) in res["boxes"]:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 3)
            put_status(frame, [f"Registering '{register_name}': {len(register_faces)}/{total_shots}",
                               register_instruction(len(register_faces)),
                               register_msg or "Only one face should be visible   (ESC: cancel)"])
            if len(register_faces) >= total_shots:
                pid = save_person_images(register_name, register_faces)
                similar = set(look_alikes(model, register_vecs, pid)) & set(names)
                if twin_ok and twin_of:
                    similar.add(twin_of)
                similar.discard(pid)
                if similar:                              # twins / look-alikes: stricter decisions
                    mark_lookalikes(pid, similar)
                    print(f"{register_name} looks like: {', '.join(names[o] for o in similar)}")
                start_training(training)
                mode, register_name, register_faces = "recognize", None, []

        # ---------- recognition (also behind the name box while typing) ----------
        else:
            if res["time"] != last_result_time:          # a new result arrived: vote
                last_result_time = res["time"]
                if res["boxes"]:
                    last_face = res["time"]
                    label, dist, margin = res["labels"][0], res["dists"][0], res["margins"][0]
                    blink.update(None if res["deep"][0] is None else res["deep"][0]["eyes"])
                    if blink.closed_now():
                        pass                              # eyes closed (blinking): this frame does not vote
                    elif not res["live"][0]:
                        history.append("fake")
                    else:
                        answer = decide(label, dist, margin, res["deep"][0], THRESHOLD,
                                        is_lookalike(twins, label, res["deep"][0]))
                        history.append(answer if answer in names or answer in ("unsure", "sunglasses") else None)
                elif res["time"] - last_face > 1.0:      # no face for 1 second: the person left
                    history.clear()
                    blink = BlinkCounter()
            for i, ((x, y, w, h), label, dist, margin, deep, live) in enumerate(
                    zip(res["boxes"], res["labels"], res["dists"], res["margins"], res["deep"], res["live"])):
                if i == 0 and history:                    # biggest face: majority vote
                    label = Counter(history).most_common(1)[0][0]
                elif not live:
                    label = "fake"
                else:
                    label = decide(label, dist, margin, deep, THRESHOLD, is_lookalike(twins, label, deep))
                    if label not in names and label not in ("unsure", "sunglasses"):
                        label = None                       # ORL people are not registered
                if label == "fake":
                    color, text = (0, 0, 220), "Fake face (photo / screen)"
                elif label == "unsure":
                    color, text = (0, 140, 255), "Not sure (look-alike)"
                elif label == "sunglasses":
                    color, text = (0, 140, 255), "Take off your sunglasses"
                elif label is None:
                    color, text = (0, 0, 220), f"Unknown  ({dist:.2f})"
                else:
                    color, text = (0, 160, 0), f"{names[label]}  ({dist:.2f})"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                put_label(frame, text, x, y, color)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            if mode == "typing":
                cursor = "_" if int(now * 2) % 2 else " "
                put_status(frame, ["Type the name (English letters), then press Enter",
                                   f"Name: {typed_name}{cursor}",
                                   "An existing name adds more photos to that person.  ESC: cancel"])
            else:
                status = [f"Camera {fps:.0f} FPS  |  recognition {worker.rate:.0f}/s  |  "
                          f"threshold {THRESHOLD:.2f}  |  {len(person_folders())} people",
                          "r: register / add photos   +/-: threshold   q: quit",
                          f"Eyes {blink.level:.2f} x usual (closed above {BLINK_RATIO})  |  blinks: "
                          f"{len(blink.blinks())}" + ("  ->  DOUBLE BLINK (duress)" if blink.duress() else "")]
                if busy_training:
                    status.append("Training the new model in the background...")
                put_status(frame, status)

        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 255:                                   # no key pressed
            continue

        if mode == "typing":
            if key in (13, 10):                          # Enter
                if typed_name.strip():
                    register_name, register_faces, last_shot = typed_name.strip(), [], 0.0
                    register_vecs, register_msg = [], ""
                    twin_of, twin_ok = None, False
                    mode = "capturing"
            elif key == 27:                              # ESC
                mode = "recognize"
            elif key in (8, 127):                        # Backspace / Delete
                typed_name = typed_name[:-1]
            elif 32 <= key <= 126 and len(typed_name) < 20:
                typed_name += chr(key)
            continue

        if mode == "capturing":
            if key == 27:
                mode, register_name, register_faces = "recognize", None, []
            elif key == ord("t") and twin_of:            # yes, a twin of that person
                twin_ok, register_msg = True, f"Twin of {names.get(twin_of, twin_of)}: OK"
            continue

        if key in (ord("q"), 27):
            break
        if key in (ord("+"), ord("=")):
            THRESHOLD = min(1.0, THRESHOLD + 0.02)
        if key in (ord("-"), ord("_")):
            THRESHOLD = max(0.02, THRESHOLD - 0.02)
        if key == ord("r"):
            if busy_training:
                print("Wait until the current training finishes.")
            else:
                mode, typed_name = "typing", ""

    worker.running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
