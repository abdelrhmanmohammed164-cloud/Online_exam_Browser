# ======================================================================
# Face Recognition using Digital Signal Processing (DSP)
#
# An image is a 2D signal: every pixel is a sample at position (x, y).
# The 1D tools from the course (filters, convolution, FFT, DCT, wavelets)
# apply directly to images.
#
# Sections
#   1. Imports and settings
#   2. Load and display the dataset          (sampling, quantization)
#   3. Train / validation / test split
#   4. The image in the frequency domain      (2D DFT / FFT)
#   5. Preprocessing                          (anti-aliasing, low/high-pass filters)
#   6. Feature extraction                     (DCT, energy compaction, wavelets, Gabor)
#   7. Classifiers
#   8. Hyperparameter search (4-fold cross-validation)
#   9. Final training and test evaluation
#  10. Recognize a new image and save the model
#  11. Is the result stable? (10 different random splits)
#  12. Smile, glasses, lighting: per-condition test (Yale)
#
# How to run in VS Code
#   - Whole file: terminal ->  python3 face_recognition_dsp.py
#   - One section: click "Run Cell" above any "# %%" line
# The ORL_faces folder must be next to this file.
# Every figure is also saved to the "figures" folder.
# Close each figure window to let the script continue.
# ======================================================================


# %% Section 1: Imports and settings
# ======================================================================
# SECTION 1: IMPORTS AND SETTINGS
# ======================================================================
# numpy      : array operations (an image is a 2D array)
# cv2        : reading images, resizing, ready-made filters
# scipy.fft  : DCT
# pywt       : wavelet transform
# sklearn    : classifiers and accuracy
# matplotlib : plots

import os
import itertools
import pickle

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy.fft import dctn, idctn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Folder of this file, so the data is found no matter where we run from
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:                 # Jupyter / VS Code interactive window
    BASE_DIR = os.getcwd()

# Datasets to use. Each folder holds one sub-folder per person.
#   ["ORL_faces"]                 -> 40 people
#   ["Yale_faces"]                -> 15 people
#   ["ORL_faces", "Yale_faces"]   -> 55 people together (default)
DATASETS = ["ORL_faces", "Yale_faces"]
DATA_DIRS = [os.path.join(BASE_DIR, d) for d in DATASETS]
FIG_DIR = os.path.join(BASE_DIR, "figures")
MODEL_PATH = os.path.join(BASE_DIR, "face_model.pkl")
os.makedirs(FIG_DIR, exist_ok=True)

for d in DATA_DIRS:
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Dataset folder not found: {d}")

IMG_H, IMG_W = 112, 92    # ORL image size (height x width)
SEED = 42                 # fixed seed so the random split is reproducible


def show(name):
    """Save the current figure to the figures folder, then display it."""
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=150, bbox_inches="tight")
    plt.show()


# %% Section 2: Load and display the dataset
# ======================================================================
# SECTION 2: LOAD AND DISPLAY THE DATASET
# ======================================================================
# ORL (AT&T) Faces: 40 people (folders u1..u40), 10 images each.
# Yale Faces: 15 people (yale01..yale15), 11 images each, one per condition
# (normal, happy, sad, surprised, sleepy, wink, glasses, noglasses,
# centerlight, leftlight, rightlight). Cropped to the ORL framing, 92 x 112.
# Each image is grayscale, 92 x 112 pixels, values 0 (black) to 255 (white).
# DSP view: the image was sampled in space (92 x 112 samples) and
# quantized to 256 levels (8 bits).

import re


def natural_key(name):
    """Sort 'u2' before 'u10' (numbers inside names compared as numbers)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def load_dataset(roots):
    """Return all images, the person label of each image, and its file path."""
    images, labels, paths = [], [], []
    for root in roots:
        for person in sorted(os.listdir(root), key=natural_key):
            folder = os.path.join(root, person)
            if not os.path.isdir(folder):
                continue
            for fname in sorted(os.listdir(folder), key=natural_key):
                img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
                if img is None:          # skip files that are not images
                    continue
                images.append(cv2.resize(img, (IMG_W, IMG_H)) if img.shape != (IMG_H, IMG_W) else img)
                labels.append(person)
                paths.append(os.path.join(folder, fname))
    return np.array(images), np.array(labels), np.array(paths)


images, labels, paths = load_dataset(DATA_DIRS)
people = sorted(np.unique(labels), key=natural_key)
print("Number of images :", len(images))
print("Number of people :", len(np.unique(labels)))
print("Image size       :", images[0].shape, "| dtype:", images[0].dtype)

# First image of the first 10 people
fig, axes = plt.subplots(1, 10, figsize=(16, 2.5))
for ax, person in zip(axes, people[:10]):
    idx = np.where(labels == person)[0][0]
    ax.imshow(images[idx], cmap="gray")
    ax.set_title(person)
    ax.axis("off")
show("01_sample_people")

# All images of the same person
idxs = np.where(labels == people[0])[0]
fig, axes = plt.subplots(1, len(idxs), figsize=(1.6 * len(idxs), 2.5))
for ax, idx in zip(axes, idxs):
    ax.imshow(images[idx], cmap="gray")
    ax.set_title(os.path.splitext(os.path.basename(paths[idx]))[0], fontsize=8)
    ax.axis("off")
plt.suptitle(f"All {len(idxs)} images of person {people[0]}")
show("02_one_person")


# %% Section 3: Train / validation / test split
# ======================================================================
# SECTION 3: TRAIN / VALIDATION / TEST SPLIT
# ======================================================================
# Per person: 6 train / 2 validation / the rest test.
# ORL: 240 / 80 / 80 images.  Yale: 90 / 30 / 45.  Both: 330 / 110 / 125.
#   train      : the model learns from it
#   validation : used to choose the settings (features, filter, classifier)
#   test       : used ONCE at the end to report the final accuracy
# The split is stratified: every person appears in all three parts.

def split_per_person(images, labels, n_train=6, n_val=2):
    """6 train, 2 validation, and the rest (2 for ORL, 3 for Yale) for test."""
    rng = np.random.default_rng(SEED)
    tr, va, te = [], [], []
    for person in np.unique(labels):
        idx = np.where(labels == person)[0]   # indices of this person's images
        rng.shuffle(idx)
        tr += list(idx[:n_train])
        va += list(idx[n_train:n_train + n_val])
        te += list(idx[n_train + n_val:])
    return (images[tr], labels[tr]), (images[va], labels[va]), (images[te], labels[te]), np.array(te)


(X_train, y_train), (X_val, y_val), (X_test, y_test), test_idx = split_per_person(images, labels)
print(f"Train: {len(y_train)} | Validation: {len(y_val)} | Test: {len(y_test)}")


# %% Section 4: The image in the frequency domain (2D FFT)
# ======================================================================
# SECTION 4: THE IMAGE IN THE FREQUENCY DOMAIN (2D FFT)
# ======================================================================
# Low frequencies (center after fftshift): slow changes, overall face shape, lighting.
# High frequencies (edges of the plot): fast changes, edges, fine details, noise.
# We plot log(1 + |F|) because the DC value is much larger than the rest.
# Most of the energy sits in the center; Section 6 builds on that.

img = images[0].astype(np.float64)
F = np.fft.fft2(img)                 # 2D DFT
F_shift = np.fft.fftshift(F)         # move zero frequency to the center
magnitude = np.log1p(np.abs(F_shift))

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(img, cmap="gray");       axes[0].set_title("Image (spatial domain)")
axes[1].imshow(magnitude, cmap="gray"); axes[1].set_title("log |FFT| (frequency domain)")
for ax in axes:
    ax.axis("off")
show("03_fft_spectrum")


# %% Section 5: Preprocessing
# ======================================================================
# SECTION 5: PREPROCESSING
# ======================================================================
# 5.1 Resize with anti-aliasing
#     Shrinking an image is downsampling. Without a low-pass filter first,
#     high frequencies fold back as aliasing. Gaussian blur = low-pass.
# 5.2 Histogram equalization
#     Spreads pixel values over 0..255 to improve contrast.
# 5.3 Homomorphic filter (illumination correction)
#     image = illumination (low freq) x reflectance (high freq)
#     log turns the product into a sum, so a filter can separate them:
#     log -> FFT -> high-emphasis filter H(u,v) -> inverse FFT -> exp
#     H reduces low frequencies (gamma_l = 0.5) and boosts high ones (gamma_h = 1.5).
#     Multiplying by H in frequency = convolution in space.

def to_standard_size(img):
    """Grayscale + resize to 92x112, with a low-pass filter before shrinking."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape[0] > IMG_H or img.shape[1] > IMG_W:
        scale = max(img.shape[0] / IMG_H, img.shape[1] / IMG_W)
        img = cv2.GaussianBlur(img, (0, 0), 0.5 * scale)   # anti-aliasing low-pass
    return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


def homomorphic_filter(img, d0=15, gamma_l=0.5, gamma_h=1.5):
    f = np.log1p(img.astype(np.float64))                 # 1) log
    F = np.fft.fftshift(np.fft.fft2(f))                  # 2) FFT

    rows, cols = img.shape                               # 3) build H(u, v)
    u = np.arange(rows) - rows / 2
    v = np.arange(cols) - cols / 2
    V, U = np.meshgrid(v, u)
    D2 = U ** 2 + V ** 2                                 # squared distance from center
    H = (gamma_h - gamma_l) * (1 - np.exp(-D2 / (2 * d0 ** 2))) + gamma_l

    g = np.real(np.fft.ifft2(np.fft.ifftshift(H * F)))   # 4) inverse FFT
    out = np.expm1(g)                                    # 5) exp
    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8), H


def preprocess(img, mode):
    """mode: 'none', 'histeq' or 'homomorphic'. Returns an image scaled to 0..1."""
    img = to_standard_size(img)
    if mode == "histeq":
        img = cv2.equalizeHist(img)
    elif mode == "homomorphic":
        img = cv2.equalizeHist(homomorphic_filter(img)[0])
    return img.astype(np.float64) / 255.0

# Compare the preprocessing modes on one image
sample = images[25]
_, H = homomorphic_filter(sample)

fig, axes = plt.subplots(1, 4, figsize=(13, 4))
axes[0].imshow(preprocess(sample, "none"), cmap="gray");        axes[0].set_title("Original")
axes[1].imshow(preprocess(sample, "histeq"), cmap="gray");      axes[1].set_title("Histogram equalization")
axes[2].imshow(preprocess(sample, "homomorphic"), cmap="gray"); axes[2].set_title("Homomorphic + histeq")
axes[3].imshow(H, cmap="viridis");                              axes[3].set_title("Filter H(u,v)")
for ax in axes:
    ax.axis("off")
show("04_preprocessing")

# Aliasing demo: shrink an image 4x with and without a low-pass filter
big = cv2.resize(images[0], (IMG_W * 4, IMG_H * 4), interpolation=cv2.INTER_CUBIC)

# add very thin diagonal stripes (high frequency, period about 4.6 pixels)
yy, xx = np.indices(big.shape)
stripes = 35 * np.cos(2 * np.pi * (xx + yy) / 4.6)
big = np.clip(big.astype(np.float64) + stripes, 0, 255).astype(np.uint8)

no_filter = big[::4, ::4]               # direct downsampling
with_filter = to_standard_size(big)     # low-pass, then downsample
# Without the filter the thin stripes become wide false stripes (aliasing).
# With the filter they disappear, because the low-pass removed them first.

fig, axes = plt.subplots(1, 2, figsize=(7, 4))
axes[0].imshow(no_filter, cmap="gray");   axes[0].set_title("Without anti-aliasing")
axes[1].imshow(with_filter, cmap="gray"); axes[1].set_title("With Gaussian low-pass")
for ax in axes:
    ax.axis("off")
show("05_aliasing")


# %% Section 6: Feature extraction (DCT, DWT and Gabor)
# ======================================================================
# SECTION 6: FEATURE EXTRACTION (DCT, DWT AND GABOR)
# ======================================================================
# An image has 92 x 112 = 10,304 values. We summarize the face in a few numbers.
#
# 6.1 DCT (Discrete Cosine Transform)
#     Writes the image as a sum of cosines. Energy compaction: most of the
#     energy is in a few low-frequency coefficients (top-left corner), the same
#     reason JPEG uses the DCT. A zigzag scan orders coefficients from low to
#     high frequency; we keep the first N.

def zigzag_indices(h, w):
    """(row, col) positions ordered from low to high frequency, like JPEG."""
    return sorted(((i, j) for i in range(h) for j in range(w)),
                  key=lambda p: (p[0] + p[1], p[1] if (p[0] + p[1]) % 2 else p[0]))


ZIGZAG = zigzag_indices(IMG_H, IMG_W)


def dct_features(img, n_coeffs):
    C = dctn(img, norm="ortho")            # 2D DCT
    rows, cols = zip(*ZIGZAG[:n_coeffs])   # first N positions in zigzag order
    return C[list(rows), list(cols)]       # feature vector of length N


# Example: zigzag order in a small 4x4 matrix
demo = np.zeros((4, 4), dtype=int)
for k, (i, j) in enumerate(zigzag_indices(4, 4)):
    demo[i, j] = k
print("Zigzag order in a 4x4 matrix:")
print(demo)

# 1) Where is the energy?
p = preprocess(images[0], "none")
C = dctn(p, norm="ortho")

energy = np.array([C[i, j] ** 2 for i, j in ZIGZAG])
cumulative = np.cumsum(energy) / energy.sum()
for n in [16, 64, 200, 1000]:
    print(f"First {n:5d} coefficients hold {cumulative[n - 1] * 100:.2f}% of the image energy")

# 2) Rebuild the image from the first N coefficients only (inverse DCT)
ns = [16, 64, 200, 1000]
fig, axes = plt.subplots(1, len(ns) + 2, figsize=(16, 3.5))
axes[0].imshow(p, cmap="gray");                   axes[0].set_title("Original")
axes[1].imshow(np.log1p(np.abs(C)), cmap="gray"); axes[1].set_title("log |DCT|")
for ax, n in zip(axes[2:], ns):
    mask = np.zeros_like(C)
    rows, cols = zip(*ZIGZAG[:n])
    mask[list(rows), list(cols)] = 1
    ax.imshow(idctn(C * mask, norm="ortho"), cmap="gray")
    ax.set_title(f"{n} coefficients")
for ax in axes:
    ax.axis("off")
show("06_dct_reconstruction")
# 6.2 DWT (Discrete Wavelet Transform)
#     Low-pass and high-pass filters on rows and columns, then downsampling by 2,
#     give 4 sub-bands: LL (smooth small copy), LH, HL, HH (edges).
#     Repeating on LL: level 2 -> 644, level 3 -> 168, level 4 -> 42 features.
#     Haar: low-pass = average of neighbours, high-pass = their difference.
#     DCT says WHICH frequencies exist; wavelets also say WHERE they are.

def dwt_features(img, level):
    LL = img
    for _ in range(level):
        LL, (LH, HL, HH) = pywt.dwt2(LL, "haar")   # split into 4 sub-bands
    return LL.ravel()                              # flatten to a vector


# Show the 4 sub-bands after one level
LL, (LH, HL, HH) = pywt.dwt2(p, "haar")
fig, axes = plt.subplots(1, 4, figsize=(11, 3.5))
for ax, band, name in zip(axes, [LL, LH, HL, HH], ["LL", "LH", "HL", "HH"]):
    ax.imshow(band, cmap="gray")
    ax.set_title(f"{name}  {band.shape}")
    ax.axis("off")
show("07_dwt_subbands")

for lvl in [2, 3, 4]:
    print(f"Level {lvl}: number of features = {len(dwt_features(p, lvl))}")
# 6.3 Gabor filter bank (best method in this project)
#     Gabor filter = sinusoid x Gaussian = a 2D band-pass filter tuned to one
#     frequency (wavelength lambda) AND one orientation (theta).
#     Bank of 40 filters: 5 wavelengths x 8 orientations. Convolve the image
#     with each one; each output map shows where lines of that frequency and
#     direction are (eyes and brows are horizontal, the nose is vertical...).
#     Each filter is a quadrature pair (cosine + sine); we keep the magnitude
#     sqrt(real^2 + imag^2), which is insensitive to small shifts (an envelope).
#     Each 112x92 map is low-passed then downsampled by 8 (anti-aliasing again)
#     -> 14x12 = 168 values; 40 x 168 = 6,720 features.

GABOR_WAVELENGTHS = [4, 5.66, 8, 11.3, 16]      # 5 scales (pixels per cycle)
GABOR_ORIENTATIONS = 8                          # 0, 22.5, 45, ... 157.5 degrees

GABOR_BANK = []
for lam in GABOR_WAVELENGTHS:
    for k in range(GABOR_ORIENTATIONS):
        theta = k * np.pi / GABOR_ORIENTATIONS
        sigma = 0.56 * lam                       # Gaussian width follows the wavelength
        real = cv2.getGaborKernel((31, 31), sigma, theta, lam, 1.0, 0, ktype=cv2.CV_64F)
        imag = cv2.getGaborKernel((31, 31), sigma, theta, lam, 1.0, np.pi / 2, ktype=cv2.CV_64F)
        GABOR_BANK.append((real, imag))


def gabor_maps(img):
    """Magnitude response of every filter in the bank (40 maps of 112x92)."""
    maps = []
    for real, imag in GABOR_BANK:
        r = cv2.filter2D(img, -1, real)          # 2D convolution
        i = cv2.filter2D(img, -1, imag)
        maps.append(np.hypot(r, i))              # magnitude = sqrt(r^2 + i^2)
    return maps


def gabor_features(img, step=8):
    feats = []
    for mag in gabor_maps(img):
        mag = cv2.GaussianBlur(mag, (0, 0), step / 2)[::step, ::step]   # low-pass, then downsample
        mag = (mag - mag.mean()) / (mag.std() + 1e-8)                    # normalize each map
        feats.append(mag.ravel())
    return np.concatenate(feats)


print("Number of filters :", len(GABOR_BANK))
print("Feature length    :", len(gabor_features(p)))

# The filters: one row per wavelength, one column per orientation (real part)
fig, axes = plt.subplots(len(GABOR_WAVELENGTHS), GABOR_ORIENTATIONS, figsize=(10, 6.5))
for idx, (real, _) in enumerate(GABOR_BANK):
    ax = axes[idx // GABOR_ORIENTATIONS, idx % GABOR_ORIENTATIONS]
    ax.imshow(real, cmap="gray")
    ax.axis("off")
plt.suptitle("Gabor filter bank: 5 wavelengths (rows) x 8 orientations (columns)")
show("08_gabor_bank")

# Responses of one wavelength (lambda = 8) in the 8 directions
maps = gabor_maps(p)
fig, axes = plt.subplots(1, 9, figsize=(16, 2.6))
axes[0].imshow(p, cmap="gray"); axes[0].set_title("Face")
for k in range(GABOR_ORIENTATIONS):
    axes[k + 1].imshow(maps[2 * GABOR_ORIENTATIONS + k], cmap="inferno")
    axes[k + 1].set_title(f"{k * 180 // GABOR_ORIENTATIONS} deg")
for ax in axes:
    ax.axis("off")
show("09_gabor_responses")
# 6.4 extract(images, cfg) returns one feature vector per image (one row each).
#     cfg keys: prep (preprocessing), feature ('dct', 'dwt' or 'gabor'),
#               n (number of DCT coefficients or DWT levels), clf (classifier)

def extract(images, cfg):
    feats = []
    for img in images:
        p = preprocess(img, cfg["prep"])
        if cfg["feature"] == "dct":
            feats.append(dct_features(p, cfg["n"]))
        elif cfg["feature"] == "dwt":
            feats.append(dwt_features(p, cfg["n"]))
        else:
            feats.append(gabor_features(p, cfg["n"]))
    return np.array(feats)


example_cfg = {"feature": "dct", "n": 64, "prep": "histeq", "clf": "svm"}
print("Train feature matrix shape:", extract(X_train, example_cfg).shape)


# %% Section 7: Classifiers
# ======================================================================
# SECTION 7: CLASSIFIERS
# ======================================================================
# 1nn_euclid : nearest training image by Euclidean distance (no real training)
# 1nn_cosine : nearest by angle between vectors (ignores overall brightness)
# svm        : linear SVM learns hyperplanes between people. StandardScaler first,
#              so large features (like the DC coefficient) do not dominate.

def make_classifier(name):
    if name == "1nn_euclid":
        return KNeighborsClassifier(n_neighbors=1, metric="euclidean")
    if name == "1nn_cosine":
        return KNeighborsClassifier(n_neighbors=1, metric="cosine")
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    raise ValueError(name)


# Quick test: train on train, measure on validation
model = make_classifier(example_cfg["clf"])
model.fit(extract(X_train, example_cfg), y_train)
acc = accuracy_score(y_val, model.predict(extract(X_val, example_cfg)))
print(f"Validation accuracy with {example_cfg}: {acc:.3f}")


# %% Section 8: Hyperparameter search with cross-validation
# ======================================================================
# SECTION 8: HYPERPARAMETER SEARCH WITH CROSS-VALIDATION
# ======================================================================
# Try every combination (90 in total):
#   3 preprocessing modes x 3 classifiers x (6 DCT sizes + 3 DWT levels + Gabor)
# Features are computed once per (feature, n, prep) and reused by the 3 classifiers.
# Each one is scored with 4-fold cross-validation on train + validation
# (320 images, 2 per person in each fold): train on 3 folds, validate on the
# 4th, repeat 4 times, average. More reliable than one 80-image validation set.
# The test set is not used.
# Ties are broken by the smaller feature vector. Takes about a minute.

def feature_size(cfg):
    if cfg["feature"] == "dct":
        return cfg["n"]
    if cfg["feature"] == "dwt":
        return len(dwt_features(np.zeros((IMG_H, IMG_W)), cfg["n"]))
    return len(GABOR_BANK) * ((IMG_H + cfg["n"] - 1) // cfg["n"]) * ((IMG_W + cfg["n"] - 1) // cfg["n"])


feature_settings = ([("dct", n) for n in [16, 32, 64, 100, 144, 200]] +
                    [("dwt", lvl) for lvl in [2, 3, 4]] +
                    [("gabor", 8)])

X_trainval = np.concatenate([X_train, X_val])    # 320 images, 8 per person
y_trainval = np.concatenate([y_train, y_val])
folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED).split(X_trainval, y_trainval))

results = []
for prep in ["none", "histeq", "homomorphic"]:
    for feature, n in feature_settings:
        base = {"feature": feature, "n": n, "prep": prep}
        F = extract(X_trainval, base)                                    # computed once
        for clf in ["1nn_euclid", "1nn_cosine", "svm"]:
            fold_accs = []
            for tr_idx, va_idx in folds:
                model = make_classifier(clf)
                model.fit(F[tr_idx], y_trainval[tr_idx])                 # train on 3 folds
                fold_accs.append(accuracy_score(y_trainval[va_idx],      # validate on the 4th
                                                model.predict(F[va_idx])))
            results.append((np.mean(fold_accs), dict(base, clf=clf)))

results.sort(key=lambda r: (-r[0], feature_size(r[1])))
print("Top 10 configurations (4-fold cross-validation accuracy):\n")
for acc, cfg in results[:10]:
    print(f"{acc:.3f}  {cfg['feature']:5s} n={cfg['n']:<4d} prep={cfg['prep']:12s} clf={cfg['clf']}")

best_val_acc, best_cfg = results[0]
print(f"\nChosen configuration: {best_cfg}  (cross-validation accuracy = {best_val_acc:.3f})")

# Validation accuracy vs. number of DCT coefficients
plt.figure(figsize=(8, 4.5))
for prep in ["none", "histeq", "homomorphic"]:
    for clf in ["1nn_euclid", "svm"]:
        pts = sorted((c["n"], a) for a, c in results
                     if c["feature"] == "dct" and c["prep"] == prep and c["clf"] == clf)
        xs, ys = zip(*pts)
        plt.plot(xs, ys, marker="o", label=f"{prep} / {clf}")
plt.xlabel("Number of DCT coefficients")
plt.ylabel("Cross-validation accuracy")
plt.title("Cross-validation accuracy vs. number of DCT coefficients")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
show("10_val_accuracy_vs_dct")
# Note: accuracy does not keep rising with more coefficients and often drops.
# High frequencies carry small details and noise that change between images of
# the same person. The stable face shape lives in the low frequencies.


# %% Section 9: Final training and test evaluation
# ======================================================================
# SECTION 9: FINAL TRAINING AND TEST EVALUATION
# ======================================================================
# 1. Merge train + validation (8 images per person = 320) and retrain.
# 2. Evaluate on the test set ONCE. This is the number for the report.
# Confusion matrix: rows = true person, columns = predicted person.
# Anything off the diagonal is a mistake.

# X_trainval / y_trainval (320 images) were built in Section 8
final_model = make_classifier(best_cfg["clf"])
final_model.fit(extract(X_trainval, best_cfg), y_trainval)

y_pred = final_model.predict(extract(X_test, best_cfg))
test_acc = accuracy_score(y_test, y_pred)
print(f"TEST accuracy = {test_acc:.3f}  ({(y_pred == y_test).sum()} correct out of {len(y_test)})")

wrong = [(str(t), str(p)) for t, p in zip(y_test, y_pred) if t != p]
print("Mistakes (true -> predicted):", wrong)

cm = confusion_matrix(y_test, y_pred, labels=people)

plt.figure(figsize=(9, 8))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion matrix (test set)")
plt.xlabel("Predicted person")
plt.ylabel("True person")
plt.xticks(range(len(people)), people, rotation=90, fontsize=7)
plt.yticks(range(len(people)), people, fontsize=7)
plt.colorbar()
show("11_confusion_matrix")

# Test examples: green = correct, red = wrong (mistakes shown first)
order = [i for i in range(len(y_test)) if y_test[i] != y_pred[i]] + \
        [i for i in range(len(y_test)) if y_test[i] == y_pred[i]]
fig, axes = plt.subplots(2, 6, figsize=(13, 5.5))
for ax, i in zip(axes.ravel(), order[:12]):
    ax.imshow(X_test[i], cmap="gray")
    ok = y_test[i] == y_pred[i]
    ax.set_title(f"true {y_test[i]}\npred {y_pred[i]}", color="green" if ok else "red", fontsize=9)
    ax.axis("off")
plt.tight_layout()
show("12_test_examples")


# %% Section 10: Recognize a new image and save the model
# ======================================================================
# SECTION 10: RECOGNIZE A NEW IMAGE AND SAVE THE MODEL
# ======================================================================
# The model and its settings are saved to face_model.pkl.
# predict_person(path):
#   - small image (already a cropped face, like ORL): used as is
#   - large photo: the face is detected with OpenCV's Haar cascade and cropped
#   - then the same pipeline: preprocessing -> features -> classifier
# The model only knows the 40 people it was trained on; for anyone else it
# returns the closest of them.

with open(MODEL_PATH, "wb") as f:
    pickle.dump({"model": final_model, "cfg": best_cfg}, f)
print("Model saved to", MODEL_PATH)


def crop_face(img_gray):
    if img_gray.shape[0] <= 2 * IMG_H and img_gray.shape[1] <= 2 * IMG_W:
        return img_gray                      # already a cropped face
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(img_gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return img_gray
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])   # largest face
    pad_h, pad_w = int(0.15 * h), int(0.05 * w)          # widen to match ORL framing
    y0, y1 = max(0, y - pad_h), min(img_gray.shape[0], y + h + pad_h)
    x0, x1 = max(0, x - pad_w), min(img_gray.shape[1], x + w + pad_w)
    return img_gray[y0:y1, x0:x1]


def predict_person(image_path, model_path=MODEL_PATH):
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)
    img = crop_face(img)
    feat = extract([img], bundle["cfg"])
    return bundle["model"].predict(feat)[0]

# Try it: change the path to any image you want
test_path = paths[test_idx[0]]          # an image from the test set
person = predict_person(test_path)
print("Predicted person:", person)

plt.figure(figsize=(3, 3.5))
plt.imshow(cv2.imread(test_path, cv2.IMREAD_GRAYSCALE), cmap="gray")
plt.title(f"Predicted: {person}")
plt.axis("off")
show("13_prediction")
# To make the model recognize you:
#   1. Create a folder ORL_faces/u41
#   2. Put 10 frontal photos of your face in it (plain background, similar lighting)
#   3. Best: crop the face and save it as grayscale 92 x 112
#   4. Run the whole file again; the model will train on 41 people


# %% Section 11: Is the result stable? (10 random splits)
# ======================================================================
# SECTION 11: IS THE RESULT STABLE? (10 RANDOM SPLITS)
# ======================================================================
# The test set has only 80 images, so each mistake costs 1.25%.
# To check the improvement is real, repeat on 10 different random splits
# (8 train / 2 test per person) and compare the baseline (DWT) with the
# chosen method. Report the mean accuracy over the 10 splits.
# Never keep changing the model until the test set gives 100%: that tunes
# the model on the test set and the number is no longer honest.

compare = {
    "Baseline (DWT-3 + homomorphic + SVM)": {"feature": "dwt", "n": 3, "prep": "homomorphic", "clf": "svm"},
    f"Chosen ({best_cfg['feature']} + {best_cfg['prep']} + {best_cfg['clf']})": best_cfg,
}

for name, cfg in compare.items():
    F_all = extract(images, cfg)                 # features of all 400 images
    accs = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        tr, te = [], []
        for person in np.unique(labels):
            idx = np.where(labels == person)[0]
            rng.shuffle(idx)
            tr += list(idx[:8])
            te += list(idx[8:])
        model = make_classifier(cfg["clf"]).fit(F_all[tr], labels[tr])
        accs.append(accuracy_score(labels[te], model.predict(F_all[te])))
    accs = np.array(accs) * 100
    print(f"{name}")
    print(f"   mean {accs.mean():.2f}%  min {accs.min():.2f}%  max {accs.max():.2f}%  "
          f"(100% on {int((accs == 100).sum())} of 10 splits)\n")


# %% Section 12: Smile, glasses, lighting: per-condition test (Yale)
# ======================================================================
# SECTION 12: SMILE, GLASSES, LIGHTING: PER-CONDITION TEST (YALE)
# ======================================================================
# Question: if a person is registered without smiling, is he recognized when he smiles?
# Yale has every person in every condition, so:
#   train : only the "plain" Yale photos (normal, noglasses, centerlight)
#           + all ORL photos if ORL is used
#   test  : each of the 8 other conditions separately
#           (happy, sad, surprised, sleepy, wink, glasses, leftlight, rightlight)
# Runs only when Yale_faces is in DATASETS.

if any(os.path.basename(d) == "Yale_faces" for d in DATA_DIRS):
    plain = ["normal", "noglasses", "centerlight"]
    condition = np.array([os.path.splitext(os.path.basename(p))[0] for p in paths])
    is_yale = np.array([os.path.basename(os.path.dirname(os.path.dirname(p))) == "Yale_faces" for p in paths])
    train_mask = ~is_yale | np.isin(condition, plain)
    test_mask = is_yale & ~np.isin(condition, plain)
    test_conditions = ["happy", "sad", "surprised", "sleepy", "wink", "glasses", "leftlight", "rightlight"]

    per_condition = {}
    for name, cfg in compare.items():
        F_all = extract(images, cfg)
        model = make_classifier(cfg["clf"]).fit(F_all[train_mask], labels[train_mask])
        pred = model.predict(F_all[test_mask])
        correct = pred == labels[test_mask]
        conds = condition[test_mask]
        per_condition[name] = [100 * correct[conds == c].mean() for c in test_conditions]
        print(f"{name}: {100 * correct.mean():.1f}% correct on all 8 conditions")

    print(f"\n{'condition':12s}" + "".join(f"{n.split(' (')[0]:>12s}" for n in per_condition))
    for i, c in enumerate(test_conditions):
        print(f"{c:12s}" + "".join(f"{v[i]:11.0f}%" for v in per_condition.values()))

    x = np.arange(len(test_conditions))
    width = 0.38
    plt.figure(figsize=(10, 4.5))
    for k, (name, vals) in enumerate(per_condition.items()):
        plt.bar(x + (k - 0.5) * width, vals, width, label=name)
    plt.xticks(x, test_conditions)
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 105)
    plt.title("Trained on plain photos only: accuracy per condition (Yale)")
    plt.legend(fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    show("14_yale_conditions")
else:
    print("Yale_faces is not in DATASETS, section skipped.")
