"""
Generates extra training photos for the model's weak points, from our own labelled photos:

  1. Edge crops: the photo is cut so only 10-50% of the phone is left at the edge of
     the frame (the box is cut with it). Teaches small parts of a phone.
  2. Pasted phones: a phone is cut out of a labelled photo, turned (sideways or at an
     angle), resized, sometimes motion-blurred, and pasted onto one of our no-phone
     photos, sometimes partly outside the frame. Teaches sideways, small and moving
     phones in other places.

Only photos from the TRAINING split are used, so the validation photos stay unseen.
The generated photos go to to_label_synth/phone with labels in labels_synthetic.zip;
prepare_dataset.py puts them in training only (never in validation).

Run from the project_monitor folder:
    python training/generate_synthetic.py
"""

import glob
import os
import random
import shutil
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_dataset as P  # noqa: E402

ROOT = P.ROOT
OUT = os.path.join(P.LABELS, "to_label_synth")
ZIP = os.path.join(P.LABELS, "labels_synthetic.zip")
random.seed(7)
np.random.seed(7)


def yolo_to_px(line, W, H):
    _, cx, cy, w, h = map(float, line.split())
    return (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H


def px_to_yolo(x, y, w, h, W, H):
    return f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"


def clip_box(x, y, w, h, x0, y0, x1, y1):
    """Part of the box inside the window (x0,y0)-(x1,y1), in window coordinates."""
    a, b = max(x, x0), max(y, y0)
    c, d = min(x + w, x1), min(y + h, y1)
    if c - a < 4 or d - b < 4:
        return None
    return a - x0, b - y0, c - a, d - b


def train_photos():
    """(path, [phone boxes in pixels]) for phone photos, and paths of no-phone photos, training split only."""
    labels = P.load_labels()
    split = lambda i: "val" if (i // 10) % 5 == 0 else "train"
    phones, empties = [], []
    for folder in P.batches():
        if "synth" in folder:
            continue
        for group in ("phone", "no_phone"):
            for i, p in enumerate(sorted(glob.glob(os.path.join(folder, group, "*.jpg")))):
                if split(i) != "train":
                    continue
                stem = os.path.splitext(os.path.basename(p))[0]
                if group == "no_phone":
                    empties.append(p)
                elif labels.get(stem):
                    phones.append((p, labels[stem].splitlines()))
    return phones, empties


def edge_crop(img, box):
    """Cut the frame so only 10-50% of the phone stays at one edge."""
    H, W = img.shape[:2]
    x, y, w, h = box
    keep = random.uniform(0.10, 0.50)
    side = random.choice(["left", "right", "top", "bottom"])
    if side == "left":      # phone cut by the left edge of the new frame
        x0, y0, x1, y1 = int(x + w * (1 - keep)), 0, W, H
    elif side == "right":
        x0, y0, x1, y1 = 0, 0, int(x + w * keep), H
    elif side == "top":
        x0, y0, x1, y1 = 0, int(y + h * (1 - keep)), W, H
    else:
        x0, y0, x1, y1 = 0, 0, W, int(y + h * keep)
    if (x1 - x0) < W * 0.4 or (y1 - y0) < H * 0.4:
        return None
    b = clip_box(x, y, w, h, x0, y0, x1, y1)
    if not b:
        return None
    return img[y0:y1, x0:x1].copy(), b


def motion_blur(img, k):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    angle = random.uniform(0, 180)
    M = cv2.getRotationMatrix2D((k / 2, k / 2), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    return cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))


def paste_phone(phone_img, box, background):
    """Cut the phone out, turn/resize/blur it, paste it on a no-phone photo."""
    x, y, w, h = map(int, box)
    pad = 4
    crop = phone_img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    if crop.size == 0 or min(crop.shape[:2]) < 12:
        return None
    # turn: mostly sideways (90 / 270), sometimes a small or large angle
    r = random.random()
    if r < 0.5:
        crop = cv2.rotate(crop, random.choice([cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]))
        angle = random.uniform(-15, 15)
    else:
        angle = random.uniform(-40, 40)
    ch, cw = crop.shape[:2]
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(ch * sin + cw * cos), int(ch * cos + cw * sin)
    M[0, 2] += nw / 2 - cw / 2
    M[1, 2] += nh / 2 - ch / 2
    rotated = cv2.warpAffine(crop, M, (nw, nh))
    mask = cv2.warpAffine(np.full((ch, cw), 255, np.uint8), M, (nw, nh))

    H, W = background.shape[:2]
    scale = random.uniform(0.6, 1.4) * (min(H, W) * random.uniform(0.18, 0.45)) / max(nw, nh)
    rotated = cv2.resize(rotated, None, fx=scale, fy=scale)
    mask = cv2.resize(mask, None, fx=scale, fy=scale)
    if random.random() < 0.35:
        rotated = motion_blur(rotated, random.choice([7, 11, 15]))
    mask = cv2.GaussianBlur(mask, (7, 7), 0)    # soft edge, so the paste has no hard border
    ph, pw = rotated.shape[:2]

    # position: 40% of the time partly outside the frame
    if random.random() < 0.4:
        side = random.choice(["l", "r", "t", "b"])
        vis = random.uniform(0.15, 0.6)
        px = {"l": -int(pw * (1 - vis)), "r": W - int(pw * vis)}.get(side, random.randint(0, max(0, W - pw)))
        py = {"t": -int(ph * (1 - vis)), "b": H - int(ph * vis)}.get(side, random.randint(0, max(0, H - ph)))
    else:
        px, py = random.randint(0, max(0, W - pw)), random.randint(0, max(0, H - ph))

    out = background.copy()
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(W, px + pw), min(H, py + ph)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    src = rotated[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32)
    a = (mask[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32) / 255)[..., None]
    out[y0:y1, x0:x1] = (src * a + out[y0:y1, x0:x1] * (1 - a)).astype(np.uint8)
    # box = the visible part of the pasted phone's mask
    ys, xs = np.where(mask[y0 - py:y1 - py, x0 - px:x1 - px] > 127)
    if len(xs) < 30:
        return None
    return out, (x0 + xs.min(), y0 + ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)


def main():
    phones, empties = train_photos()
    print(f"sources (training split only): {len(phones)} phone photos, {len(empties)} no-phone photos")
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "phone"))
    z = zipfile.ZipFile(ZIP, "w")
    n_crop = n_paste = 0

    for i, (path, lines) in enumerate(phones):
        img = cv2.imread(path)
        H, W = img.shape[:2]
        boxes = [yolo_to_px(l, W, H) for l in lines]
        # 1) edge crop of the first phone
        r = edge_crop(img, boxes[0])
        if r:
            crop, b = r
            name = f"syn_edge_{i:04d}"
            cv2.imwrite(os.path.join(OUT, "phone", name + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            z.writestr(name + ".txt", px_to_yolo(*b, crop.shape[1], crop.shape[0]))
            n_crop += 1
        # 2) paste this phone on a random no-phone photo
        if empties:
            bg = cv2.imread(random.choice(empties))
            r = paste_phone(img, boxes[0], bg)
            if r:
                out, b = r
                name = f"syn_paste_{i:04d}"
                cv2.imwrite(os.path.join(OUT, "phone", name + ".jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
                z.writestr(name + ".txt", px_to_yolo(*b, out.shape[1], out.shape[0]))
                n_paste += 1
    z.close()
    print(f"generated: {n_crop} edge crops + {n_paste} pasted phones -> {os.path.relpath(OUT, ROOT)}")
    print(f"labels: {os.path.relpath(ZIP, ROOT)}  (used by prepare_dataset.py, training only)")


if __name__ == "__main__":
    main()
