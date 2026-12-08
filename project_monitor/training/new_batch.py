"""
Prepares a new batch of photos for labelling on makesense.ai.

Takes the photos in dataset/phone and dataset/no_phone that are newer than every
photo already in a to_label* folder, and copies them into the next folder:
to_label_2, to_label_3, ...
  - only photos that are really different from the one kept before them
    (photos taken 0.4 s apart are often almost the same), for phone and no_phone

Run from the project_monitor folder:
    python training/new_batch.py
Then label only to_label_N/phone on makesense.ai, export YOLO, and put the
labels_....zip in project_monitor next to the old one.
"""

import glob
import os
import shutil

import cv2
import numpy as np

MIN_DIFFERENCE = 5   # mean grey-level difference (0-255) on a small copy; higher = keep fewer photos


def distinct(files):
    """Keep a photo only if it differs enough from the last photo kept."""
    kept, last = [], None
    for f in files:
        t = cv2.resize(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)
        if last is None or np.abs(t - last).mean() >= MIN_DIFFERENCE:
            kept.append(f)
            last = t
    return kept

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(ROOT, "labeling")


def main():
    old = glob.glob(os.path.join(LABELS, "to_label*", "*", "*.jpg"))
    # photo names hold the time they were taken: phone_YYYYMMDD_HHMMSS_micro.jpg
    stamp = lambda p: os.path.basename(p).split("_", 1)[1] if os.path.basename(p).startswith("phone_") \
        else os.path.basename(p).split("_", 2)[2]
    last = max((stamp(p) for p in old), default="")

    new = {}
    for group in ("phone", "no_phone"):
        files = sorted(glob.glob(os.path.join(ROOT, "dataset", group, "*.jpg")))
        new[group] = [p for p in files if stamp(p) > last]
    if not new["phone"] and not new["no_phone"]:
        print("No new photos since the last batch (newest labelled photo:", last or "none", ")")
        return

    n = 2
    while os.path.exists(os.path.join(LABELS, f"to_label_{n}")):
        n += 1
    out = os.path.join(LABELS, f"to_label_{n}")
    for group in ("phone", "no_phone"):
        os.makedirs(os.path.join(out, group))
        picked = distinct(new[group])
        for p in picked:
            shutil.copy(p, os.path.join(out, group))
        print(f"{group}: {len(new[group])} new photos, {len(picked)} different enough, copied")
    print(f"\nNew batch: to_label_{n}")
    print(f"Label the photos in to_label_{n}/phone on makesense.ai (label name: phone),")
    print("export 'YOLO format', and put the labels_....zip in the labeling folder.")


if __name__ == "__main__":
    main()
