"""
Builds training/yolo_dataset.zip for the Colab notebook from:
  - the photos in every batch folder: to_label, to_label_2, to_label_3, ... (phone and no_phone)
  - every makesense.ai export in project_monitor (labels_*.zip, YOLO format), merged

Run from the project_monitor folder:
    python3 training/prepare_dataset.py
"""

import glob
import io
import os
import shutil
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(ROOT, "labeling")   # to_label* folders and the makesense labels_*.zip
MIN_BOX_AREA = 0.0002   # share of the photo; smaller boxes are ignored


def load_labels():
    """All makesense exports merged (oldest first, so a newer export wins for the same photo)."""
    zips = sorted(glob.glob(os.path.join(LABELS, "labels_*.zip")) + glob.glob(os.path.join(ROOT, "labels_*.zip")) + glob.glob(os.path.join(ROOT, "training", "labels_*.zip")),
                  key=os.path.getmtime)
    if not zips:
        sys.exit("Put the makesense export (labels_....zip) in the labeling folder first.")
    labels = {}
    for zpath in zips:
        n = 0
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if name.endswith(".txt") and not name.endswith("labels.txt"):
                    labels[os.path.splitext(os.path.basename(name))[0]] = z.read(name).decode("utf-8").strip()
                    n += 1
        print(f"labels file: {os.path.basename(zpath)}  ({n} label files)")
    # Drop boxes that are too small to be a phone: usually a stray click on makesense
    dropped = 0
    for stem, text in labels.items():
        keep = []
        for line in text.splitlines():
            parts = line.split()
            if len(parts) == 5 and float(parts[3]) * float(parts[4]) < MIN_BOX_AREA:
                dropped += 1
                print(f"  ignored a tiny box (stray click?) in {stem}")
                continue
            keep.append(line)
        labels[stem] = "\n".join(keep)
    return labels


def batches():
    """to_label, to_label_2, to_label_3, ... in order."""
    found = [d for d in glob.glob(os.path.join(LABELS, "to_label*")) if os.path.isdir(d)]
    key = lambda d: int(d.rsplit("_", 1)[1]) if d.rsplit("_", 1)[1].isdigit() else 1
    return sorted(found, key=key)


def main():
    labels = load_labels()

    # Every class index must be 0 (phone). Any line with another class is a mistake.
    bad = [s for s, t in labels.items() for line in t.splitlines() if line and not line.startswith("0 ")]
    if bad:
        print("Warning: lines with a class other than 0 in:", bad[:5])

    tmp = tempfile.mkdtemp()                  # built outside the project, then zipped
    OUT = os.path.join(tmp, "yolo_dataset")
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(OUT, sub))

    # Photos taken a fraction of a second apart look almost the same, so a
    # random split would put near-copies in both train and val. Instead,
    # every 5th block of 10 photos (in time order) goes to validation.
    def split_of(i):
        return "val" if (i // 10) % 5 == 0 else "train"

    counts = {"train": [0, 0], "val": [0, 0]}   # [images, images with a phone]
    missing = 0
    phone_imgs, nophone_imgs = [], []
    groups = []
    for folder in batches():
        p = sorted(glob.glob(os.path.join(folder, "phone", "*.jpg")))
        n = sorted(glob.glob(os.path.join(folder, "no_phone", "*.jpg")))
        print(f"{os.path.basename(folder)}: {len(p)} phone photos, {len(n)} no-phone photos")
        phone_imgs += p
        nophone_imgs += n
        groups += [("phone", p, "synth" in folder), ("no_phone", n, "synth" in folder)]
    synth = 0
    for group, imgs, is_synth in groups:
        for i, path in enumerate(imgs):
            stem = os.path.splitext(os.path.basename(path))[0]
            text = labels.get(stem, "") if group == "phone" else ""
            if group == "phone" and not text:
                missing += 1          # a phone photo without a box: left out (not used as "no phone")
                continue
            split = "train" if is_synth else split_of(i)   # generated photos never go to validation
            synth += is_synth
            shutil.copy(path, os.path.join(OUT, "images", split, stem + ".jpg"))
            with open(os.path.join(OUT, "labels", split, stem + ".txt"), "w") as f:
                f.write(text + ("\n" if text else ""))
            counts[split][0] += 1
            counts[split][1] += bool(text)

    with open(os.path.join(OUT, "data.yaml"), "w") as f:
        f.write("path: /content/yolo_dataset\ntrain: images/train\nval: images/val\nnames:\n  0: phone\n")

    zip_path = os.path.join(ROOT, "training", "yolo_dataset.zip")
    shutil.make_archive(zip_path[:-4], "zip", tmp, "yolo_dataset")
    shutil.rmtree(tmp)

    boxes = sum(len([l for l in t.splitlines() if l.strip()]) for t in labels.values())
    print(f"phone photos: {len(phone_imgs)} ({missing} without a box: left out)")
    print(f"generated photos (training only): {synth}")
    print(f"no_phone photos: {len(nophone_imgs)}")
    print(f"phone boxes: {boxes}")
    for s in ("train", "val"):
        print(f"{s}: {counts[s][0]} images, {counts[s][1]} with a phone")
    print(f"saved {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
