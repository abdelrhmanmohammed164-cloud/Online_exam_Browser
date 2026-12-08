# ======================================================================
# Blink check: records what the duress signal (double blink) sees on YOUR camera,
# so the limits can be set from real data instead of photos.
#
# What it does for 20 seconds:
#   - finds the face with YuNet on every camera frame (fast, about 30 frames a second)
#   - computes eye_closure (live_camera.py, Section 6) and counts blinks with BlinkCounter
#   - shows the value on the screen
# and saves in the folder blink_debug/:
#   values.csv   time, eye value, value / usual, blink or not, for every frame
#   video.mp4    the gray frames (640 wide), to look at the blinks again
#   speed.txt    how many frames a second the website can check on this computer
#
# What to do: look at the camera, blink twice quickly, wait 3 seconds, and repeat
# until the time is up (about 5 times). Keep your glasses on if you usually wear them.
#
# Run from the terminal, inside the project folder:
#   python3.14 blink_check.py
# ======================================================================


# %% Section 1: Imports and settings
import csv
import os
import time

import cv2
import numpy as np

import live_camera as lc

OUT_DIR = os.path.join(lc.BASE_DIR, "blink_debug")
SECONDS = 20                                     # recording time
WIDTH = 640                                      # same size the website works on


# %% Section 2: Speed of the full website check on this computer
def website_speed(cap):
    """Time of one full login frame (Haar + DSP + SFace + anti-spoofing), median of 15."""
    model = lc.load_or_train()
    det, spoof = lc.load_detector(), lc.load_anti_spoof()
    yunet, deep = lc.load_yunet(), lc.load_deep()
    times = []
    for _ in range(15):
        ok, frame = cap.read()
        if not ok:
            continue
        small = cv2.resize(frame, (WIDTH, int(frame.shape[0] * WIDTH / frame.shape[1])))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        t = time.time()
        boxes = lc.detect_faces(gray, det)
        for box in boxes:
            lc.recognize(model, lc.crop_face(gray, box))
        lc.deep_check_faces(gray, boxes, yunet, deep, model)
        lc.spoof_check(small, spoof)
        times.append(time.time() - t)
    return 1000 * float(np.median(times)) if times else 0.0


# %% Section 3: Record
def record(cap):
    yunet = lc.load_yunet()
    counter = lc.BlinkCounter()
    rows, frames = [], []
    start = time.time()
    while time.time() - start < SECONDS:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        small = cv2.resize(frame, (WIDTH, int(frame.shape[0] * WIDTH / frame.shape[1])))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        yunet.setInputSize((WIDTH, gray.shape[0]))
        _, faces = yunet.detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        t = time.time() - start
        value = None
        if faces is not None:
            row = max(faces, key=lambda f: f[2] * f[3])
            value = lc.eye_closure(gray, row)
            for p in (row[4:6], row[6:8]):                      # the two eye points
                cv2.circle(small, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
        counter.update(value, now=t)
        blinks = counter.blinks()
        rows.append([round(t, 3), "" if value is None else round(value, 4),
                     round(counter.level, 3), int(counter.closed), len(blinks)])
        frames.append(gray)
        lines = [f"Blink twice quickly, wait 3 s, repeat   ({SECONDS - t:.0f} s left)",
                 f"eyes {counter.level:.2f} x usual   closed: {counter.closed}   blinks: {len(blinks)}"
                 + ("   DOUBLE BLINK" if counter.duress() else "")]
        for i, line in enumerate(lines):
            cv2.putText(small, line, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(small, line, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("Blink check", small)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    return rows, frames, start


# %% Section 4: Save
def save(rows, frames, ms):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "values.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "eye_value", "level", "closed", "blinks_so_far"])
        w.writerows(rows)
    if frames:
        fps = len(frames) / max(rows[-1][0], 1e-6)
        h, w_ = frames[0].shape
        video = cv2.VideoWriter(os.path.join(OUT_DIR, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                fps, (w_, h), isColor=False)
        for g in frames:
            video.write(g)
        video.release()
    with open(os.path.join(OUT_DIR, "speed.txt"), "w") as f:
        f.write(f"camera frames recorded: {len(frames)} in {rows[-1][0] if rows else 0:.1f} s\n")
        f.write(f"full website check: {ms:.0f} ms per frame "
                f"(about {1000 / max(ms + 40, 1):.1f} frames a second with the 40 ms pause)\n")


# %% Section 5: Run
if __name__ == "__main__":
    cap = lc.open_camera()
    print("Measuring the speed of the website check...")
    ms = website_speed(cap)
    print(f"  {ms:.0f} ms per frame")
    print(f"Recording {SECONDS} seconds: blink twice quickly, wait 3 seconds, repeat.")
    rows, frames, _ = record(cap)
    cap.release()
    cv2.destroyAllWindows()
    save(rows, frames, ms)
    print(f"Saved in {OUT_DIR}: values.csv, video.mp4, speed.txt")
