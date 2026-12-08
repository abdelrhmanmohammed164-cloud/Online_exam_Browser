"""
Live comparison of the phone models on the webcam (the same frames for all of them).

    python compare_live.py

Each model gets its own colour and its own line on the right:
    v3 (models/best.onnx)       green
    YOLO26n (models/y26n_640.onnx)   orange
    YOLO26s (models/y26s_640.onnx)   pink
A model "sees a phone" with the same rule as the exam: score >= OUR_PHONE_MIN_SCORE
in 2 of its last 5 checks (both numbers come from web/config.js).

To get a score for each model, tell the program what is really in front of the camera:
    h   toggle "I am holding / showing a phone now"  (shown at the top, red = phone)
In "no phone" mode every false alarm is saved (at most 2 a second):
    live_test_shots/false_alarms/<model>_<time>.jpg   the frame with that model's boxes, to see what fooled it
    dataset/no_phone/no_phone_<time>.jpg              the clean frame, ready to train the next model on
    r   reset the counters
    q   quit and print the result
While "phone" is on, every check where a model sees the phone is a HIT (more is better).
While it is off, every check where a model sees a phone is a FALSE ALARM (fewer is better).
"""
import os
import re
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phone_model import PhoneDetector  # noqa: E402

MODELS = [  # (name, file, colour in BGR)
    ("v3", "models/compare/v3.onnx", (80, 200, 80)),
    ("YOLO26n", "models/compare/yolo26n.onnx", (0, 165, 255)),
    ("YOLO26s", "models/compare/yolo26s.onnx", (200, 80, 255)),
    ("v5", "models/compare/v5.onnx", (255, 200, 0)),
    ("v6", "models/compare/v6.onnx", (0, 255, 255)),
]


def read_config():
    """The few numbers we need from web/config.js."""
    text = open(os.path.join(HERE, "web", "config.js"), encoding="utf-8").read()
    def num(name, default):
        m = re.search(rf"{name}\s*:\s*([0-9.]+)", text)
        return float(m.group(1)) if m else default
    return num("OUR_PHONE_MIN_SCORE", 0.45), int(num("PHONE_HITS_NEEDED", 2)), int(num("PHONE_HITS_WINDOW", 5))


class Model:
    def __init__(self, name, path, colour, threshold, window):
        self.name, self.colour = name, colour
        self.det = PhoneDetector(os.path.join(HERE, path), conf=threshold)
        self.history = deque(maxlen=window)
        self.boxes, self.ms, self.top = [], 0.0, 0.0
        self.reset()

    def reset(self):
        self.history.clear()
        self.hits = self.misses = self.alarms = self.quiet = 0


def main():
    threshold, needed, window = read_config()
    models = []
    for name, path, colour in MODELS:
        if os.path.exists(os.path.join(HERE, path)):
            models.append(Model(name, path, colour, threshold, window))
        else:
            print(f"skipped {name}: {path} not found")
    if not models:
        sys.exit("No phone model found in models/.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Cannot open the camera.")
    # Same size as live_camera.py, the website and all our training photos (640x480).
    # A wide 1280x720 frame makes the phone much smaller for the model and changes the view.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    state = {"frame": None, "truth": False, "run": True, "checks": 0, "saved": 0, "last_save": 0.0}
    shots = os.path.join(HERE, "live_test_shots", "false_alarms")
    clean = os.path.join(HERE, "dataset", "no_phone")
    missed_dir = os.path.join(HERE, "live_test_shots", "missed")
    phone_dir = os.path.join(HERE, "dataset", "phone")
    os.makedirs(shots, exist_ok=True)
    os.makedirs(clean, exist_ok=True)
    os.makedirs(missed_dir, exist_ok=True)
    os.makedirs(phone_dir, exist_ok=True)
    state["missed_saved"] = 0
    state["last_miss"] = 0.0

    def save_missed(frame, names):
        """Phone in view but a model saw nothing: keep the frame (to see why, and to train on)."""
        now = time.time()
        if now - state["last_miss"] < 0.5:
            return
        state["last_miss"] = now
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cv2.imwrite(os.path.join(phone_dir, f"phone_{stamp}.jpg"), frame)
        pic = frame.copy()
        cv2.putText(pic, "missed by: " + ", ".join(names), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(missed_dir, f"missed_{stamp}.jpg"), pic)
        state["missed_saved"] += 1

    def save_false_alarm(frame, fooled):
        """Clean frame for training + one picture per fooled model with its boxes."""
        now = time.time()
        if now - state["last_save"] < 0.5:
            return
        state["last_save"] = now
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cv2.imwrite(os.path.join(clean, f"no_phone_{stamp}.jpg"), frame)
        for m in fooled:
            pic = frame.copy()
            for x, y, w, h, s in m.boxes:
                cv2.rectangle(pic, (int(x), int(y)), (int(x + w), int(y + h)), m.colour, 3)
                cv2.putText(pic, f"{m.name} {s:.2f}", (int(x), max(20, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, m.colour, 2)
            cv2.imwrite(os.path.join(shots, f"{m.name}_{stamp}.jpg"), pic)
        state["saved"] += 1
    lock = threading.Lock()

    # All models run on the same frame, one after the other, in the background,
    # so the video stays smooth however slow the bigger model is.
    def worker():
        while state["run"]:
            with lock:
                frame = None if state["frame"] is None else state["frame"].copy()
                truth = state["truth"]
            if frame is None:
                time.sleep(0.01)
                continue
            fooled = []
            for m in models:
                t = time.time()
                found = m.det.detect(frame)
                m.ms = (time.time() - t) * 1000
                m.boxes = found
                m.top = max([b[4] for b in found], default=0.0)
                m.history.append(bool(found))
                sees = sum(m.history) >= needed
                if truth:
                    m.hits += sees
                    m.misses += not sees
                else:
                    m.alarms += sees
                    m.quiet += not sees
                    if m.boxes:
                        fooled.append(m)
            if fooled and not truth:
                save_false_alarm(frame, fooled)
            missed = [m.name for m in models if not m.boxes]
            if truth and missed and any(m.name in ("v3", "v5", "v6") for m in models if not m.boxes):
                save_missed(frame, missed)
            state["checks"] += 1

    threading.Thread(target=worker, daemon=True).start()
    win = "Phone models side by side (h = phone in view, r = reset, q = quit)"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        with lock:
            state["frame"] = frame
        view = frame.copy()
        for m in models:
            for x, y, w, h, s in m.boxes:
                cv2.rectangle(view, (int(x), int(y)), (int(x + w), int(y + h)), m.colour, 3)
                cv2.putText(view, f"{m.name} {s:.2f}", (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, m.colour, 2)

        # truth bar at the top
        truth = state["truth"]
        cv2.rectangle(view, (0, 0), (view.shape[1], 40), (0, 0, 200) if truth else (60, 60, 60), -1)
        cv2.putText(view, f"PHONE IN VIEW (h)  missed saved: {state['missed_saved']}" if truth else f"NO PHONE (h to change)   false alarms saved: {state['saved']}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # panel on the right
        panel_w = 300
        H = view.shape[0]
        panel = np.full((H, panel_w, 3), 25, np.uint8)   # next to the video, not over it
        y = 80
        cv2.putText(panel, f"threshold {threshold}, {needed} of last {window}", (12, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        for m in models:
            sees = sum(m.history) >= needed
            cv2.putText(panel, m.name, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, m.colour, 2)
            cv2.putText(panel, "PHONE" if sees else "-", (200, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if sees else (150, 150, 150), 2)
            cv2.putText(panel, f"{m.ms:.0f} ms", (320, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y += 30
            seen = m.hits + m.misses
            hit_rate = f"{100 * m.hits / seen:.0f}%" if seen else "-"
            cv2.putText(panel, f"found {m.hits}/{seen} ({hit_rate})  alarms {m.alarms}/{m.alarms + m.quiet}",
                        (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
            y += 25
            cv2.putText(panel, f"top score now {m.top:.2f}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
            y += 45
        view = np.hstack([view, panel])
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("h"):
            with lock:
                state["truth"] = not state["truth"]
            for m in models:
                m.history.clear()     # a new situation: start the 2-of-5 window again
        if key == ord("r"):
            for m in models:
                m.reset()

    state["run"] = False
    cap.release()
    cv2.destroyAllWindows()
    print("\nResult (checks with the exam rule):")
    print(f"{'model':9} {'phone found':>16} {'false alarms':>16} {'speed':>8}")
    for m in models:
        seen, quiet = m.hits + m.misses, m.alarms + m.quiet
        f = f"{m.hits}/{seen} ({100 * m.hits / seen:.0f}%)" if seen else "-"
        a = f"{m.alarms}/{quiet}" if quiet else "-"
        print(f"{m.name:9} {f:>16} {a:>16} {m.ms:>6.0f}ms")
    print(f"\n{state['saved']} false-alarm frames saved: live_test_shots/false_alarms (with boxes), dataset/no_phone (clean)")
    print(f"{state['missed_saved']} missed-phone frames saved: live_test_shots/missed, dataset/phone (clean)")


if __name__ == "__main__":
    main()
