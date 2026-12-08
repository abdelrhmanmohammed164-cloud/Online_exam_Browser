"""
live_camera.py: test the exam monitor's detection with your webcam, without
the website, the server or Google Forms.

It uses the same MediaPipe models and the same rules as the website, and it
reads every limit from web/config.js, so a number you change there applies
here too. Nobody is removed: it shows what the exam WOULD do, logs it, and
saves the screenshot the admin report would get into live_test_shots/.

Run:
    pip install -r requirements.txt
    python3 live_camera.py

Keys (click the video window first):
    c  calibrate: look at the middle of the screen and stay quiet for 3 seconds
    r  reset warnings
    o  switch phone model: ours (trained, models/best.onnx) / MediaPipe
    m  switch MediaPipe object model (lite2 / lite0)
    a  show every object the model sees (to find out what it calls your phone)
    q  quit

Collecting photos to train our own phone model:
    p      start / stop saving photos WITH a phone   -> dataset/phone/
    n      start / stop saving photos WITHOUT a phone -> dataset/no_phone/
    space  save one photo with a phone
While recording it saves about 2.5 photos a second. The photos are saved
clean, without the boxes and text.
"""

import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
SHOTS_DIR = os.path.join(HERE, "live_test_shots")
DATASET_DIR = os.path.join(HERE, "dataset")
SAVE_EVERY = 0.4   # seconds between photos while recording

FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
OBJECT_MODEL_URLS = {
    "lite2": ("https://storage.googleapis.com/mediapipe-models/object_detector/"
              "efficientdet_lite2/float32/latest/efficientdet_lite2.tflite"),
    "lite0": ("https://storage.googleapis.com/mediapipe-models/object_detector/"
              "efficientdet_lite0/float16/1/efficientdet_lite0.tflite"),
}

REASONS = {
    "LOOKING_AWAY": "Looked away from the screen for too long",
    "TOO_MANY_WARNINGS": "Exceeded the allowed warnings",
    "NO_FACE": "No face in front of the camera",
    "MULTIPLE_PEOPLE": "Another person detected",
    "PHONE": "Mobile phone detected",
    "TALKING": "Continuous talking detected",
}

GREEN, YELLOW, RED = (80, 200, 80), (0, 210, 255), (60, 60, 235)
WHITE, GREY, BLUE = (240, 240, 240), (150, 150, 150), (255, 140, 40)


# ---------------------------------------------------------------- config

def load_config():
    """Read the settings from web/config.js (lines like  NAME: value,  // comment)."""
    path = os.path.join(HERE, "web", "config.js")
    cfg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = re.sub(r"\s//.*$", "", line).strip()
            m = re.match(r"^([A-Z_]+)\s*:\s*(.+?),?$", line)
            if m:
                try:
                    cfg[m.group(1)] = json.loads(m.group(2))
                except json.JSONDecodeError:
                    pass
    return cfg


def download(url, name):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, name)
    if not os.path.exists(path) or os.path.getsize(path) < 10000:
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return path


# ---------------------------------------------------------------- microphone

class Mic:
    """Keeps the latest loudness (RMS) and the share of energy in the voice band."""

    def __init__(self):
        self.rms = 0.0
        self.voice_share = 0.0
        self.ok = False
        try:
            import sounddevice as sd
            self.rate = 16000
            self.stream = sd.InputStream(channels=1, samplerate=self.rate, blocksize=1024,
                                         callback=self._callback)
            self.stream.start()
            self.ok = True
        except Exception as e:
            print("Microphone not available, talking check is off:", e)

    def _callback(self, data, frames, time_info, status):
        x = data[:, 0].astype(np.float32)
        self.rms = float(np.sqrt(np.mean(x * x)))
        power = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(len(x), 1 / self.rate)
        total = power.sum()
        voice = power[(freqs >= 300) & (freqs <= 3400)].sum()
        self.voice_share = float(voice / total) if total > 0 else 0.0


# ---------------------------------------------------------------- detection

class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        face_opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=download(FACE_MODEL_URL, "face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=3,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.face = vision.FaceLandmarker.create_from_options(face_opts)
        self.objects = None
        self.all_objects = False

        # Our trained phone model (YOLO11n). MediaPipe is used for phones only if it is missing.
        self.phone_model = None
        self.phone_source = "mediapipe"
        self.phone_names = ""
        # same files as the website (web/config.js PHONE_MODEL_URLS), from project_monitor/models
        paths = [os.path.join(HERE, u) for u in cfg.get("PHONE_MODEL_URLS", ["models/best.onnx"])]
        found = [p for p in paths if os.path.exists(p)]
        if cfg.get("PHONE_MODEL") == "ours" and found:
            try:
                from phone_model import PhoneDetector
                self.phone_model = PhoneDetector(found, conf=cfg["OUR_PHONE_MIN_SCORE"])
                self.phone_source = "ours"
                self.phone_names = " + ".join(os.path.basename(p)[:-5] for p in found)
                print("Phone model: ours (" + self.phone_names + ")")
                for p in set(paths) - set(found):
                    print("  not found, skipped:", p)
            except Exception as e:
                print("Our phone model could not be loaded, using MediaPipe:", e)
        elif cfg.get("PHONE_MODEL") == "ours":
            print("models/best.onnx not found, using MediaPipe for phones")
        self.mp_boxes, self.phone_boxes = [], []
        self.last_phone_ms = -10**9
        # The phone model runs in a background thread on the newest frame,
        # so the video does not wait for it.
        self._phone_frame = None
        self._phone_lock = threading.Lock()
        if self.phone_model:
            threading.Thread(target=self._phone_worker, daemon=True).start()
        self.load_object_model(cfg.get("OBJECT_MODEL", "lite0"))
        self.mic = Mic()
        self.baseline = dict(yaw=0.0, pitch=0.0, eye_h=0.0, eye_v=0.0)
        self.noise = 0.0
        self.calibrated = False
        self.phone_history = deque(maxlen=cfg["PHONE_HITS_WINDOW"])
        self.last_obj_ms = -10**9
        self.o = dict(faces=0, face_boxes=[], extra_persons=0, landmarks=None, yaw=0.0, pitch=0.0, eye_h=0.0, eye_v=0.0,
                      blink=0.0, d_yaw=0.0, d_pitch=0.0, d_eye_h=0.0, d_eye_v=0.0, looking_away=False,
                      away_why="", persons=0, phone=False, phone_hits=0, obj_boxes=[],
                      rms=0.0, threshold=0.0, speaking=False)

    def load_object_model(self, name):
        c = self.cfg
        labels = ["person"] if self.phone_source == "ours" else ["person"] + list(c["PHONE_LABELS"])
        kwargs = dict(running_mode=vision.RunningMode.VIDEO,
                      score_threshold=0.2 if self.all_objects else min(c["PHONE_MIN_SCORE"], c["PERSON_MIN_SCORE"]),
                      max_results=10 if self.all_objects else 6)
        if not self.all_objects:
            kwargs["category_allowlist"] = labels
        try:
            path = download(OBJECT_MODEL_URLS[name], f"efficientdet_{name}.tflite")
            opts = vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_path=path), **kwargs)
            task = vision.ObjectDetector.create_from_options(opts)
            self.object_model = name
        except Exception as e:
            print(f"Object model {name} failed ({e}), using lite0")
            path = download(OBJECT_MODEL_URLS["lite0"], "efficientdet_lite0.tflite")
            opts = vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_path=path), **kwargs)
            task = vision.ObjectDetector.create_from_options(opts)
            self.object_model = "lite0"
        if self.objects:
            self.objects.close()
        self.objects = task
        self.last_obj_ms = -10**9

    def analyze(self, frame_bgr, ts_ms):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._face(image, ts_ms)
        if ts_ms - self.last_obj_ms >= self.cfg["OBJECT_EVERY_MS"]:
            self.last_obj_ms = ts_ms
            self._objects(image, ts_ms)
        if self.phone_source == "ours" and ts_ms - self.last_phone_ms >= self.cfg["PHONE_EVERY_MS"]:
            self.last_phone_ms = ts_ms
            with self._phone_lock:
                self._phone_frame = frame_bgr      # the worker picks it up
        self._mic()
        return self.o

    def _face(self, image, ts_ms):
        o, c = self.o, self.cfg
        res = self.face.detect_for_video(image, ts_ms)
        faces = res.face_landmarks or []
        o["faces"] = len(faces)
        o["landmarks"] = faces[0] if faces else None
        o["face_boxes"] = []
        for lm in faces:
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            o["face_boxes"].append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))

        if len(faces) != 1:
            o["looking_away"], o["away_why"] = False, ""
            return

        # Head angles from the rotation matrix
        if res.facial_transformation_matrixes:
            R = np.asarray(res.facial_transformation_matrixes[0])[:3, :3]
            o["pitch"] = math.degrees(math.atan2(R[2, 1], R[2, 2]))
            o["yaw"] = math.degrees(math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2])))

        # Eye direction from blendshapes
        b = {cat.category_name: cat.score for cat in (res.face_blendshapes[0] if res.face_blendshapes else [])}
        g = lambda k: b.get(k, 0.0)
        o["blink"] = (g("eyeBlinkLeft") + g("eyeBlinkRight")) / 2
        o["eye_h"] = (g("eyeLookOutLeft") + g("eyeLookInRight") - g("eyeLookInLeft") - g("eyeLookOutRight")) / 2
        o["eye_v"] = (g("eyeLookUpLeft") + g("eyeLookUpRight") - g("eyeLookDownLeft") - g("eyeLookDownRight")) / 2

        base = self.baseline
        o["d_yaw"] = o["yaw"] - base["yaw"]
        o["d_pitch"] = o["pitch"] - base["pitch"]
        o["d_eye_h"] = o["eye_h"] - base["eye_h"]
        o["d_eye_v"] = o["eye_v"] - base["eye_v"]

        why = []
        if abs(o["d_yaw"]) > c["LOOK_YAW_DEG"]:
            why.append("head side")
        if abs(o["d_pitch"]) > c["LOOK_PITCH_DEG"]:
            why.append("head up/down")
        if c["EYE_GAZE_CHECK"] and o["blink"] < 0.5:
            if abs(o["d_eye_h"]) > c["EYE_H_LIMIT"]:
                why.append("eyes side")
            if abs(o["d_eye_v"]) > c["EYE_V_LIMIT"]:
                why.append("eyes up/down")
        o["looking_away"] = bool(why)
        o["away_why"] = ", ".join(why)

    def _objects(self, image, ts_ms):
        o, c = self.o, self.cfg
        use_mp = self.phone_source == "mediapipe"
        res = self.objects.detect_for_video(image, ts_ms)
        people, phone_now, boxes = [], False, []
        for d in res.detections:
            cat = d.categories[0]
            is_phone = use_mp and cat.category_name in c["PHONE_LABELS"] and cat.score >= c["PHONE_MIN_SCORE"]
            bb = d.bounding_box
            if cat.category_name == "person" and cat.score >= c["PERSON_MIN_SCORE"]:
                people.append((bb.origin_x, bb.origin_y, bb.width, bb.height))
            phone_now = phone_now or is_phone
            boxes.append((cat.category_name, cat.score, is_phone, bb.origin_x, bb.origin_y, bb.width, bb.height))
        o["persons"] = len(people)
        o["extra_persons"] = extra_people(people, o["face_boxes"], image.width, image.height, c["PERSON_OVERLAP_MAX"])
        self.mp_boxes = boxes
        o["obj_boxes"] = self.mp_boxes + self.phone_boxes
        if use_mp:
            self._count_phone(phone_now)

    def _phone_worker(self):
        while True:
            with self._phone_lock:
                frame, self._phone_frame = self._phone_frame, None
            if frame is None or self.phone_source != "ours":
                time.sleep(0.01)
                continue
            found = self.phone_model.detect(frame)
            if self.phone_source != "ours":
                continue
            self.phone_boxes = [("phone", sc, True, x, y, w, h) for x, y, w, h, sc in found]
            self.o["obj_boxes"] = self.mp_boxes + self.phone_boxes
            self._count_phone(bool(found), max([b[4] for b in found], default=0.0))

    def _count_phone(self, seen, top=0.0):
        # A phone can flicker between frames: count it when seen in enough of the last runs,
        # or at once when one check is very sure (PHONE_INSTANT_SCORE in web/config.js)
        self.phone_history.append(seen)
        self.o["phone_hits"] = sum(self.phone_history)
        instant = self.cfg.get("PHONE_INSTANT_SCORE", 0)
        self.o["phone"] = self.o["phone_hits"] >= self.cfg["PHONE_HITS_NEEDED"] or (instant > 0 and top >= instant)

    def set_phone_source(self, name):
        if name == "ours" and not self.phone_model:
            return False
        self.phone_source = name
        self.phone_history.clear()
        self.phone_boxes = []
        self.load_object_model(self.object_model)
        return True

    def _mic(self):
        o, c = self.o, self.cfg
        o["rms"] = self.mic.rms
        o["threshold"] = max(self.noise * c["SPEECH_NOISE_FACTOR"], c["SPEECH_MIN_RMS"])
        o["speaking"] = (self.mic.ok and self.calibrated and o["rms"] > o["threshold"]
                         and self.mic.voice_share > 0.5)

    def finish_calibration(self, samples, noise):
        noise = sorted(noise)
        self.noise = noise[len(noise) // 2] if noise else 0.0
        if len(samples) < 10:
            return False
        med = lambda k: float(np.median([s[k] for s in samples]))
        self.baseline = dict(yaw=med("yaw"), pitch=med("pitch"), eye_h=med("eye_h"), eye_v=med("eye_v"))
        self.calibrated = True
        return True


# ---------------------------------------------------------------- rules (same as web/rules.js)

class ExamRules:
    def __init__(self, cfg, on_warning, on_kick):
        self.c = cfg
        self.on_warning, self.on_kick = on_warning, on_kick
        self.warnings = 0
        self.kicked = None
        self.away = False
        self.away_start = 0.0
        self.facing_since = None
        self.held = {}
        self.speech_start = None
        self.last_speech = -1e9

    def _held_for(self, key, cond, now):
        if not cond:
            self.held.pop(key, None)
            return -math.inf
        self.held.setdefault(key, now)
        return now - self.held[key]

    def update(self, o, now):
        if self.kicked:
            return "red"
        c = self.c
        if self._held_for("noface", o["faces"] == 0, now) >= c["NO_FACE_SECONDS"]:
            return self.kick("NO_FACE")
        if self._held_for("multi_face", o["faces"] > 1, now) >= c["MULTI_FACE_SECONDS"]:
            return self.kick("MULTIPLE_PEOPLE")
        if self._held_for("multi_body", o.get("extra_persons", 0) > 0, now) >= c["EXTRA_PERSON_SECONDS"]:
            return self.kick("MULTIPLE_PEOPLE")
        if self._held_for("phone", o["phone"], now) >= c["PHONE_SECONDS"]:
            return self.kick("PHONE")

        if o["faces"] == 1 and o["looking_away"]:
            self.facing_since = None
            if not self.away:
                self.away, self.away_start = True, now
                self.warnings += 1
                if self.warnings > c["MAX_WARNINGS"]:
                    return self.kick("TOO_MANY_WARNINGS")
                self.on_warning(self.warnings)
            if now - self.away_start >= c["LOOK_AWAY_LIMIT_SECONDS"]:
                return self.kick("LOOKING_AWAY")
        elif self.away and o["faces"] == 1:
            if self.facing_since is None:
                self.facing_since = now
            if now - self.facing_since >= c["FACING_RESET_SECONDS"]:
                self.away, self.facing_since = False, None

        if o["speaking"]:
            if self.speech_start is None or now - self.last_speech > c["SPEECH_GAP_SECONDS"]:
                self.speech_start = now
            self.last_speech = now
            if now - self.speech_start >= c["TALK_LIMIT_SECONDS"]:
                return self.kick("TALKING")
        elif self.speech_start is not None and now - self.last_speech > c["SPEECH_GAP_SECONDS"]:
            self.speech_start = None

        return "yellow" if self.away else "green"

    def kick(self, code):
        if not self.kicked:
            self.kicked = code
            self.on_kick(code)
        return "red"


def extra_people(people, face_boxes, W, H, overlap_max):
    """Bodies that are NOT the student (same as extraPeople in web/detectors.js).
    The student's body holds a face (or is the biggest box when none does); boxes mostly
    inside it are the student again. Whatever is left is another person with no face seen."""
    if not people:
        return 0
    centers = [((x + w / 2) * W, (y + h / 2) * H) for x, y, w, h in face_boxes]
    has_face = lambda b: any(b[0] <= px <= b[0] + b[2] and b[1] <= py <= b[1] + b[3] for px, py in centers)
    mine = [b for b in people if has_face(b)] or [max(people, key=lambda b: b[2] * b[3])]

    def inside_mine(b):
        for m in mine:
            iw = max(0, min(b[0] + b[2], m[0] + m[2]) - max(b[0], m[0]))
            ih = max(0, min(b[1] + b[3], m[1] + m[3]) - max(b[1], m[1]))
            if iw * ih / (b[2] * b[3]) > overlap_max:
                return True
        return False
    return sum(1 for b in people if b not in mine and not has_face(b) and not inside_mine(b))


# ---------------------------------------------------------------- drawing

def draw_camera(frame, o):
    h, w = frame.shape[:2]
    for i, (x, y, bw, bh) in enumerate(o["face_boxes"]):
        col = RED if o["faces"] > 1 else YELLOW if o["looking_away"] else GREEN
        cv2.rectangle(frame, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), col, 2)
        cv2.putText(frame, f"face {i + 1}", (int(x * w), int(y * h) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    if o["landmarks"]:
        for k in (1, 33, 133, 263, 362, 468, 473):
            if k < len(o["landmarks"]):
                p = o["landmarks"][k]
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 2, (255, 229, 0), -1)
    for label, score, is_phone, x, y, bw, bh in o["obj_boxes"]:
        col = RED if is_phone else BLUE if label == "person" else GREY
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), col, 2)
        cv2.putText(frame, f"{label} {score * 100:.0f}%", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)


def draw_panel(height, o, det, rules, status, cfg, log, calib_left, fps, rec=None, counts=(0, 0)):
    panel = np.full((height, 460, 3), 30, np.uint8)
    col = {"green": GREEN, "yellow": YELLOW, "red": RED}.get(status, (90, 90, 90))
    title = status.upper() if det.calibrated else "PRESS C TO CALIBRATE"
    if calib_left > 0:
        title, col = f"CALIBRATING {calib_left:.1f}s", (180, 120, 60)
    cv2.rectangle(panel, (10, 10), (450, 60), col, -1)
    cv2.putText(panel, title, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0) if status == "yellow" else WHITE, 2)

    def sign(x, d=0):
        return f"{x:+.{d}f}"

    eye = cfg["EYE_GAZE_CHECK"]
    rows = [
        ("faces", o["faces"], o["faces"] != 1),
        ("persons (other)", f"{o['persons']} ({o.get('extra_persons', 0)})", o.get("extra_persons", 0) > 0),
        (f"phone hits ({cfg['PHONE_HITS_NEEDED']}/{cfg['PHONE_HITS_WINDOW']})",
         f"{o['phone_hits']} {'PHONE' if o['phone'] else ''}", o["phone"]),
        (f"head L/R (>{cfg['LOOK_YAW_DEG']})", sign(o["d_yaw"]) + " deg", abs(o["d_yaw"]) > cfg["LOOK_YAW_DEG"]),
        (f"head U/D (>{cfg['LOOK_PITCH_DEG']})", sign(o["d_pitch"]) + " deg", abs(o["d_pitch"]) > cfg["LOOK_PITCH_DEG"]),
        (f"eyes L/R (>{cfg['EYE_H_LIMIT']})", sign(o["d_eye_h"], 2), eye and abs(o["d_eye_h"]) > cfg["EYE_H_LIMIT"]),
        (f"eyes U/D (>{cfg['EYE_V_LIMIT']})", sign(o["d_eye_v"], 2), eye and abs(o["d_eye_v"]) > cfg["EYE_V_LIMIT"]),
        ("blink", f"{o['blink']:.2f}", None),
        ("looking away", o["away_why"] or "no", o["looking_away"]),
        ("mic / threshold", f"{o['rms']:.3f} / {o['threshold']:.3f}" if det.mic.ok else "no mic", o["speaking"]),
        ("speaking", "YES" if o["speaking"] else "no", o["speaking"]),
        ("warnings", f"{rules.warnings} / {cfg['MAX_WARNINGS']}", None),
        ("phone model", det.phone_names if det.phone_source == "ours" else "MediaPipe " + det.object_model, None),
        ("people model", det.object_model + (" (all)" if det.all_objects else ""), None),
        ("fps", fps, None),
        ("photos phone / no_phone", f"{counts[0]} / {counts[1]}", None),
    ]
    y = 90
    for name, value, bad in rows:
        c = WHITE if bad is None else (RED if bad else GREEN)
        cv2.putText(panel, name, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)
        cv2.putText(panel, str(value)[:28], (215, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
        y += 22

    y += 8
    cv2.putText(panel, "c calib  r reset  o phone  m model  a all  q quit", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    y += 18
    cv2.putText(panel, "p rec phone  n rec no_phone  space 1 photo", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1)
    y += 26
    for line, bad in list(log)[:8]:
        cv2.putText(panel, line[:52], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, RED if bad else WHITE, 1)
        y += 18
    return panel


def report_screenshot(frame, o, code, warnings, max_warnings):
    """The same picture the admin report gets when a student is removed."""
    img = frame.copy()
    draw_camera(img, o)
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 213), 10)
    band = img.copy()
    cv2.rectangle(band, (0, h - 92), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(band, 0.75, img, 0.25, 0)
    cv2.putText(img, f"REMOVED: {REASONS[code]}", (14, h - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    cv2.putText(img, "Live camera test   |   ID: -", (14, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    stamp = datetime.now().strftime("%d/%m/%Y, %H:%M:%S")
    cv2.putText(img, f"{stamp}   |   Warnings: {warnings}/{max_warnings}", (14, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    return img


# ---------------------------------------------------------------- main

def main():
    cfg = load_config()
    print("Settings read from web/config.js")
    det = Detector(cfg)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open the camera. On Mac, allow camera access for Terminal in System Settings > Privacy.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    log = deque(maxlen=8)
    add_log = lambda text, bad=False: log.appendleft((f"{datetime.now():%H:%M:%S} {text}", bad))
    state = {"rules": None, "reset_at": None, "pending_shot": None}

    def new_rules():
        state["rules"] = ExamRules(
            cfg,
            on_warning=lambda n: add_log(f"WARNING {n}/{cfg['MAX_WARNINGS']} ({det.o['away_why']})"),
            on_kick=lambda code: state.update(pending_shot=code),
        )

    new_rules()
    calib_until, calib_samples, calib_noise = 0.0, [], []
    t0 = time.monotonic()
    last_ms, frames, fps, fps_t = -1, 0, 0, time.monotonic()
    os.makedirs(SHOTS_DIR, exist_ok=True)
    add_log("press c to calibrate")

    # Photo collection for training
    for sub in ("phone", "no_phone"):
        os.makedirs(os.path.join(DATASET_DIR, sub), exist_ok=True)
    count = lambda sub: len([f for f in os.listdir(os.path.join(DATASET_DIR, sub)) if f.endswith(".jpg")])
    counts = {"phone": count("phone"), "no_phone": count("no_phone")}
    rec, last_save = None, 0.0

    def save_photo(img, sub):
        name = f"{sub}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
        cv2.imwrite(os.path.join(DATASET_DIR, sub, name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        counts[sub] += 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)          # mirror, like a selfie camera
        now = time.monotonic() - t0
        clean = frame.copy()                # for training photos, before anything is drawn
        ts_ms = max(int(now * 1000), last_ms + 1)   # MediaPipe needs increasing timestamps
        last_ms = ts_ms

        o = det.analyze(frame, ts_ms)
        rules = state["rules"]

        # Calibration in progress
        calib_left = calib_until - now
        if calib_left > 0:
            calib_noise.append(det.mic.rms)
            if o["faces"] == 1 and o["blink"] < 0.5:
                calib_samples.append(dict(yaw=o["yaw"], pitch=o["pitch"], eye_h=o["eye_h"], eye_v=o["eye_v"]))
        elif calib_until:
            calib_until = 0.0
            ok_cal = det.finish_calibration(calib_samples, calib_noise)
            add_log("calibrated" if ok_cal else "calibration failed: face not visible", not ok_cal)
            new_rules()
            rules = state["rules"]

        status = rules.update(o, now) if det.calibrated and calib_left <= 0 else "-"

        # A removal: log it, save the report screenshot, restart after 3 s
        if state["pending_shot"]:
            code = state["pending_shot"]
            state["pending_shot"] = None
            shot = report_screenshot(frame, o, code, rules.warnings, cfg["MAX_WARNINGS"])
            name = os.path.join(SHOTS_DIR, f"{datetime.now():%Y%m%d_%H%M%S}_{code.lower()}.jpg")
            cv2.imwrite(name, shot)
            add_log(f"WOULD REMOVE: {REASONS[code]}", True)
            state["reset_at"] = now + 3
        if state["reset_at"] and now >= state["reset_at"]:
            state["reset_at"] = None
            new_rules()

        frames += 1
        if time.monotonic() - fps_t >= 1:
            fps, frames, fps_t = frames, 0, time.monotonic()

        if rec and now - last_save >= SAVE_EVERY:
            save_photo(clean, rec)
            last_save = now

        view = frame.copy()
        draw_camera(view, o)
        if rec:
            cv2.circle(view, (24, 24), 10, (0, 0, 255), -1)
            cv2.putText(view, f"REC {rec}", (42, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        panel = draw_panel(view.shape[0], o, det, state["rules"], status, cfg, log, max(calib_left, 0), fps,
                           rec, (counts["phone"], counts["no_phone"]))
        cv2.imshow("Exam monitor - live camera test", np.hstack([view, panel]))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            calib_until, calib_samples, calib_noise = now + cfg["CALIBRATION_SECONDS"], [], []
            add_log("calibrating: look at the screen, stay quiet")
        if key == ord("r"):
            new_rules()
            add_log("rules reset")
        if key == ord("o"):
            ok_switch = det.set_phone_source("mediapipe" if det.phone_source == "ours" else "ours")
            add_log(f"phone model: {det.phone_source}" if ok_switch else "models/best.onnx not found")
        if key == ord("m"):
            det.load_object_model("lite0" if det.object_model == "lite2" else "lite2")
            add_log(f"object model {det.object_model}")
        if key in (ord("p"), ord("n")):
            sub = "phone" if key == ord("p") else "no_phone"
            rec = None if rec == sub else sub
            add_log(f"recording {sub} photos" if rec else "recording stopped")
        if key == ord(" "):
            save_photo(clean, "phone")
            add_log("saved 1 phone photo")
        if key == ord("a"):
            det.all_objects = not det.all_objects
            det.load_object_model(det.object_model)
            add_log("showing all objects" if det.all_objects else "people and phones only")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Screenshots of removals are in {SHOTS_DIR}")
    print(f"Training photos: {counts['phone']} with phone, {counts['no_phone']} without, in {DATASET_DIR}")


if __name__ == "__main__":
    main()
