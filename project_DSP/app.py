# ======================================================================
# Pyramids Bank: a website that only opens for people who log in with their face
#
# The recognition "brain" is the same as live_camera.py:
#   face crop -> anti-aliased resize -> homomorphic filter + histogram equalization
#   -> Gabor filter bank (FFT) -> PCA + LDA -> nearest face (cosine distance)
# Anti-spoofing: every camera frame is also checked by MiniFASNet and an FFT
# (moire) check, so a printed photo or a video on a phone cannot log in.
# Look-alikes: the best match must be clearly closer than the next person.
# Two stages: the DSP model answers first, then the deep check (SFace) confirms it.
# Duress: a person forced to sign in blinks twice quickly. The login looks normal,
# but the account shown is a decoy and the admin gets an alert.
#
# Pages
#   /login   face login with the camera
#   /        protected home page (only after a face login)
#   /admin   admins only: people, access rights, threshold, access log
#   /setup   first run: shows how to register the first person
#
# Linked with live_camera.py: new people are registered in the camera app (key r).
# Anyone the camera app knows can sign in here, and new photos are learned automatically.
#
# Run from the terminal, inside the project folder:
#   python3.14 app.py
# then open  http://localhost:8000  in Chrome or Safari.
# ======================================================================


# %% Section 1: Imports and settings
import csv
import json
import os
import random
import secrets
import shutil
import threading
import time
import traceback
import uuid
import webbrowser
from collections import Counter, deque
from datetime import datetime, timedelta
from functools import wraps

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.exceptions import HTTPException

import live_camera as engine          # detection, features, PCA + LDA, training

BASE_DIR = engine.BASE_DIR
USERS_PATH = os.path.join(BASE_DIR, "users.json")         # who may log in, and their role
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")   # threshold chosen in the admin page
LOG_PATH = os.path.join(BASE_DIR, "access_log.csv")       # every login attempt
DEBUG_PATH = os.path.join(BASE_DIR, "login_debug.csv")    # every login frame (LOGIN_DEBUG)
SECRET_PATH = os.path.join(BASE_DIR, ".secret_key")       # signs the login cookie

PORT = 8000                  # 5000 is taken by AirPlay on macOS
LOGIN_VOTES = 6              # look at the last 6 camera frames...
LOGIN_NEEDED = 4             # ...and log in when the same allowed person wins 4 of them
LOGIN_SECONDS = 3.0          # but watch the face at least 3 seconds: time for the double blink
LOGIN_DEBUG = True           # write every login frame to login_debug.csv (to check the blinks)
SESSION_MINUTES = 30         # automatic logout after 30 minutes
DENIED_LOG_GAP = 10          # seconds between two "denied" log lines for the same browser
REGISTER_SHOTS = sum(n for _, n in engine.REGISTER_STEPS)     # 15 photos (+ 12 generated views)


# %% Section 2: Storage (users, settings, access log)
def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_users():
    """{"u41": {"name": "Abdelrhman", "role": "admin", "allowed": true, "created": "..."}}
    People registered in the camera app (live_camera.py, names.json) are added as users,
    so everyone the camera knows can sign in. If there is no admin yet, the first one
    registered becomes the admin."""
    users = load_json(USERS_PATH, {})
    # forget users whose photo folder was deleted by hand
    users = {pid: u for pid, u in users.items() if os.path.isdir(os.path.join(engine.DATA_DIR, pid))}
    changed = False
    for pid, name in engine.load_names().items():            # registered in the camera app
        folder = os.path.join(engine.DATA_DIR, pid)
        if pid in users and users[pid]["name"] != name:       # folder number reused by someone new
            users.pop(pid)
        if pid not in users and os.path.isdir(folder):
            created = datetime.fromtimestamp(os.path.getctime(folder)).strftime("%Y-%m-%d %H:%M")
            users[pid] = {"name": name, "role": "user", "allowed": True, "created": created,
                          "looks_like": []}
            changed = True
    if users and not any(u["role"] == "admin" for u in users.values()):
        first = min(users, key=lambda pid: users[pid]["created"])
        users[first]["role"] = "admin"
        changed = True
    if changed:
        save_users(users)
    return users


def save_users(users):
    save_json(USERS_PATH, users)


def get_threshold():
    return load_json(SETTINGS_PATH, {}).get("threshold", engine.THRESHOLD)


def set_threshold(value):
    settings = load_json(SETTINGS_PATH, {})
    settings["threshold"] = round(float(value), 2)
    save_json(SETTINGS_PATH, settings)


def log_access(name, result, distance=None):
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "name", "result", "distance"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, result,
                         "" if distance is None else f"{distance:.3f}"])


def read_log(limit=50, name=None):
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if name is not None:
        rows = [r for r in rows if r["name"] == name]
    return rows[::-1][:limit]                       # newest first


def has_admin():
    return any(u["role"] == "admin" for u in load_users().values())


# %% Section 3: The recognition engine (shared by all browser requests)
class FaceEngine:
    """Holds the trained model. A lock makes sure only one request uses the
    detector and the model at a time (OpenCV's detector is not thread-safe)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model = engine.load_or_train()
        self.detector = engine.load_detector()
        self.spoof = engine.load_anti_spoof()            # YuNet + MiniFASNet (real face or not)
        self.deep = engine.load_deep()                   # stage 2: SFace (None = DSP only)
        self.yunet = engine.load_yunet()
        self.training = False
        self.message = "Model ready"
        self.last_check = 0.0                            # last time we looked for new photos

    def analyse(self, gray):
        """Return a list of (box, label, distance, margin, deep), biggest face first.
        deep = the stage 2 answer (live_camera.deep_match), or None."""
        with self.lock:
            boxes = sorted(engine.detect_faces(gray, self.detector),
                           key=lambda b: b[2] * b[3], reverse=True)
            deep = engine.deep_check_faces(gray, boxes, self.yunet, self.deep, self.model)
            return [(box, *engine.recognize(self.model, engine.crop_face(gray, box)), d)
                    for box, d in zip(boxes, deep)]

    def spoof_check(self, bgr):
        """Real face or photo / screen? (see live_camera Section 5)"""
        with self.lock:
            return engine.spoof_check(bgr, self.spoof)

    def retrain_if_new_photos(self):
        """Someone was registered (or got more photos) in the camera app while the website
        runs: the photo list no longer matches the model, so train again. Checked at most
        every 5 seconds."""
        if self.training or time.time() - self.last_check < 5:
            return
        self.last_check = time.time()
        if self.model["files"] != [rel for _, rel in engine.dataset_files()]:
            self.retrain_in_background()

    def retrain_in_background(self):
        def worker():
            self.training, self.message = True, "Updating the model with the new photos..."
            try:
                new_model = engine.train_model()
                with self.lock:
                    self.model = new_model
                self.message = "Model ready"
            except Exception as e:                    # keep the old model if training fails
                self.message = f"Training failed: {e}"
            self.training = False
        threading.Thread(target=worker, daemon=True).start()


# %% Section 4: Flask app, login checks, reading camera frames
app = Flask(__name__)

if not os.path.exists(SECRET_PATH):                  # random key, created once
    with open(SECRET_PATH, "w") as f:
        f.write(secrets.token_hex(32))
with open(SECRET_PATH) as f:
    app.secret_key = f.read().strip()

FACE = None            # the FaceEngine, created when the website starts (Section 9)
LOGIN_STATE = {}       # browser id -> recent votes and last "denied" log time
REG_BUFFERS = {}       # browser id -> photos collected during registration


def browser_id():
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return session["sid"]


def current_user():
    """The logged-in user (dict), or None. Also applies the automatic logout."""
    pid = session.get("user")
    if pid is None:
        return None
    if time.time() - session.get("login_time", 0) > SESSION_MINUTES * 60:
        session.pop("user", None)
        return None
    user = load_users().get(pid)
    if user is None or not user["allowed"]:          # deleted or blocked meanwhile
        session.pop("user", None)
        return None
    user = dict(user, pid=pid)
    if session.get("duress"):                        # signed in under threat: no admin rights
        user["role"] = "user"
    return user


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if current_user() is None:
            return redirect(url_for("setup_page" if not has_admin() else "login_page"))
        return view(*args, **kwargs)
    return wrapper


def admin_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        user = current_user()
        if user is None or user["role"] != "admin":
            if request.path.startswith("/api/"):
                return jsonify(error="Admins only"), 403
            return redirect(url_for("login_page"))
        return view(*args, **kwargs)
    return wrapper


def can_register():
    """Admins can register people. Before the first admin exists, anyone can (setup)."""
    user = current_user()
    return (user is not None and user["role"] == "admin") or not has_admin()


@app.errorhandler(Exception)
def api_error(e):
    """If something breaks while answering the camera, print the full error in the
    terminal and send the message to the page (instead of an HTML error page)."""
    if isinstance(e, HTTPException):              # normal errors like 404 stay as they are
        return e
    traceback.print_exc()
    if request.path.startswith("/api/"):
        return jsonify(error=f"{type(e).__name__}: {e}"), 500
    return f"Server error: {type(e).__name__}: {e}", 500


def read_frame():
    """The browser sends one camera frame as JPEG bytes -> (color image, grayscale image).
    Color is needed by the anti-spoofing model, gray by the recognition."""
    data = np.frombuffer(request.get_data(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not read the image")
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def is_lookalike(users, label, deep=None):
    """Twins and look-alikes (lookalikes.json from the camera app) need a clearer win."""
    return bool(users.get(label, {}).get("looks_like")) or engine.is_lookalike(
        engine.load_lookalikes(), label, deep)


def faces_json(results, users, threshold, live=True):
    """Boxes and names for the page. live: anti-spoofing result for the biggest face."""
    out = []
    for i, ((x, y, w, h), label, dist, margin, deep) in enumerate(results):
        answer = engine.decide(label, dist, margin, deep, threshold, is_lookalike(users, label, deep))
        known = answer in users
        if i == 0 and not live:
            name = "Fake face"
        elif known:
            name = users[answer]["name"]
        elif answer == "sunglasses":
            name = "Sunglasses"                      # dark glasses hide the eyes: no sign in
        elif answer == "unsure" or (label in users and dist < threshold):
            name = "Not sure"                        # close to two people (look-alikes)
        else:
            name = "Unknown"
        out.append({"box": [int(x), int(y), int(w), int(h)], "name": name,
                    "known": bool(known and (i > 0 or live)), "distance": round(float(dist), 3)})
    return out


# %% Section 5: Pages
DEMO_SHOPS = [("Supermarket", "bag", -48.20), ("Coffee Shop", "coffee", -6.50), ("Salary", "salary", 2400.00),
              ("Electricity Bill", "bolt", -61.75), ("Online Store", "bag", -129.99), ("Mobile Top Up", "phone", -15.00),
              ("Transfer from Sara", "transfer", 150.00), ("Fuel Station", "car", -42.30)]


def demo_bank(pid, decoy=False):
    """Made-up accounts and transactions for the dashboard (the same every time for one person).
    decoy: signed in under threat, so the balances shown are tiny."""
    rng = random.Random(pid)                         # seeded by the person id
    checking = round(rng.uniform(1500, 9000), 2)
    savings = round(rng.uniform(5000, 25000), 2)
    if decoy:
        checking, savings = round(rng.uniform(20, 90), 2), round(rng.uniform(0, 15), 2)
    today = datetime.now()
    shops = rng.sample(DEMO_SHOPS, 6)
    transactions = [{"name": n, "icon": ic, "amount": a,
                     "date": (today - timedelta(days=i * 2 + rng.randint(0, 1))).strftime("%b %d")}
                    for i, (n, ic, a) in enumerate(shops)]
    return {"checking": checking, "savings": savings,
            "checking_no": rng.randint(1000, 9999), "savings_no": rng.randint(1000, 9999),
            "transactions": transactions}


@app.route("/")
@login_required
def home():
    user = current_user()
    hour = datetime.now().hour
    greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    history = read_log(6, name=user["name"])
    for row in history:                              # the person never sees the duress alert
        if row["result"].startswith("granted"):
            row["result"] = "granted"
    last_distance = next((r["distance"] for r in history if r["result"] == "granted"), "")
    return render_template("home.html", user=user, greeting=greeting, bank=demo_bank(user["pid"], session.get("duress", False)),
                           login_time=datetime.fromtimestamp(session["login_time"]).strftime("%H:%M"),
                           history=history, last_distance=last_distance,
                           session_minutes=SESSION_MINUTES)


@app.route("/favicon.ico")
def favicon():
    return redirect(url_for("static", filename="favicon.svg"))


@app.route("/login")
def login_page():
    if not has_admin():
        return redirect(url_for("setup_page"))
    if current_user() is not None:
        return redirect(url_for("home"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login_page"))


@app.route("/setup")
def setup_page():
    if has_admin():
        return redirect(url_for("login_page"))
    return render_template("camera_register.html", setup=True, people=len(load_users()))


@app.route("/admin")
@admin_required
def admin_page():
    users = load_users()
    for pid, u in users.items():
        u["photos"] = len(os.listdir(os.path.join(engine.DATA_DIR, pid)))
    log = read_log(50)
    alerts = [r for r in log if "DURESS" in r["result"]]   # someone signed in under threat
    return render_template("admin.html", user=current_user(), users=users,
                           threshold=get_threshold(), log=log, alerts=alerts)


@app.route("/register")
@admin_required
def register_page():
    """New people are registered in the camera app: this page explains how."""
    return render_template("camera_register.html", setup=False, people=len(load_users()),
                           user=current_user())


# %% Section 6: Face login API (anti-spoofing + recognition + voting)
def grant(pid, users, dist, duress=False):
    """Sign in. duress: the person blinked twice quickly (secret signal, someone is forcing
    them). The page looks exactly the same, but the account shown is a decoy and the
    admin sees an alert in the access log."""
    session["user"], session["login_time"] = pid, time.time()
    session["duress"] = duress
    log_access(users[pid]["name"], "granted (DURESS ALERT)" if duress else "granted", dist)
    return jsonify(status="granted", name=users[pid]["name"], redirect=url_for("home"))


def deny(state, name, status, dist):
    """Reset the votes, write the log line (not more than once every few seconds).
    The blink counter is kept: the person is still in front of the camera."""
    state["votes"].clear()
    state["confirmed"] = None
    if time.time() - state["last_denied"] > DENIED_LOG_GAP:
        log_access(name, f"denied ({status})", dist)    # blocked / unknown / fake face
        state["last_denied"] = time.time()


def frame_vote(results, check, users, threshold):
    """What this frame says: a person id, "fake" (photo or screen), "unsure" (close to a
    registered person but too close to another one too: look-alikes), "sunglasses"
    (dark glasses hide the eyes), or None (nobody known)."""
    if check is None:                                # YuNet did not see the face well: no decision
        return None
    if not check["live"]:
        return "fake"
    _, label, dist, margin, deep = results[0]        # the biggest face decides
    answer = engine.decide(label, dist, margin, deep, threshold, is_lookalike(users, label, deep))
    if answer in users or answer in ("unsure", "sunglasses"):   # both stages (DSP + deep check)
        return answer
    if label in users and dist < threshold:
        return "unsure"
    return None


def debug_frame(deep, closed, vote, state):
    """One line per login frame: time, eye value, eyes closed, vote, blinks so far, signal."""
    new = not os.path.exists(DEBUG_PATH)
    with open(DEBUG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "eye_value", "level", "closed", "vote", "blinks", "double_blink"])
        w.writerow([round(time.time(), 3), "" if deep is None else round(deep["eyes"], 4),
                    round(state["blink"].level, 3), int(closed), vote,
                    len(state["blink"].blinks()), int(state["blink"].duress())])


@app.route("/api/login/frame", methods=["POST"])
def api_login_frame():
    if current_user() is not None:
        return jsonify(status="granted", redirect=url_for("home"))
    try:
        bgr, gray = read_frame()
    except ValueError as e:
        return jsonify(error=str(e)), 400

    FACE.retrain_if_new_photos()                     # new people from the camera app?
    sid = browser_id()
    state = LOGIN_STATE.setdefault(sid, {"votes": deque(maxlen=LOGIN_VOTES), "last_denied": 0.0,
                                         "blink": engine.BlinkCounter()})
    votes = state["votes"]
    users, threshold = load_users(), get_threshold()
    results = FACE.analyse(gray)
    check = FACE.spoof_check(bgr)                    # real face, or photo / screen?
    if not results:
        if time.time() - state.get("last_face", 0) < 1.0:   # face lost for a moment (a blink): keep going
            return jsonify(status="checking", faces=[], progress=0)
        votes.clear()
        state["blink"], state["confirmed"] = engine.BlinkCounter(), None
        return jsonify(status="no_face", faces=[], progress=0)
    state["last_face"] = time.time()
    deep = results[0][4]                             # secret duress signal: double blink
    state["blink"].update(None if deep is None else deep["eyes"])

    vote = frame_vote(results, check, users, threshold)
    closed = state["blink"].closed_now()
    if not closed:                                   # eyes closed (blinking): this frame does not vote
        votes.append(vote)
    if LOGIN_DEBUG:
        debug_frame(deep, closed, vote, state)
    if not votes:
        return jsonify(status="checking", faces=[], progress=0)
    faces = faces_json(results, users, threshold, live=check is None or check["live"])
    spoof_info = {} if check is None else {"real": round(check["real"], 2), "moire": round(check["moire"], 2)}
    dist = results[0][2]
    winner, count = Counter(votes).most_common(1)[0]

    if winner == "fake" and count >= LOGIN_NEEDED:   # 4 of 6 frames: photo or screen
        deny(state, "Unknown", "fake face", dist)
        return jsonify(status="fake", faces=faces, progress=0, **spoof_info)
    if winner == "unsure" and count >= LOGIN_NEEDED:  # looks like two registered people
        deny(state, "Unknown", "look-alike, not sure", dist)
        return jsonify(status="unsure", faces=faces, progress=0, **spoof_info)
    if winner == "sunglasses" and count >= LOGIN_NEEDED:  # dark glasses: the eyes must be seen
        deny(state, "Unknown", "sunglasses", dist)
        return jsonify(status="sunglasses", faces=faces, progress=0, **spoof_info)
    if winner not in (None, "fake", "unsure", "sunglasses") and count >= LOGIN_NEEDED:
        state["confirmed"] = winner                  # recognized: now only wait for the time
    person = state.get("confirmed")
    if person is not None:
        watched = time.time() - state["blink"].frames[0][0]       # since the face appeared
        if watched < LOGIN_SECONDS or state["blink"].waiting():   # time to blink twice
            return jsonify(status="checking", faces=faces, progress=min(watched / LOGIN_SECONDS, 0.95),
                           **spoof_info)
        votes.clear()
        duress = state["blink"].duress()
        state["blink"], state["confirmed"] = engine.BlinkCounter(), None
        if users[person]["allowed"]:
            return grant(person, users, dist, duress)
        deny(state, users[person]["name"], "blocked", dist)
        return jsonify(status="blocked", name=users[person]["name"], faces=faces, progress=0)
    if len(votes) == LOGIN_VOTES and Counter(votes)[None] >= LOGIN_NEEDED:
        deny(state, "Unknown", "unknown", dist)
        return jsonify(status="unknown", name="Unknown", faces=faces, progress=0)
    people = [v for v in votes if v not in (None, "fake", "unsure", "sunglasses")]
    best = Counter(people).most_common(1)[0][1] if people else 0
    return jsonify(status="checking", faces=faces, progress=min(best, LOGIN_NEEDED) / LOGIN_NEEDED,
                   **spoof_info)


# %% Section 7: Registration API (admins, or the first-run setup)
@app.route("/api/register/start", methods=["POST"])
def api_register_start():
    if not can_register():
        return jsonify(error="Admins only"), 403
    data = request.get_json(force=True)
    name = data.get("name", "").strip()
    if not name or len(name) > 30:
        return jsonify(error="Please type a name (up to 30 characters)"), 400
    if FACE.training:
        return jsonify(error="The model is still updating, try again in a few seconds"), 409
    role = "admin" if not has_admin() else data.get("role", "user")
    REG_BUFFERS[browser_id()] = {"name": name, "role": role, "faces": [], "vecs": [], "last": 0.0,
                                 "lookalike_ok": bool(data.get("lookalike"))}   # admin: "has a twin"
    return jsonify(ok=True, total=REGISTER_SHOTS, instruction=engine.register_instruction(0))


@app.route("/api/register/frame", methods=["POST"])
def api_register_frame():
    if not can_register():
        return jsonify(error="Admins only"), 403
    buf = REG_BUFFERS.get(browser_id())
    if buf is None:
        return jsonify(error="Registration not started"), 400
    bgr, gray = read_frame()
    results = FACE.analyse(gray)
    faces = [{"box": [int(v) for v in r[0]], "name": "", "known": True, "distance": 0} for r in results]
    if len(results) != 1:
        msg = "No face found, look at the camera" if not results else "Only one person should be visible"
        return jsonify(count=len(buf["faces"]), total=REGISTER_SHOTS, faces=faces, warning=msg,
                       instruction=engine.register_instruction(len(buf["faces"])))
    check = FACE.spoof_check(bgr)
    if check is not None and not check["live"]:      # nobody can register a photo or a screen
        return jsonify(count=len(buf["faces"]), total=REGISTER_SHOTS, faces=faces,
                       warning="Fake face: use a real face, not a photo or a screen",
                       instruction=engine.register_instruction(len(buf["faces"])))
    warning = ""
    if time.time() - buf["last"] >= engine.REGISTER_GAP:
        box = results[0][0]
        names = {pid: u["name"] for pid, u in load_users().items()}
        ok, vec, warning, _ = engine.check_register_shot(FACE.model, engine.crop_face(gray, box),
                                                      buf["vecs"], buf["name"], names, get_threshold(),
                                                      buf["lookalike_ok"])
        if ok:                                   # same person as the earlier photos: keep it
            buf["faces"].append(engine.wide_crop(gray, box))
            buf["vecs"].append(vec)
        buf["last"] = time.time()
    count = len(buf["faces"])
    return jsonify(count=count, total=REGISTER_SHOTS, faces=faces, warning=warning,
                   instruction=engine.register_instruction(count), done=count >= REGISTER_SHOTS)


@app.route("/api/register/finish", methods=["POST"])
def api_register_finish():
    if not can_register():
        return jsonify(error="Admins only"), 403
    buf = REG_BUFFERS.pop(browser_id(), None)
    if buf is None or len(buf["faces"]) < REGISTER_SHOTS:
        return jsonify(error="Not enough photos"), 400
    pid = engine.save_person_images(buf["name"], buf["faces"])     # 15 photos + generated views
    users = load_users()
    old = users.get(pid, {})
    users[pid] = {"name": buf["name"], "role": old.get("role", buf["role"]),
                  "allowed": old.get("allowed", True),
                  "created": old.get("created", datetime.now().strftime("%Y-%m-%d %H:%M")),
                  "looks_like": old.get("looks_like", [])}
    # look-alikes (twins, siblings): both people get the stricter margin from now on
    similar = {o: d for o, d in engine.look_alikes(FACE.model, buf["vecs"], pid).items() if o in users}
    for other in similar:
        users[pid]["looks_like"] = sorted(set(users[pid]["looks_like"]) | {other})
        users[other]["looks_like"] = sorted(set(users[other].get("looks_like", [])) | {pid})
    save_users(users)
    FACE.retrain_in_background()
    warning = ""
    if similar:
        names = ", ".join(users[o]["name"] for o in similar)
        warning = (f"{buf['name']} looks very similar to {names}. Both will need a clearer match "
                   f"to sign in.")
    return jsonify(ok=True, pid=pid, warning=warning,
                   redirect=url_for("admin_page") if current_user() else url_for("login_page"))


# %% Section 8: Admin API (access rights, roles, delete, threshold, status)
def last_admin(users, pid):
    admins = [k for k, u in users.items() if u["role"] == "admin" and u["allowed"]]
    return admins == [pid]


@app.route("/api/users/<pid>/allowed", methods=["POST"])
@admin_required
def api_toggle_allowed(pid):
    users = load_users()
    if pid not in users:
        return jsonify(error="No such user"), 404
    if users[pid]["allowed"] and last_admin(users, pid):
        return jsonify(error="You cannot block the last admin"), 400
    users[pid]["allowed"] = not users[pid]["allowed"]
    save_users(users)
    return jsonify(ok=True, allowed=users[pid]["allowed"])


@app.route("/api/users/<pid>/role", methods=["POST"])
@admin_required
def api_toggle_role(pid):
    users = load_users()
    if pid not in users:
        return jsonify(error="No such user"), 404
    if users[pid]["role"] == "admin" and last_admin(users, pid):
        return jsonify(error="There must be at least one admin"), 400
    users[pid]["role"] = "user" if users[pid]["role"] == "admin" else "admin"
    save_users(users)
    return jsonify(ok=True, role=users[pid]["role"])


@app.route("/api/users/<pid>/delete", methods=["POST"])
@admin_required
def api_delete_user(pid):
    users = load_users()
    if pid not in users:
        return jsonify(error="No such user"), 404
    if pid == current_user()["pid"]:
        return jsonify(error="You cannot delete yourself"), 400
    if FACE.training:
        return jsonify(error="The model is updating, try again in a few seconds"), 409
    shutil.rmtree(os.path.join(engine.DATA_DIR, pid))      # the person's photos
    users.pop(pid)
    save_users(users)
    names = engine.load_names()
    names.pop(pid, None)
    engine.save_names(names)
    FACE.retrain_in_background()
    return jsonify(ok=True)


@app.route("/api/settings", methods=["POST"])
@admin_required
def api_settings():
    value = float(request.get_json(force=True).get("threshold", engine.THRESHOLD))
    set_threshold(min(max(value, 0.05), 0.6))
    return jsonify(ok=True, threshold=get_threshold())


@app.route("/api/status")
def api_status():
    FACE.retrain_if_new_photos()
    return jsonify(training=FACE.training, message=FACE.message, people=len(load_users()))


# %% Section 9: Start the website
if __name__ == "__main__":
    print("Loading the face model (the first run trains it, about 30 seconds)...")
    FACE = FaceEngine()
    url = f"http://localhost:{PORT}"
    print(f"\nPyramids Bank is running:  {url}\nPress Ctrl+C to stop.\n")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True, debug=False)
