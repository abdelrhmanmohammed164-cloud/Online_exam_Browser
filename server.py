# ======================================================================
# Exam server: the exam website opens only for faces registered in the
# DSP face recognition project (project_DSP).
#
#   face gate   the browser sends camera frames, the DSP model (+ SFace check and
#               anti-spoofing) must recognize the same registered person in 4 of the
#               last 6 frames. No name or ID is typed.
#   one try     each registered person can start the exam once (exam/records/attempts.json)
#   questions   exam/questions.json (the answers never leave the server)
#   results     exam/records/results.csv + screenshots, and the Google Sheet / Drive
#               through Apps Script when APPS_SCRIPT_URL is set in web/config.js
#
# The camera rules (looking away, phone, second person, talking, tabs...) still run in
# the browser (web/detectors.js, web/rules.js), as before.
#
# Run (with the same Python that runs project_DSP, it needs its packages + flask):
#   python3.14 server.py
# then open  http://localhost:8080
# ======================================================================


# %% Section 1: Imports and settings
import base64
import csv
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.request
import uuid
from collections import Counter, deque
from datetime import datetime

from flask import Flask, jsonify, request, send_from_directory, session

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")
EXAM_DIR = os.path.join(HERE, "exam")
QUESTIONS_PATH = os.path.join(EXAM_DIR, "questions.json")
RECORDS_DIR = os.environ.get("EXAM_RECORDS_DIR", os.path.join(EXAM_DIR, "records"))   # on the online server: a disk that is kept
ATTEMPTS_PATH = os.path.join(RECORDS_DIR, "attempts.json")   # who started, answers, status
RESULTS_PATH = os.path.join(RECORDS_DIR, "results.csv")      # one line per student (open it in Excel)
GATE_LOG_PATH = os.path.join(RECORDS_DIR, "gate_log.csv")    # every face gate decision
SHOTS_DIR = os.path.join(RECORDS_DIR, "screenshots")
SECRET_PATH = os.path.join(RECORDS_DIR, ".secret_key")

# The DSP project: inside this folder (project_DSP), or set DSP_DIR
DSP_DIR = os.environ.get("DSP_DIR", os.path.join(HERE, "project_DSP"))

PORT = int(os.environ.get("PORT", 8080))   # project_DSP's bank site uses 8000
GATE_VOTES = 6               # look at the last 6 frames...
GATE_NEEDED = 4              # ...and decide when the same answer wins 4 of them
GATE_VALID_MINUTES = 15      # after the face check, the exam must start within 15 minutes
TIME_GRACE_SECONDS = 30      # answers are still accepted this long after the time ends
UNLIMITED_NAMES = ["Abdelrhman"]   # these registered names can take the exam again and again (for testing)


# %% Section 2: Load the DSP face model
# the DSP folder comes first in the path, so its own live_camera.py and app.py are the ones imported
if not os.path.isdir(DSP_DIR):
    sys.exit(f"DSP project not found: {DSP_DIR}\nSet DSP_DIR to the project_DSP folder.")
sys.path.insert(0, DSP_DIR)
for name in ("live_camera", "app"):
    sys.modules.pop(name, None)
import app as dsp            # noqa: E402  project_DSP/app.py (its FaceEngine, users, decisions)

FACE = None                  # dsp.FaceEngine, created at start (Section 7)


# %% Section 3: Files
LOCK = threading.Lock()      # attempts.json is read and written by many requests


def load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_exam():
    exam = load_json(QUESTIONS_PATH, None)
    if not exam or not exam.get("questions"):
        raise RuntimeError(f"No questions in {QUESTIONS_PATH}")
    return exam


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_csv(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def unlimited(name):
    return name.strip().lower() in [n.strip().lower() for n in UNLIMITED_NAMES]


def archive_old_try(attempts, pid):
    """Unlimited people: keep the finished try under pid#1, pid#2, ... so a new one can start."""
    if pid in attempts and attempts[pid]["status"] != "In exam":
        n = 1
        while f"{pid}#{n}" in attempts:
            n += 1
        attempts[f"{pid}#{n}"] = attempts.pop(pid)


def gate_log(name, result):
    append_csv(GATE_LOG_PATH, ["time", "name", "result"], [now_text(), name, result])


def apps_script_url():
    """The Apps Script link from web/config.js (empty while it still says PASTE...)."""
    with open(os.path.join(WEB_DIR, "config.js"), encoding="utf-8") as f:
        m = re.search(r'APPS_SCRIPT_URL:\s*"([^"]*)"', f.read())
    url = m.group(1) if m else ""
    return "" if not url or url.startswith("PASTE") else url


def send_to_sheet(body):
    """Report to the Google Sheet / Drive (Apps Script), in the background, 3 tries."""
    url = apps_script_url()
    if not url:
        return

    def worker():
        data = json.dumps(body).encode()
        for _ in range(3):
            try:
                req = urllib.request.Request(url, data=data, headers={"Content-Type": "text/plain;charset=utf-8"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    answer = json.loads(r.read().decode() or "{}")
                if body["action"] == "start" and answer.get("token"):
                    with LOCK:
                        attempts = load_json(ATTEMPTS_PATH, {})
                        if body["id"] in attempts:
                            attempts[body["id"]]["sheet_token"] = answer["token"]
                            save_json(ATTEMPTS_PATH, attempts)
                return
            except Exception as e:
                print("Apps Script:", e)
                time.sleep(2)
    threading.Thread(target=worker, daemon=True).start()


def sheet_body(action, pid, a, **extra):
    return {"action": action, "id": pid, "name": a["name"], "token": a.get("sheet_token", ""), **extra}


# %% Section 4: Flask app and the signed-in student
app = Flask(__name__, static_folder=None)
os.makedirs(SHOTS_DIR, exist_ok=True)
if not os.path.exists(SECRET_PATH):
    with open(SECRET_PATH, "w") as f:
        f.write(secrets.token_hex(32))
with open(SECRET_PATH) as f:
    app.secret_key = f.read().strip()
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
if os.environ.get("EXAM_HTTPS"):                   # online (https): the login cookie only travels over https
    app.config.update(SESSION_COOKIE_SECURE=True, SESSION_COOKIE_SAMESITE="Lax")
GATE = {}                    # browser id -> recent face votes


def browser_id():
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return session["sid"]


def student():
    """(pid, name) of the person the face gate let in, or (None, None)."""
    pid = session.get("pid")
    if pid is None:
        return None, None
    return pid, session.get("name", "")


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/<path:path>")
def web_files(path):
    return send_from_directory(WEB_DIR, path)


# %% Section 5: Face gate
@app.route("/api/face/frame", methods=["POST"])
def api_face_frame():
    pid, name = student()
    if pid is not None:
        with LOCK:
            a = load_json(ATTEMPTS_PATH, {}).get(pid)
        if a is None or (a["status"] == "In exam" and not session.get("exam")) or unlimited(name):
            return jsonify(status="granted", name=name)
        session.clear()                          # this person already used the one try
        return jsonify(status="taken", name=name, progress=0)
    data = dsp.np.frombuffer(request.get_data(), dsp.np.uint8)
    bgr = dsp.cv2.imdecode(data, dsp.cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="Could not read the image"), 400
    gray = dsp.cv2.cvtColor(bgr, dsp.cv2.COLOR_BGR2GRAY)

    FACE.retrain_if_new_photos()                 # someone registered in the DSP camera app?
    votes = GATE.setdefault(browser_id(), deque(maxlen=GATE_VOTES))
    results = FACE.analyse(gray)
    if not results:
        votes.clear()
        return jsonify(status="no_face", progress=0)
    if len(results) > 1:                         # only the student may be in front of the camera
        votes.clear()
        return jsonify(status="multiple", progress=0)

    users, threshold = dsp.load_users(), dsp.get_threshold()
    check = FACE.spoof_check(bgr)                # real face, or photo / screen?
    votes.append(dsp.frame_vote(results, check, users, threshold))
    winner, count = Counter(votes).most_common(1)[0]
    if count < GATE_NEEDED:
        people = [v for v in votes if v in users]
        best = Counter(people).most_common(1)[0][1] if people else 0
        return jsonify(status="checking", progress=round(best / GATE_NEEDED, 2))

    votes.clear()
    if winner not in users:                      # None (unknown), fake, unsure, sunglasses
        status = {None: "unknown"}.get(winner, winner)
        gate_log("Unknown", f"denied ({status})")
        return jsonify(status=status, progress=0)

    name = users[winner]["name"]
    with LOCK:
        taken = winner in load_json(ATTEMPTS_PATH, {}) and not unlimited(name)
    if taken:                                    # one try per person
        gate_log(name, "denied (already took the exam)")
        return jsonify(status="taken", name=name, progress=0)
    session["pid"], session["name"], session["gate_time"] = winner, name, time.time()
    gate_log(name, "granted")
    return jsonify(status="granted", name=name, progress=1)


@app.route("/api/session")
def api_session():
    pid, name = student()
    return jsonify(signed_in=pid is not None, name=name, test=not apps_script_url())


# %% Section 6: The exam
def remaining_seconds(a, exam):
    return exam["duration_minutes"] * 60 - (time.time() - a["started_ts"])


def score(a, exam):
    qs = exam["questions"]
    right = sum(1 for i, q in enumerate(qs) if a["answers"].get(str(i)) == q["answer"])
    return right, len(qs)


def close_attempt(pid, a, status, reason=""):
    """Finished or removed: the score is fixed now."""
    right, total = score(a, load_exam())
    a.update(status=status, ended=now_text(), reason=reason, score=f"{right}/{total}")


def write_results(attempts):
    """results.csv is written again from attempts.json, so a screenshot that arrives a
    moment after the removal is in it too."""
    tmp = RESULTS_PATH + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "status", "started", "ended", "reason", "warnings", "score", "answers",
                    "screenshot"])
        for pid, a in attempts.items():
            answers = " ".join(f"{int(i) + 1}:{'ABCDEFGH'[c]}"
                               for i, c in sorted(a["answers"].items(), key=lambda x: int(x[0])))
            w.writerow([pid, a["name"], a["status"], a["started"], a.get("ended", ""), a.get("reason", ""),
                        a.get("warnings", 0), a.get("score", ""), answers, a.get("screenshot", "")])
    os.replace(tmp, RESULTS_PATH)


@app.route("/api/exam/start", methods=["POST"])
def api_exam_start():
    pid, name = student()
    if pid is None:
        return jsonify(ok=False, message="Face check needed."), 401
    if time.time() - session.get("gate_time", 0) > GATE_VALID_MINUTES * 60:
        session.clear()
        return jsonify(ok=False, message="The face check expired. Please check in again."), 401
    exam = load_exam()
    with LOCK:
        attempts = load_json(ATTEMPTS_PATH, {})
        if unlimited(name):
            archive_old_try(attempts, pid)
        if pid in attempts:
            return jsonify(ok=False, message="You have already taken this exam."), 403
        a = {"name": name, "status": "In exam", "started": now_text(), "started_ts": time.time(),
             "answers": {}, "warnings": 0,
             "browser": str((request.get_json(silent=True, force=True) or {}).get("browser", ""))[:200]}
        attempts[pid] = a
        save_json(ATTEMPTS_PATH, attempts)
        write_results(attempts)
    send_to_sheet(sheet_body("start", pid, a, browser=a["browser"]))
    session["exam"] = True
    return jsonify(ok=True, title=exam.get("title", "Exam"), remaining=round(remaining_seconds(a, exam)),
                   questions=[{"question": q["question"], "options": q["options"]} for q in exam["questions"]])


@app.route("/api/exam/answer", methods=["POST"])
def api_exam_answer():
    pid, _ = student()
    body = request.get_json(force=True)
    exam = load_exam()
    with LOCK:
        attempts = load_json(ATTEMPTS_PATH, {})
        a = attempts.get(pid)
        if a is None or a["status"] != "In exam" or not session.get("exam"):
            return jsonify(ok=False), 403
        if remaining_seconds(a, exam) < -TIME_GRACE_SECONDS:
            return jsonify(ok=False, message="Time is up."), 403
        i, choice = int(body["index"]), body.get("choice")
        if not 0 <= i < len(exam["questions"]):
            return jsonify(ok=False), 400
        if choice is None:
            a["answers"].pop(str(i), None)
        elif 0 <= int(choice) < len(exam["questions"][i]["options"]):
            a["answers"][str(i)] = int(choice)
        save_json(ATTEMPTS_PATH, attempts)
    return jsonify(ok=True)


@app.route("/api/exam/event", methods=["POST"])
def api_exam_event():
    """warning / kick / finish from the page (kick may come twice: a quick beacon, then
    again with the screenshot)."""
    pid, _ = student()
    body = request.get_json(force=True, silent=True) or {}
    kind = body.get("type")
    with LOCK:
        attempts = load_json(ATTEMPTS_PATH, {})
        a = attempts.get(pid)
        if a is None:
            return jsonify(ok=False), 403
        in_exam = a["status"] == "In exam"
        if kind == "warning" and in_exam:
            a["warnings"] = int(body.get("warnings", 0))
            send_to_sheet(sheet_body("warning", pid, a, warnings=a["warnings"]))
        elif kind == "kick":
            a["warnings"] = int(body.get("warnings", a.get("warnings", 0)))
            image = body.get("image")
            if image and not a.get("screenshot"):
                fname = f"{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                with open(os.path.join(SHOTS_DIR, fname), "wb") as f:
                    f.write(base64.b64decode(image))
                a["screenshot"] = fname
            if in_exam:
                close_attempt(pid, a, "Kicked", str(body.get("reason", ""))[:200])
            send_to_sheet(sheet_body("kick", pid, a, reason=a["reason"], warnings=a["warnings"],
                                     score=a["score"], **({"image": image} if image else {})))
        elif kind == "finish" and in_exam:
            a["warnings"] = int(body.get("warnings", 0))
            close_attempt(pid, a, "Completed")
            send_to_sheet(sheet_body("finish", pid, a, warnings=a["warnings"], score=a["score"]))
        save_json(ATTEMPTS_PATH, attempts)
        write_results(attempts)
    if kind == "finish" or (kind == "kick" and body.get("image")):
        session.clear()                           # done: the face check is needed again (and refused)
    return jsonify(ok=True)


# %% Section 7: Start
def start():
    """Load the face model (also used by wsgi.py on the online server)."""
    global FACE
    print("Loading the DSP face model...")
    FACE = dsp.FaceEngine()
    load_exam()


if __name__ == "__main__":
    start()
    print(f"\nExam website:  http://localhost:{PORT}\nRegistered people: {len(dsp.load_users())}"
          f"\nGoogle Sheet: {'on' if apps_script_url() else 'off (test mode)'}\nPress Ctrl+C to stop.\n")
    app.run(host="127.0.0.1", port=PORT, threaded=True, debug=False)
