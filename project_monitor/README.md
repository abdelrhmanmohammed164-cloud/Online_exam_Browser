# Exam Monitor

A website that watches students during an online exam taken on Google Forms. The student opens a link, enters their name and ID, and takes the exam in full screen while the camera and microphone are checked in the browser. Nothing has to be installed. It runs on Windows and Mac, in Chrome or Edge (Safari mostly works but is less tested).

## Rules

| Situation | Result |
|---|---|
| One person looking at the screen | OK (green) |
| Looking away in any direction (head or eyes: left, right, up, down) | Warning (yellow): "بص على الشاشة" |
| Looking away for more than 5 seconds | Removed |
| 3rd warning (2 are allowed) | Removed |
| A second person in the camera | Removed |
| No face in the camera | Removed |
| Mobile phone in the camera | Removed |
| Talking for 5 seconds without stopping | Removed |
| Switching tab, clicking another window, leaving full screen, closing the page | Removed |
| Camera or microphone turned off | Removed |

When a student is removed, the Google Form disappears, the camera stops and the student only sees "تم إنهاء امتحانك" with no reason. The reason goes to the admin only: the Google Sheet records the student as Kicked with the reason, the time, the warning count and a link to a screenshot. The screenshot has the reason, name, ID, time and warnings written on it. The same ID can never enter again.

The camera rules wait a fraction of a second before acting (1 s for no face, 0.5 s for a second person). This stops one bad frame from removing a student. All the numbers are in `web/config.js`.

## Live camera test (camera-test.html)

A separate page for tuning the models without going through the whole exam. It shows the live camera with boxes around faces and objects (with the model's confidence), and a panel with every value next to its limit: head angles, eye direction, phone hits, mic level and speaking. The panel also shows the green / yellow / red status and a log of the warnings and removals the rules *would* make. Nobody is removed, and it restarts by itself 3 seconds after a removal.

How to use it:
1. Open http://localhost:8000/camera-test.html and press **Calibrate** while looking at the middle of the screen.
2. Test each case: look away, hold up a phone, talk, bring someone into view.
3. If something is too strict or too loose, change the number in `config.js`, refresh and test again.

**Show every object the model sees** lists everything the object model finds, not only people and phones. This is useful when a phone is not caught, because you can see what the model thinks it is. If it keeps calling it something else, add that label to `PHONE_LABELS`. You can also switch between the two object models there to compare.

## Live camera test in Python (live_camera.py)

The same test without the website or any server: a Python window with the camera, the boxes, every value next to its limit, the status and a log. It uses the same models and the same rules, and it reads every number from `web/config.js`, so changing a number there changes both.

```
cd project_monitor
pip3 install -r requirements.txt
python3 live_camera.py
```

The MediaPipe models download into `models/` on the first run. Click the window, then use the keys: `c` calibrate, `r` reset warnings, `o` switch phone model (ours / MediaPipe, to compare them), `m` switch MediaPipe object model, `a` show every object, `q` quit. Nobody is removed; when the exam would remove someone, it logs it and saves the report screenshot into `live_test_shots/`. On a Mac, Terminal needs camera and microphone access (System Settings > Privacy & Security).

### Collecting photos to train our own phone model

The ready-made object models only know phones that are mostly visible. To catch a small part of a phone, we train our own model on photos of exactly that. `live_camera.py` saves the photos:

| Key | What it does |
|---|---|
| `p` | start / stop recording photos with a phone into `dataset/phone/` |
| `n` | start / stop recording photos without a phone into `dataset/no_phone/` |
| `space` | save one photo with a phone |

While recording it saves about 2.5 photos a second, without the boxes and text on them. A red REC mark shows on the video, and the panel shows how many photos each folder has.

## Project structure

```
project_monitor/
  live_camera.py       live camera test in Python (no website needed)
  compare_live.py      live camera test of several phone models side by side
  phone_model.py       our phone model for Python (onnxruntime)
  requirements.txt     Python packages for live_camera.py
  models/
    best.onnx          the phone model in use (v6)
    compare/           models compare_live.py runs (v3, v5, v6, yolo26n, yolo26s)
  training/            dataset builder, evaluation and the Kaggle notebooks
  labeling/            photo batches to label (to_label*) and the makesense exports (labels_*.zip)
  dataset/             photos saved from the camera (phone / no_phone)
  live_test_shots/     frames saved during live tests (made when needed)
  web/                 the website
    index.html         the exam pages (login, camera check, exam, end)
    app.js             exam flow, browser rules, screenshot, report
    detectors.js       camera + microphone detection (shared by both pages)
    phone-model.js     our phone model in the browser (onnxruntime-web)
    models/best.onnx   copy of the phone model the website loads
    rules.js           green / yellow / red logic and warnings
    config.js          all settings + the Apps Script link
    camera-test.html   live camera test page
    camera-test.js
    style.css
    test-exam.html     sample exam used in test mode
  apps-script/
    Code.gs            backend: Google Sheet + Drive
```

How detection works:
- Before the exam the student looks at the middle of the screen for 3 seconds. The camera usually sits above the screen, so looking at the screen is not the same as looking straight into the camera. Every later reading is compared with this calibration, which also measures the room noise.
- The head angle comes from the rotation matrix that MediaPipe Face Landmarker gives for the face, in degrees left/right (yaw) and up/down (pitch).
- The same model gives blendshape scores for each eye (`eyeLookIn`, `eyeLookOut`, `eyeLookUp`, `eyeLookDown`). Eyes are not judged during a blink.
- Phones are found by our own YOLO11n model (`models/best.onnx`, v6), trained on our photos of small and partial phones plus about 1,800 photos of all kinds of phones from Open Images (see `training/`). It finds a phone even when only part of it is at the edge of the frame. It runs about 4 times a second, and a phone counts when it is seen in 2 of the last 5 runs, or at once when a single run is at least 0.85 sure. In the browser it runs with onnxruntime-web, in `live_camera.py` with onnxruntime; both give the same boxes.
- People are counted by the MediaPipe Object Detector (EfficientDet-Lite0, COCO) from the `person` label. If our phone model is missing, it also looks for `cell phone` and `remote`.
- For talking, the microphone volume is compared with the room noise from calibration. The sound must also be mostly in the human voice range (300 to 3400 Hz). Short pauses between words still count as talking.
- The browser events used are `visibilitychange` (tab switch), `document.hasFocus()` (another window), `fullscreenchange` (Esc), `pagehide` (closing the page).

## 1. Try it on your computer (test mode)

While `APPS_SCRIPT_URL` in `config.js` still says `PASTE...`, the site runs in test mode. There is no Google Sheet and a sample exam replaces the form. A debug panel shows the live status, and after a removal the reason and screenshot are shown, since you are the admin.

```
cd project_monitor/web
python3 -m http.server 8000
```

Open http://localhost:8000 (the exam) or http://localhost:8000/camera-test.html (live test) in Chrome. The camera only works on `localhost` or `https`, so the file cannot be double-clicked. To use the same ID again, open http://localhost:8000/?reset

## 2. Connect Google Forms and Sheets

1. Make the exam in Google Forms. In Settings, turn off **Restrict to users in your organization** and don't require sign-in, because Google does not allow signing in inside an embedded form. Add a question for the student ID so you can match answers to the Sheet.
2. Create a new Google Sheet, then open **Extensions > Apps Script**.
3. Replace the code with `apps-script/Code.gs` and paste the form link (the normal Send link) into `FORM_URL`.
4. Choose `setup` from the function menu and press **Run**. Allow the permissions. This creates the `Results` and `Allowed Students` sheets and a Drive folder for screenshots.
5. **Deploy > New deployment > Web app**. Set Execute as: **Me** and Who has access: **Anyone**. Copy the Web app URL.
6. Paste that URL into `APPS_SCRIPT_URL` in `web/config.js`.

If the Allowed Students sheet is empty, any ID can enter once. Put IDs in column A and only those IDs can enter.

After editing `Code.gs`, deploy again with **Manage deployments > Edit > New version**, otherwise the old code keeps running.

## 3. Put the site online

The `web` folder is a static site, so any free host works, for example GitHub Pages or Netlify Drop (drag the `web` folder onto app.netlify.com/drop). The host must give an `https` link, or the camera will not work.

## Limits to know

- Looking down at the keyboard to type an answer counts as looking away. Multiple choice questions avoid this, or `LOOK_PITCH_DEG` and `EYE_V_LIMIT` can be raised.
- A student who knows browser developer tools can find the form link after entering. Their ID is still recorded as used or kicked, so any form answer from an ID that is kicked, or not in the Results sheet, should be ignored.
- The microphone cannot tell whose voice it hears. Any continuous speech for 5 seconds counts, including the student's own.
- A window that floats on top without being clicked (for example a small always-on-top app) does not take the focus, so it cannot be detected. Full screen makes this harder.
- The phone has to be in the camera's view. A phone held under the desk cannot be seen.
- Lighting matters. A dark room or a strong light behind the student can make the face disappear, which counts as "no face".

The version that opens only for faces registered in project_DSP is the folder this project is in (`Online exam browser`).
