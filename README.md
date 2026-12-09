# Online Exam Browser

An online exam website that only opens for registered faces and watches the student through the webcam until the exam ends. It joins two of my projects.

`project_DSP` is my face recognition project for the DSP course: Haar detection, a homomorphic filter, a Gabor filter bank and PCA + LDA, with SFace as a second check and anti-spoofing (MiniFASNet and an FFT moire check) so a photo or a screen can't sign in. Here it controls who gets into the exam.

`project_monitor` is the proctoring part. It runs in the browser and follows the head and eyes, counts people, listens for talking and watches tabs and full screen. Phones are found by my own detector, a YOLO11n model I fine-tuned on my photos (version v6).

`server.py` connects the two. The student looks at the camera, the DSP model has to recognize a registered person, and after that the instructions and the exam open. Nobody types a name or an ID.

## How an exam goes

1. The browser sends camera frames to the server, and the same registered person has to win 4 of the last 6 frames. Strangers, printed photos, phone or laptop screens, dark sunglasses and two faces at once are refused.
2. A page lists the rules that end the exam, with a 2-minute reading timer. The student can go on whenever they like, and the page moves on by itself when the timer runs out.
3. The proctoring models load and the student looks at the middle of the screen for 3 seconds so the camera can be calibrated. To start, they have to be alone, facing the screen, with no headphones or earbuds connected.
4. The exam runs in full screen with a countdown, one question at a time, a question panel and bookmarks. Each answer is saved on the server as soon as it is picked, and the exam is submitted automatically when time runs out.
5. The server keeps the score, the answers, the warnings and the reason for any removal (a Google Sheet gets a copy if one is connected). Students are never told why they were removed.

Each person can take the exam once. Names listed in `UNLIMITED_NAMES` in `server.py` can take it again and again (for testing).

## Proctoring rules

| What happens | Result |
|---|---|
| Looking away from the screen for more than 1.5 s | a warning (2 allowed, the 3rd ends the exam) |
| A short glance (reading the options or the question panel) | nothing |
| Looking away for more than 5 s in one go | removed |
| A phone in the camera, even a small part of it | removed |
| Another person in the camera | removed |
| The face leaves the camera | removed |
| Talking for 5 s | removed |
| Another tab, window or app, leaving full screen, closing the page | removed |
| Camera or microphone turned off | removed |
| Headphones or earbuds connected during the exam | removed |

All the numbers are in `web/config.js`.

### Phone detection

A phone counts when it is seen in 2 of the last 5 checks (about 4 checks a second), or at once when a single check is at least 0.85 sure. On my photos the model never gave a false alarm at 0.85 (its highest score on a photo without a phone was 0.82, on a calculator).

Model history (all YOLO11n, trained on Kaggle):

| Model | Phones found (my unseen photos, threshold 0.45) | False alarms (85 photos without a phone) |
|---|---|---|
| v3 | 143 / 194 | 4 |
| v5 | 160 / 194 | 1 |
| v6 (in use) | 182 / 194 | 1 |

In a live camera test (611 frames with a phone, 395 without) v6 found the phone in 90% of the frames with 6 false alarms. v3 found 78% with 14. I also trained YOLO26n and YOLO26s the same way. YOLO26s had no false alarms, but it missed more phones and took about twice as long per frame. `project_monitor/compare_live.py` runs all of them side by side on the live camera.

## Run it

You need Python with the packages of project_DSP and flask:

```
pip install -r project_DSP/requirements.txt
```

Then, from this folder:

```
python3 server.py
```

and open http://localhost:8080 in Chrome or Edge. The line in `run command.txt` does both in one step on a Mac. In VS Code, open this folder and press Cmd + Shift + B (or F5, "Start exam").

### Register people first

The registered people's photos and the trained face model are not in this repository (see Privacy below). Register people with the DSP camera app:

```
cd project_DSP
python3 live_camera.py
```

Press `r` and type the name. The exam server learns new people by itself.

### Questions

`exam/questions.json` holds the title, the duration in minutes and the questions. For each question, `answer` is the index of the right option, counted from 0. The right answers never reach the browser.

### Results

Saved in `exam/records/`:

- `results.csv`: one line per attempt (status, reason, warnings, score, answers, screenshot)
- `attempts.json`: who started, their answers and status (remove a person's entry to let them take the exam again)
- `gate_log.csv`: every face check decision
- `screenshots/`: the camera frame at the moment of a removal, with what the models saw

With `APPS_SCRIPT_URL` set in `web/config.js` (see `apps-script/Code.gs`), the server also sends the results to a Google Sheet and the screenshots to Google Drive.

### Online server

`make_deploy.py` builds a `deploy/` folder with only what the online server needs, and the `Dockerfile` runs it with gunicorn (one process, several threads). Results go to a disk mounted at `/data`. The server needs about 350 MB of memory and checks one camera frame in under 0.05 s.

## Files

```
server.py              the exam server: DSP face check, questions, answers, score, results
wsgi.py                entry point for the online server
make_deploy.py         builds deploy/ for the online server
Dockerfile             the online server image
requirements-server.txt
exam/questions.json    the questions
web/                   the exam website
  index.html             face check, instructions, camera check, exam, end
  app.js                 the page logic
  exam.css               the dark design
  config.js              all the proctoring settings
  detectors.js           face, eyes, objects and microphone (MediaPipe + our phone model)
  rules.js               green / yellow / red, warnings and removals
  phone-model.js         the phone model in the browser (onnxruntime-web)
  models/best.onnx       phone model v6
  img/                   the logo
apps-script/Code.gs    Google Sheet and Drive report
project_DSP/           the face recognition project
project_monitor/       the proctoring project (live camera tools, phone model training)
research_analysis/     evaluation of the phone model and the face check, with the report
```

## Evaluation

`research_analysis/` tests the two models the site depends on and writes `results/report.html` (open it in a browser). To run it again:

```
cd research_analysis && python3.14 run_all.py
```

Main results:

- Phone model v6 on 279 validation photos, at the 0.45 threshold: 182 of 194 phones found, 1 false alarm in 85 photos without a phone (F1 0.966, ROC-AUC 0.995). It does significantly better than v3 and v5 on the same photos. These photo numbers are optimistic, because most validation photos were taken a few seconds after a training photo. On a new live recording v6 found the phone in 90% of frames.
- Face check on the public ORL and Yale photos (169 photos of registered people, 62 of strangers): with SFace after the DSP model, 168 people were let in correctly, 1 was refused and no stranger got in. The DSP model alone refused 14 people and let 2 strangers in. With only 62 stranger photos, the data can't show a false accept rate below about 6%.

Some parts of the phone evaluation (box-level AP, robustness, occlusion maps) need my private training photos, so they only run on my computer.

## Privacy

Not in this repository:

- photos of the registered people, their names, the trained face models (`*.pkl`), the login key and the access logs
- my own photos used to train the phone detector (`project_monitor/dataset`, `project_monitor/labeling`)
- exam results and screenshots (`exam/records`)

The ORL and Yale face datasets, the code, the phone models and the pretrained SFace, YuNet and MiniFASNet files are included.

## Limits

I built this as a student project and it hasn't been checked the way a commercial proctoring tool would be. The browser can't see other applications, so a call in another app is only caught by what it causes: a voice on the microphone, headphones being connected, or leaving the exam window. Anti-spoofing won't stop every attack, and identical twins can still be too close to tell apart.

## Licenses of the pretrained parts

- SFace and YuNet: OpenCV Zoo, Apache 2.0 (`project_DSP/LICENSE-SFace.txt`)
- MiniFASNet: Silent-Face-Anti-Spoofing, Apache 2.0 (`project_DSP/anti_spoof/`)
- MediaPipe models: Apache 2.0
- The phone detectors were trained with Ultralytics YOLO (AGPL-3.0)
