// All the settings in one place. Times are in seconds.
// Use camera-test.html to watch the live values and pick the numbers.
window.EXAM_CONFIG = {
  // Paste the Web App URL from Apps Script here.
  // While it still says PASTE..., the site runs in TEST MODE:
  // no Google Sheet, a sample exam instead of the Google Form,
  // and a debug panel that shows the green / yellow / red status.
  APPS_SCRIPT_URL: "PASTE_APPS_SCRIPT_WEB_APP_URL_HERE",

  EXAM_TITLE: "Online Exam",

  // Looking away (compared with where the student looked during calibration)
  CALIBRATION_SECONDS: 3,
  // Reading the question, the options and the question panel moves the eyes and head a little,
  // so the limits leave room for the whole screen, and a short glance never counts.
  LOOK_YAW_DEG: 25,              // head turned left/right more than this many degrees (was 20)
  LOOK_PITCH_DEG: 22,            // head tilted up/down more than this many degrees (was 15)
  EYE_GAZE_CHECK: true,          // also check the eyes, not only the head
  EYE_H_LIMIT: 0.5,              // eyes left/right (0..1 scale, was 0.35)
  EYE_V_LIMIT: 0.5,              // eyes up/down (0..1 scale, was 0.35)
  LOOK_WARNING_SECONDS: 1.5,     // looking away must last this long before it is a warning (a glance is free)
  LOOK_AWAY_LIMIT_SECONDS: 5,    // yellow for this long = removed
  FACING_RESET_SECONDS: 0.5,     // must look back this long before a new look counts as a new warning
  MAX_WARNINGS: 2,               // 2 warnings allowed, the 3rd removes the student

  // Headphones / earbuds (AirPods...): someone could talk to the student through a call.
  // Found by the device names the browser gives. Not allowed before the start, and plugging
  // them in during the exam removes the student.
  BLOCK_HEADPHONES: true,

  // Camera checks (small delays only to ignore a single wrong frame)
  NO_FACE_SECONDS: 1,
  // Second person. A second FACE is reliable, so it removes fast. A second BODY (object model) is
  // less sure (a curtain or a shadow can look like a person), so it must be clear, away from the
  // student's own body, and stay for a while.
  MULTI_FACE_SECONDS: 0.5,       // two faces for this long = removed
  PERSON_MIN_SCORE: 0.7,         // a body counts only with this score (was 0.5: the curtain passed)
  EXTRA_PERSON_SECONDS: 2,       // a second body (with no face of its own) must stay this long
  PERSON_OVERLAP_MAX: 0.5,       // a body box more than half inside the student's box is the student

  // Phone: our trained model (YOLO11n). With several files in the list a phone counts if ANY of them sees it.
  PHONE_MODEL: "ours",           // "ours" or "mediapipe" (used anyway if ours cannot load)
  PHONE_MODEL_URLS: ["models/best.onnx"],     // v6 (v3 trained further on our photos). Older models: ../models/compare and ../models/old
  PHONE_EVERY_MS: 250,           // run it about 4 times a second (it runs in the background)
  OUR_PHONE_MIN_SCORE: 0.45,     // v6 live test: 90% of phone frames found, 6/395 false alarms (open raised hands, about 0.6)
  PHONE_HITS_NEEDED: 2,          // phone seen in 2 ...
  PHONE_HITS_WINDOW: 5,          // ... of the last 5 runs = phone
  PHONE_INSTANT_SCORE: 0.85,     // one check this sure = phone at once (no waiting for 2 of 5).
                                 // 0.85: v6 gave no false alarm this high on our no-phone photos (its highest was 0.82, a calculator)
  PHONE_SECONDS: 0,

  // MediaPipe object model: counts people (and finds phones if PHONE_MODEL is "mediapipe")
  OBJECT_MODEL: "lite0",         // "lite0" (faster) or "lite2" (better)
  OBJECT_EVERY_MS: 200,
  PHONE_LABELS: ["cell phone", "remote"],  // the model often calls a phone in a hand a "remote"
  PHONE_MIN_SCORE: 0.25,

  // Microphone
  TALK_LIMIT_SECONDS: 5,
  SPEECH_GAP_SECONDS: 0.8,       // pauses shorter than this do not reset the talking timer
  SPEECH_NOISE_FACTOR: 3,        // speech must be this many times louder than the room noise
  SPEECH_MIN_RMS: 0.012,         // and at least this loud

  // Browser
  FOCUS_LOSS_MS: 300,
  INSTRUCTIONS_SECONDS: 120,     // after the face check, the instructions stay this long before the student can go on
  START_GRACE_SECONDS: 2,        // no camera rules for the first 2 seconds of the exam
};
