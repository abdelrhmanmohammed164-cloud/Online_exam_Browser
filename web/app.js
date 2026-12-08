import { Detector } from "./detectors.js";
import { ExamRules, REASONS } from "./rules.js";

const C = window.EXAM_CONFIG;
const TEST_MODE = !C.APPS_SCRIPT_URL || C.APPS_SCRIPT_URL.startsWith("PASTE");

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Everything the page needs to remember
const S = {
  name: "",
  stream: null, det: null,
  rules: null, running: false, ended: false, startedAt: 0,
  calibrating: false, focusLostAt: null,
  status: "green",
  questions: [], answers: [], marked: new Set(), current: 0,
  endsAt: 0, timerId: null,
};

/* ---------------- Screens ---------------- */

function show(id) {
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== id;
}
function setCheck(id, state) {
  const el = $(id);
  el.classList.remove("ok", "bad");
  if (state) el.classList.add(state);
}

/* ---------------- Server (server.py) ---------------- */

async function post(path, body, tries = 3) {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      return await res.json();
    } catch (e) {
      await sleep(1000);
    }
  }
  return { ok: false, message: "Cannot reach the server. Check your internet and try again." };
}

// Small message that still gets delivered if the tab is closing
function beacon(body) {
  navigator.sendBeacon("/api/exam/event", new Blob([JSON.stringify(body)], { type: "application/json" }));
}

/* ---------------- Step 1: face check ---------------- */

const FACE_TEXT = {
  no_face: ["Look at the camera.", ""],
  multiple: ["Only you may be in front of the camera.", "bad"],
  checking: ["Checking your face...", ""],
  unknown: ["This face is not registered. The exam is only for registered students.", "bad"],
  fake: ["Use your real face, not a photo or a screen.", "bad"],
  unsure: ["Not sure who you are. Move closer, face the light and look straight.", "bad"],
  sunglasses: ["Please take off your sunglasses.", "bad"],
  taken: ["You have already taken this exam.", "bad"],
};

async function startCamera() {
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
  } catch (e) {
    $("verify-msg").textContent = "Allow the camera and microphone for this site, then refresh the page.";
    $("verify-msg").className = "status-line bad";
    $("scan-ring").className = "scan-ring bad";
    return;
  }
  for (const id of ["verify-video", "setup-video", "exam-video"]) $(id).srcObject = S.stream;
  faceLoop();
}

async function faceLoop() {
  const video = $("verify-video");
  const canvas = document.createElement("canvas");
  canvas.width = 640; canvas.height = 480;
  const g = canvas.getContext("2d");
  while (true) {
    if (video.readyState < 2) { await sleep(200); continue; }
    g.drawImage(video, 0, 0, 640, 480);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.85));
    let r;
    try {
      r = await (await fetch("/api/face/frame", { method: "POST", body: blob })).json();
    } catch (e) {
      r = { status: "error" };
    }
    const msg = $("verify-msg");
    $("verify-bar").style.width = `${Math.round((r.progress || 0) * 100)}%`;
    if (r.status === "granted") {
      msg.textContent = `Welcome, ${r.name}`;
      msg.className = "status-line ok";
      $("scan-ring").className = "scan-ring ok";
      $("verify-bar").style.width = "100%";
      S.name = r.name;
      await sleep(900);
      showInstructions();
      return;
    }
    const [text, cls] = FACE_TEXT[r.status] || ["Connecting to the server...", ""];
    msg.textContent = text;
    msg.className = `status-line ${cls}`;
    $("scan-ring").className = cls === "bad" ? "scan-ring bad" : "scan-ring";
    // after a "no", wait a little so the message can be read
    await sleep(cls === "bad" ? 1500 : 150);
  }
}

/* ---------------- Step 2: instructions (2 minutes to read) ---------------- */

function showInstructions() {
  for (const el of document.querySelectorAll(".student-name")) el.textContent = S.name;
  $("user-name").textContent = S.name;
  $("user").hidden = false;
  show("screen-instructions");

  // the detection models load while the student reads
  S.det = new Detector(C);
  S.detReady = S.det.init(S.stream).then(() => true, (e) => { console.error(e); return false; });

  const total = C.INSTRUCTIONS_SECONDS ?? 120;
  const end = Date.now() + total * 1000;
  const tick = () => {
    const left = Math.max(0, Math.ceil((end - Date.now()) / 1000));
    $("read-time").textContent =
      `${String(Math.floor(left / 60)).padStart(2, "0")}:${String(left % 60).padStart(2, "0")}`;
    $("read-bar").style.width = `${total ? ((total - left) / total) * 100 : 100}%`;
    if (left > 0) return;
    clearInterval(S.readTimer);
    setupDevices();                     // time is up: go on by itself
  };
  S.readTimer = setInterval(tick, 250);
  tick();
}

/* ---------------- Step 3: models, calibration ---------------- */

async function setupDevices() {
  if (S.setupStarted) return;
  S.setupStarted = true;
  clearInterval(S.readTimer);
  show("screen-setup");
  if (!(await S.detReady)) {
    setCheck("chk-models", "bad");
    $("setup-msg").textContent = "The models did not load. Check your internet and use Chrome or Edge.";
    return;
  }
  setCheck("chk-models", "ok");
  checkHeadphones();
  S.phonesTimer = setInterval(checkHeadphones, 2000);
  requestAnimationFrame(loop);
  $("btn-calibrate").hidden = false;
}

async function runCalibration() {
  $("btn-calibrate").disabled = true;
  $("btn-start").disabled = true;
  $("setup-msg").textContent = "";
  S.det.audioCtx.resume();
  S.calibrating = true;
  setCheck("chk-calib", null);
  const ok = await S.det.calibrate();
  S.calibrating = false;
  setCheck("chk-calib", ok ? "ok" : "bad");
  $("btn-calibrate").disabled = false;
  if (!ok) $("setup-msg").textContent = "Your face was not clear. Sit in front of the camera in good light and try again.";
}

/* ---------------- Headphones / earbuds ---------------- */

// Names browsers give to headsets. "Speakers/Headphones" (one jack on many Windows laptops) is not one.
const HEADSET_WORDS = /airpods|headphone|headset|earphone|earbud|buds|hands-free|handsfree|beats|bose|jabra|sony wh|sony wf|soundcore|jbl tune|bluetooth/i;

async function headphonesConnected() {
  if (!C.BLOCK_HEADPHONES || !navigator.mediaDevices.enumerateDevices) return null;
  try {
    const list = await navigator.mediaDevices.enumerateDevices();
    const hit = list.find((d) => (d.kind === "audiooutput" || d.kind === "audioinput") &&
      HEADSET_WORDS.test(d.label) && !/speaker/i.test(d.label));
    return hit ? hit.label : null;
  } catch (e) {
    return null;
  }
}

async function checkHeadphones() {
  if (S.running || S.ended) return;
  const found = await headphonesConnected();
  S.headphones = found;
  setCheck("chk-phones", found ? "bad" : "ok");
  if (found) $("setup-msg").textContent = `Disconnect your headphones or earbuds (${found}) to start.`;
  else if ($("setup-msg").textContent.startsWith("Disconnect")) $("setup-msg").textContent = "";
}

// Plugging headphones in during the exam ends it
navigator.mediaDevices?.addEventListener?.("devicechange", async () => {
  if (S.running) {
    const found = await headphonesConnected();
    if (found) violation("HEADPHONES");
  } else {
    checkHeadphones();
  }
});

/* ---------------- Main loop ---------------- */

function loop() {
  if (S.ended) return;
  const t = performance.now();
  const o = S.det.analyze(t);

  if (S.running) {
    if (t / 1000 >= S.startedAt + C.START_GRACE_SECONDS) {
      S.status = S.rules.update({ ...o, now: t / 1000 });
      $("warning").hidden = S.status !== "yellow";
    }
  } else if (!S.calibrating) {
    // Start is enabled once calibrated and the student is looking at the screen alone
    const good = S.det.calibrated && o.faces === 1 && !o.lookingAway && !o.extraPersons && !o.phone && !S.headphones;
    setCheck("chk-face", good ? "ok" : "bad");
    $("btn-start").disabled = !good;
  }

  if (TEST_MODE) drawDebug(o);
  requestAnimationFrame(loop);
}

function drawDebug(o) {
  const st = S.running ? S.status : "-";
  $("debug").innerHTML =
    `status: <b class="${st}">${st.toUpperCase()}</b>\n` +
    `faces: ${o.faces}   persons: ${o.persons} (other: ${o.extraPersons})   phone: ${o.phone} (${o.phoneHits}/${C.PHONE_HITS_WINDOW})\n` +
    `head: yaw ${o.dYaw.toFixed(0)}°  pitch ${o.dPitch.toFixed(0)}°\n` +
    `eyes: h ${o.dEyeH.toFixed(2)}  v ${o.dEyeV.toFixed(2)}\n` +
    `looking away: ${o.lookingAway ? o.awayWhy : "no"}\n` +
    `mic: ${o.rms.toFixed(3)} / ${o.threshold.toFixed(3)}  ${o.speaking ? "SPEAKING" : ""}\n` +
    `warnings: ${S.rules ? S.rules.warnings : 0} / ${C.MAX_WARNINGS}`;
}

/* ---------------- Step 4: exam ---------------- */

function isFullscreen() {
  return !!(document.fullscreenElement || document.webkitFullscreenElement);
}
async function enterFullscreen() {
  const el = document.documentElement;
  try {
    if (el.requestFullscreen) await el.requestFullscreen();
    else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
  } catch (e) { /* handled by the caller */ }
  await sleep(300);
}
function exitFullscreen() {
  if (!isFullscreen()) return;
  if (document.exitFullscreen) document.exitFullscreen().catch(() => {});
  else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
}

async function startExam() {
  $("btn-start").disabled = true;
  $("setup-msg").textContent = "";

  await enterFullscreen();
  if (!isFullscreen()) {
    $("setup-msg").textContent = "Allow full screen to start the exam.";
    return;
  }

  if (await headphonesConnected()) {
    exitFullscreen();
    checkHeadphones();
    return;
  }
  clearInterval(S.phonesTimer);
  const r = await post("/api/exam/start", { browser: navigator.userAgent });
  if (!r.ok) {
    exitFullscreen();
    $("setup-msg").textContent = r.message || "You are not allowed to enter.";
    return;
  }

  S.questions = r.questions;
  S.answers = new Array(r.questions.length).fill(null);
  buildGrid();
  showQuestion(0);
  startTimer(r.remaining);
  show("screen-exam");

  S.rules = new ExamRules(C);
  S.rules.onWarning = (n) => {
    $("warning").textContent = `Look at the screen (warning ${n} of ${C.MAX_WARNINGS})`;
    post("/api/exam/event", { type: "warning", warnings: n }, 1);
  };
  S.rules.onKick = onKick;
  S.startedAt = performance.now() / 1000;
  S.running = true;

  for (const track of S.stream.getTracks()) track.onended = () => violation("CAMERA_OFF");
}

/* questions, grid, timer */

function buildGrid() {
  const grid = $("q-grid");
  grid.innerHTML = "";
  S.questions.forEach((_, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "q-cell";
    b.textContent = i + 1;
    b.addEventListener("click", () => showQuestion(i));
    grid.appendChild(b);
  });
  $("total-count").textContent = S.questions.length;
}

function refreshGrid() {
  const cells = $("q-grid").children;
  for (let i = 0; i < cells.length; i++) {
    cells[i].className = "q-cell" +
      (i === S.current ? " current" : S.answers[i] !== null ? " answered" : "") +
      (S.marked.has(i) ? " marked" : "");
  }
  const done = S.answers.filter((a) => a !== null).length;
  $("answered-count").textContent = done;
  const pct = Math.round((done / S.questions.length) * 100);
  $("q-percent").textContent = `${pct}% Complete`;
  $("q-bar").style.width = `${pct}%`;
}

function showQuestion(i) {
  S.current = i;
  const q = S.questions[i];
  const n = S.questions.length;
  $("q-counter").textContent = `Question ${i + 1} of ${n}`;
  $("q-badge").textContent = `Question ${i + 1}`;
  $("q-text").textContent = q.question;
  const box = $("q-options");
  box.innerHTML = "";
  q.options.forEach((text, k) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "option" + (S.answers[i] === k ? " selected" : "");
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", S.answers[i] === k);
    const radio = document.createElement("span"); radio.className = "radio";
    const letter = document.createElement("span"); letter.className = "letter"; letter.textContent = "ABCDEFGH"[k] + ".";
    const label = document.createElement("span"); label.textContent = text;
    b.append(radio, letter, label);
    b.addEventListener("click", () => choose(i, k));
    box.appendChild(b);
  });
  $("btn-bookmark").classList.toggle("on", S.marked.has(i));
  $("btn-prev").disabled = i === 0;
  $("btn-next").innerHTML = i === n - 1 ? "Submit &nbsp;&rarr;" : "Next &nbsp;&rarr;";
  refreshGrid();
}

function choose(i, k) {
  S.answers[i] = S.answers[i] === k ? null : k;   // click again to clear
  post("/api/exam/answer", { index: i, choice: S.answers[i] });
  showQuestion(i);
}

function startTimer(seconds) {
  S.endsAt = Date.now() + seconds * 1000;
  $("timer").hidden = false;
  const tick = () => {
    const left = Math.max(0, Math.round((S.endsAt - Date.now()) / 1000));
    const h = String(Math.floor(left / 3600)).padStart(2, "0");
    const m = String(Math.floor((left % 3600) / 60)).padStart(2, "0");
    const s = String(left % 60).padStart(2, "0");
    $("timer-text").textContent = `${h}:${m}:${s}`;
    $("timer").classList.toggle("low", left <= 60);
    if (left === 0 && S.running) finishExam(true);
  };
  tick();
  S.timerId = setInterval(tick, 500);
}

function askFinish() {
  const left = S.answers.filter((a) => a === null).length;
  $("finish-text").textContent = left
    ? `You still have ${left} unanswered question${left > 1 ? "s" : ""}. You cannot come back after submitting.`
    : "All questions are answered. You cannot come back after submitting.";
  $("finish-confirm").hidden = false;
}

function violation(code) {
  if (S.running) S.rules.kick(code); // kick() calls onKick
}

// Browser rules: tabs, other windows, full screen, closing the page
document.addEventListener("visibilitychange", () => { if (document.hidden) violation("TAB_SWITCH"); });
document.addEventListener("fullscreenchange", () => { if (!isFullscreen()) violation("FULLSCREEN_EXIT"); });
document.addEventListener("webkitfullscreenchange", () => { if (!isFullscreen()) violation("FULLSCREEN_EXIT"); });
window.addEventListener("pagehide", () => {
  if (S.running) beacon({ type: "kick", reason: REASONS.PAGE_CLOSED.en, warnings: S.rules.warnings });
});
setInterval(() => {
  if (!S.running) return;
  if (document.hasFocus()) { S.focusLostAt = null; return; }
  S.focusLostAt ??= performance.now();
  if (performance.now() - S.focusLostAt >= C.FOCUS_LOSS_MS) violation("WINDOW_FOCUS");
}, 100);

/* ---------------- Removal ---------------- */

function takeScreenshot(code) {
  const v = S.det.video, o = S.det.obs;
  const w = v.videoWidth || 640, h = v.videoHeight || 480;
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const g = cv.getContext("2d");
  g.drawImage(v, 0, 0, w, h);

  // Faces and phones the model saw
  g.lineWidth = 3;
  g.strokeStyle = "#ffd600";
  for (const b of o.faceBoxes) g.strokeRect(b.x * w, b.y * h, b.w * w, b.h * h);
  g.font = "bold 16px Arial";
  for (const b of o.objBoxes) {
    if (!b.isPhone) continue;
    g.strokeStyle = g.fillStyle = "#ff1744";
    g.strokeRect(b.originX, b.originY, b.width, b.height);
    g.fillText(`PHONE ${(b.score * 100).toFixed(0)}%`, b.originX + 4, b.originY + 18);
  }

  // Red frame and information band
  g.strokeStyle = "#d50000";
  g.lineWidth = 10;
  g.strokeRect(0, 0, w, h);
  g.fillStyle = "rgba(0,0,0,0.75)";
  g.fillRect(0, h - 92, w, 92);
  g.fillStyle = "#fff";
  g.font = "bold 18px Arial";
  g.fillText(`REMOVED: ${REASONS[code].en}`, 14, h - 64);
  g.font = "16px Arial";
  g.fillText(S.name, 14, h - 40);
  const time = new Date().toLocaleString("en-GB");
  g.fillText(`${time}   |   Warnings: ${S.rules.warnings}/${C.MAX_WARNINGS}`, 14, h - 16);

  return cv.toDataURL("image/jpeg", 0.75);
}

function stopEverything() {
  S.running = false;
  S.ended = true;
  clearInterval(S.timerId);
  for (const t of S.stream.getTracks()) { t.onended = null; t.stop(); }
  exitFullscreen();
  $("timer").hidden = true;
  $("finish-confirm").hidden = true;
}

async function onKick({ code }) {
  if (S.ended) return;
  S.running = false;
  const reason = REASONS[code];
  const shot = takeScreenshot(code);   // before the camera is turned off

  // 1) record the removal right away (works even if the tab is closing)
  beacon({ type: "kick", reason: reason.en, warnings: S.rules.warnings });

  // 2) close the exam. The student is NOT told the reason; it goes to the admin report only.
  stopEverything();
  $("end-title").textContent = "Your exam has ended";
  $("end-text").textContent = "You cannot enter the exam again. If you have a question, contact your instructor.";
  if (TEST_MODE) {
    // Only in test mode (you are the admin): show what the report will contain
    $("end-admin").textContent = `Test mode (admin only): ${reason.en}`;
    $("end-admin").hidden = false;
    $("end-shot").src = shot;
    $("end-shot").hidden = false;
  }
  show("screen-end");

  // 3) send the screenshot for the report
  await post("/api/exam/event", { type: "kick", reason: reason.en, warnings: S.rules.warnings, image: shot.split(",")[1] });
}

async function finishExam(timeUp = false) {
  if (S.ended) return;
  const warnings = S.rules.warnings;
  stopEverything();
  $("end-title").textContent = timeUp ? "Time is up" : "Your exam was submitted";
  $("end-text").textContent = "Your answers were saved. You can close this page now.";
  show("screen-end");
  await post("/api/exam/event", { type: "finish", warnings });
}

/* ---------------- Start ---------------- */

if (TEST_MODE) {
  $("test-badge").hidden = false;
  $("debug").hidden = false;
}
$("btn-read").addEventListener("click", setupDevices);
$("btn-calibrate").addEventListener("click", runCalibration);
$("btn-start").addEventListener("click", startExam);
$("btn-prev").addEventListener("click", () => { if (S.current > 0) showQuestion(S.current - 1); });
$("btn-next").addEventListener("click", () => {
  if (S.current < S.questions.length - 1) showQuestion(S.current + 1);
  else askFinish();
});
$("btn-bookmark").addEventListener("click", () => {
  if (S.marked.has(S.current)) S.marked.delete(S.current); else S.marked.add(S.current);
  showQuestion(S.current);
});
$("btn-finish").addEventListener("click", askFinish);
$("btn-finish-no").addEventListener("click", () => { $("finish-confirm").hidden = true; });
$("btn-finish-yes").addEventListener("click", () => finishExam(false));
startCamera();
