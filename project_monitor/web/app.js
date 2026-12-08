import { Detector } from "./detectors.js";
import { ExamRules, REASONS } from "./rules.js";

const C = window.EXAM_CONFIG;
const TEST_MODE = !C.APPS_SCRIPT_URL || C.APPS_SCRIPT_URL.startsWith("PASTE");

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Everything the page needs to remember
const S = {
  name: "", id: "", token: "",
  stream: null, det: null,
  rules: null, running: false, ended: false, startedAt: 0,
  calibrating: false, focusLostAt: null,
  status: "green",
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

/* ---------------- Backend (Google Apps Script) ---------------- */

async function api(action, extra = {}) {
  const body = { action, id: S.id, name: S.name, token: S.token, ...extra };
  if (TEST_MODE) return fakeApi(body);
  for (let i = 0; i < 3; i++) {
    try {
      const res = await fetch(C.APPS_SCRIPT_URL, {
        method: "POST",
        headers: { "Content-Type": "text/plain;charset=utf-8" }, // avoids a CORS preflight
        body: JSON.stringify(body),
      });
      return await res.json();
    } catch (e) {
      await sleep(1000);
    }
  }
  return { ok: false, message: "مش قادر أتصل بالسيرفر. اتأكد من النت وجرب تاني." };
}

// Small message that still gets delivered if the tab is closing
function beacon(action, extra = {}) {
  const body = { action, id: S.id, name: S.name, token: S.token, ...extra };
  if (TEST_MODE) { fakeApi(body); return; }
  navigator.sendBeacon(C.APPS_SCRIPT_URL, JSON.stringify(body));
}

// Test mode: pretend backend stored in this browser (add ?reset to the URL to clear it)
function fakeApi(b) {
  const KEY = "examMonitorTest";
  const db = JSON.parse(localStorage.getItem(KEY) || "{}");
  const save = () => localStorage.setItem(KEY, JSON.stringify(db));
  console.log("[test backend]", b.action, b);
  if (b.action === "check" || b.action === "start") {
    if (db[b.id]) return { ok: false, message: "الـ ID ده دخل الامتحان قبل كده." };
    if (b.action === "check") return { ok: true };
    db[b.id] = { name: b.name, status: "In exam", started: new Date().toISOString() };
    save();
    return { ok: true, token: "test", formUrl: "test-exam.html" };
  }
  const row = db[b.id];
  if (!row) return { ok: false };
  if (b.action === "kick" && row.status === "In exam") Object.assign(row, { status: "Kicked", reason: b.reason, warnings: b.warnings });
  if (b.action === "finish" && row.status === "In exam") Object.assign(row, { status: "Completed", warnings: b.warnings });
  if (b.action === "warning") row.warnings = b.warnings;
  save();
  return { ok: true };
}

/* ---------------- Step 1: login ---------------- */

async function onLogin(ev) {
  ev.preventDefault();
  S.name = $("in-name").value.trim();
  S.id = $("in-id").value.trim();
  if (!S.name || !S.id) return;
  $("btn-login").disabled = true;
  $("login-msg").textContent = "";
  const r = await api("check");
  $("btn-login").disabled = false;
  if (!r.ok) { $("login-msg").textContent = r.message || "مش مسموح بالدخول."; return; }
  setupDevices();
}

/* ---------------- Step 2: camera, mic, models, calibration ---------------- */

async function setupDevices() {
  show("screen-setup");

  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
  } catch (e) {
    setCheck("chk-media", "bad");
    $("setup-msg").textContent = "لازم تسمح للموقع يستخدم الكاميرا والمايك، وبعدين اعمل Refresh.";
    return;
  }
  $("setup-video").srcObject = S.stream;
  $("exam-video").srcObject = S.stream;
  setCheck("chk-media", "ok");

  S.det = new Detector(C);
  try {
    await S.det.init(S.stream);
  } catch (e) {
    console.error(e);
    setCheck("chk-models", "bad");
    $("setup-msg").textContent = "الموديلات محملتش. اتأكد من النت واستخدم Chrome أو Edge.";
    return;
  }
  setCheck("chk-models", "ok");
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
  if (!ok) $("setup-msg").textContent = "وشك مكانش باين كويس. اقعد قدام الكاميرا في نور كويس وجرب تاني.";
}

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
    const good = S.det.calibrated && o.faces === 1 && !o.lookingAway && !o.extraPersons && !o.phone;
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

/* ---------------- Step 3: exam ---------------- */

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
    $("setup-msg").textContent = "لازم تسمح بوضع ملء الشاشة علشان تبدأ.";
    return;
  }

  const r = await api("start", { browser: navigator.userAgent });
  if (!r.ok) {
    exitFullscreen();
    $("setup-msg").textContent = r.message || "مش مسموح بالدخول.";
    return;
  }
  S.token = r.token;

  $("exam-frame").src = r.formUrl;
  show("screen-exam");

  S.rules = new ExamRules(C);
  S.rules.onWarning = (n) => {
    $("warning").textContent = `⚠️ بص على الشاشة (تحذير ${n} من ${C.MAX_WARNINGS})`;
    api("warning", { warnings: n });
  };
  S.rules.onKick = onKick;
  S.startedAt = performance.now() / 1000;
  S.running = true;

  for (const track of S.stream.getTracks()) track.onended = () => violation("CAMERA_OFF");
}

function violation(code) {
  if (S.running) S.rules.kick(code); // kick() calls onKick
}

// Browser rules: tabs, other windows, full screen, closing the page
document.addEventListener("visibilitychange", () => { if (document.hidden) violation("TAB_SWITCH"); });
document.addEventListener("fullscreenchange", () => { if (!isFullscreen()) violation("FULLSCREEN_EXIT"); });
document.addEventListener("webkitfullscreenchange", () => { if (!isFullscreen()) violation("FULLSCREEN_EXIT"); });
window.addEventListener("pagehide", () => {
  if (S.running) beacon("kick", { reason: REASONS.PAGE_CLOSED.en, warnings: S.rules.warnings });
});
// hasFocus() stays true while the student types inside the exam form,
// and becomes false when another window or app gets the focus.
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
  g.fillText(`${S.name}   |   ID: ${S.id}`, 14, h - 40);
  const time = new Date().toLocaleString("en-GB");
  g.fillText(`${time}   |   Warnings: ${S.rules.warnings}/${C.MAX_WARNINGS}`, 14, h - 16);

  return cv.toDataURL("image/jpeg", 0.75);
}

async function onKick({ code }) {
  if (S.ended) return;
  S.running = false;
  const reason = REASONS[code];
  const shot = takeScreenshot(code);   // before the camera is turned off
  S.ended = true;

  // 1) record the removal right away (works even if the tab is closing)
  beacon("kick", { reason: reason.en, warnings: S.rules.warnings });

  // 2) close the exam. The student is NOT told the reason; it goes to the admin report only.
  $("exam-frame").remove();
  for (const t of S.stream.getTracks()) { t.onended = null; t.stop(); }
  exitFullscreen();
  $("end-title").textContent = "تم إنهاء امتحانك";
  $("end-text").textContent = "مينفعش تدخل الامتحان تاني. لو عندك استفسار تواصل مع الدكتور.";
  if (TEST_MODE) {
    // Only in test mode (you are the admin): show what the report will contain
    $("end-admin").textContent = `وضع التجربة (للأدمن بس): ${reason.en}`;
    $("end-admin").hidden = false;
    $("end-shot").src = shot;
    $("end-shot").hidden = false;
  }
  show("screen-end");

  // 3) send the screenshot for the report
  await api("kick", { reason: reason.en, warnings: S.rules.warnings, image: shot.split(",")[1] });
}

async function finishExam() {
  S.running = false;
  S.ended = true;
  for (const t of S.stream.getTracks()) { t.onended = null; t.stop(); }
  exitFullscreen();
  $("end-title").textContent = "تم تسجيل انتهاء امتحانك";
  $("end-text").textContent = "تقدر تقفل الصفحة دلوقتي.";
  show("screen-end");
  await api("finish", { warnings: S.rules.warnings });
}

/* ---------------- Start ---------------- */

$("exam-title").textContent = C.EXAM_TITLE;
if (TEST_MODE) {
  $("test-badge").hidden = false;
  $("debug").hidden = false;
  if (location.search.includes("reset")) localStorage.removeItem("examMonitorTest");
}
$("login-form").addEventListener("submit", onLogin);
$("btn-calibrate").addEventListener("click", runCalibration);
$("btn-start").addEventListener("click", startExam);
$("btn-finish").addEventListener("click", () => { $("finish-confirm").hidden = false; });
$("btn-finish-no").addEventListener("click", () => { $("finish-confirm").hidden = true; });
$("btn-finish-yes").addEventListener("click", finishExam);
