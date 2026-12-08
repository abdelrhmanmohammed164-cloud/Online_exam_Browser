// Live camera test: shows what the models see and what the exam rules
// would do, without logging in, without Google Forms and without removing anyone.
// Change the numbers in config.js, refresh, and test again.

import { Detector } from "./detectors.js";
import { ExamRules, REASONS } from "./rules.js";

const C = window.EXAM_CONFIG;
const $ = (id) => document.getElementById(id);
let det, rules, status = "-", frames = 0, fps = 0, fpsT = performance.now();

function log(text, cls = "") {
  const line = document.createElement("div");
  line.className = cls;
  line.textContent = `${new Date().toLocaleTimeString("en-GB")}  ${text}`;
  $("log").prepend(line);
}

function newRules() {
  rules = new ExamRules(C);
  rules.onWarning = (n) => log(`WARNING ${n} of ${C.MAX_WARNINGS} (${det.obs.awayWhy})`);
  rules.onKick = ({ code }) => {
    log(`WOULD REMOVE: ${REASONS[code].en}`, "bad");
    setTimeout(newRules, 3000);     // start again so you can keep testing
  };
}

async function main() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
  } catch (e) {
    $("msg").textContent = "Allow the camera and microphone, then refresh.";
    return;
  }
  $("video").srcObject = stream;

  det = new Detector(C);
  $("sel-model").value = C.OBJECT_MODEL;
  try {
    await det.init(stream, { objectModel: C.OBJECT_MODEL });
  } catch (e) {
    console.error(e);
    $("msg").textContent = "Models failed to load. Check the internet connection.";
    return;
  }
  $("sel-phone").value = det.phoneSource;
  if (!det.phoneModel) $("sel-phone").querySelector('[value="ours"]').disabled = true;
  $("msg").textContent = `Ready. Phone model: ${det.phoneSource}. Press Calibrate first.`;
  newRules();
  requestAnimationFrame(loop);
}

function loop() {
  const t = performance.now();
  const o = det.analyze(t);
  if (det.calibrated) status = rules.update({ ...o, now: t / 1000 });

  frames++;
  if (t - fpsT >= 1000) { fps = frames; frames = 0; fpsT = t; }

  draw(o);
  showValues(o);
  requestAnimationFrame(loop);
}

function draw(o) {
  const v = det.video, cv = $("overlay");
  const w = v.videoWidth, h = v.videoHeight;
  if (!w) return;
  if (cv.width !== w) { cv.width = w; cv.height = h; }
  const g = cv.getContext("2d");
  g.clearRect(0, 0, w, h);
  g.lineWidth = 3;
  g.font = "bold 15px Arial";

  // Faces
  o.faceBoxes.forEach((b, i) => {
    g.strokeStyle = o.faces > 1 ? "#ff1744" : o.lookingAway ? "#ffd600" : "#00e676";
    g.strokeRect(b.x * w, b.y * h, b.w * w, b.h * h);
    g.fillStyle = g.strokeStyle;
    g.fillText(`face ${i + 1}`, b.x * w + 4, b.y * h - 6);
  });
  // A few landmark points: nose tip and eye corners
  if (o.landmarks) {
    g.fillStyle = "#00e5ff";
    for (const k of [1, 33, 133, 263, 362, 468, 473]) {
      const p = o.landmarks[k];
      if (p) g.fillRect(p.x * w - 2, p.y * h - 2, 4, 4);
    }
  }
  // Objects
  for (const b of o.objBoxes) {
    g.strokeStyle = g.fillStyle = b.isPhone ? "#ff1744" : b.label === "person" ? "#2979ff" : "#9e9e9e";
    g.strokeRect(b.originX, b.originY, b.width, b.height);
    g.fillText(`${b.label} ${(b.score * 100).toFixed(0)}%`, b.originX + 4, b.originY + 18);
  }
}

function row(name, value, bad) {
  const cls = bad === undefined ? "" : bad ? "bad" : "good";
  return `<tr><td>${name}</td><td class="${cls}">${value}</td></tr>`;
}

function showValues(o) {
  const s = $("status");
  s.className = det.calibrated ? status : "";
  s.textContent = det.calibrated ? status.toUpperCase() : "NOT CALIBRATED";
  const f = (x, d = 0) => (x >= 0 ? "+" : "") + x.toFixed(d);
  $("values").innerHTML =
    row("faces", o.faces, o.faces !== 1) +
    row("persons (object model)", `${o.persons} (other: ${o.extraPersons})`, o.extraPersons > 0) +
    row(`phone hits (need ${C.PHONE_HITS_NEEDED}/${C.PHONE_HITS_WINDOW})`, `${o.phoneHits}  ${o.phone ? "PHONE" : ""}`, o.phone) +
    row(`head left/right (limit ${C.LOOK_YAW_DEG}°)`, f(o.dYaw) + "°", Math.abs(o.dYaw) > C.LOOK_YAW_DEG) +
    row(`head up/down (limit ${C.LOOK_PITCH_DEG}°)`, f(o.dPitch) + "°", Math.abs(o.dPitch) > C.LOOK_PITCH_DEG) +
    row(`eyes left/right (limit ${C.EYE_H_LIMIT})`, f(o.dEyeH, 2), C.EYE_GAZE_CHECK && Math.abs(o.dEyeH) > C.EYE_H_LIMIT) +
    row(`eyes up/down (limit ${C.EYE_V_LIMIT})`, f(o.dEyeV, 2), C.EYE_GAZE_CHECK && Math.abs(o.dEyeV) > C.EYE_V_LIMIT) +
    row("blink", o.blink.toFixed(2)) +
    row("looking away", o.lookingAway ? o.awayWhy : "no", o.lookingAway) +
    row("mic level / threshold", `${o.rms.toFixed(3)} / ${o.threshold.toFixed(3)}`, o.speaking) +
    row("speaking", o.speaking ? "YES" : "no", o.speaking) +
    row("warnings", `${rules ? rules.warnings : 0} / ${C.MAX_WARNINGS}`) +
    row("phone model", det.phoneSource === "ours"
      ? "ours: " + C.PHONE_MODEL_URLS.map((u) => u.split("/").pop().replace(".onnx", "")).join(" + ")
      : "MediaPipe " + det.objectModelName) +
    row("object model (people)", det.objectModelName) +
    row("fps", fps);
}

$("btn-calib").addEventListener("click", async () => {
  det.audioCtx.resume();
  $("btn-calib").disabled = true;
  $("msg").textContent = "Look at the middle of the screen and stay quiet...";
  const ok = await det.calibrate();
  $("btn-calib").disabled = false;
  $("msg").textContent = ok ? "Calibrated. Now test: look away, show a phone, talk, bring a friend." : "Face not visible enough. Try again.";
  log(ok ? "calibrated" : "calibration failed");
  newRules();
});
$("btn-reset").addEventListener("click", () => { newRules(); log("rules reset"); });

async function reloadModel() {
  $("msg").textContent = "Loading object model...";
  await det.loadObjectModel($("sel-model").value, $("chk-all").checked);
  $("msg").textContent = `Object model: ${det.objectModelName}`;
  log(`object model ${det.objectModelName}${$("chk-all").checked ? " (all objects)" : ""}`);
}
$("sel-model").addEventListener("change", reloadModel);
$("sel-phone").addEventListener("change", async () => {
  const ok = await det.setPhoneSource($("sel-phone").value, $("chk-all").checked);
  log(ok ? `phone model: ${det.phoneSource}` : "our phone model is not loaded (models/best.onnx missing?)");
  $("sel-phone").value = det.phoneSource;
});
$("chk-all").addEventListener("change", reloadModel);

main();
