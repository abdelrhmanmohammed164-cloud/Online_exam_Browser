// Everything that reads the camera and the microphone.
// Used by the exam page (app.js) and the live camera test page (camera-test.js),
// so what you see in the test page is exactly what the exam uses.

import { FilesetResolver, FaceLandmarker, ObjectDetector }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";
import { PhoneModel } from "./phone-model.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// MediaPipe object models: used for counting people, and for phones only
// when our trained phone model (models/best.onnx) is not available.
// lite2 is slower but finds phones much better than lite0
export const OBJECT_MODELS = {
  lite2: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/latest/efficientdet_lite2.tflite",
  lite0: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
};

const deg = (r) => (r * 180) / Math.PI;


// Bodies that are NOT the student. The student's body is the box holding a face
// (or the biggest box when no face is inside any). Boxes mostly inside the student's box are
// the student again. Whatever is left is another person with no face seen.
function extraPeople(people, faceBoxes, W, H, overlapMax) {
  if (people.length === 0) return 0;
  const centers = faceBoxes.map((f) => ({ x: (f.x + f.w / 2) * W, y: (f.y + f.h / 2) * H }));
  const hasFace = (b) => centers.some((p) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h);
  let mine = people.filter(hasFace);
  if (mine.length === 0) mine = [people.reduce((a, b) => (a.w * a.h >= b.w * b.h ? a : b))];
  const insideMine = (b) => mine.some((m) => {
    const iw = Math.max(0, Math.min(b.x + b.w, m.x + m.w) - Math.max(b.x, m.x));
    const ih = Math.max(0, Math.min(b.y + b.h, m.y + m.h) - Math.max(b.y, m.y));
    return (iw * ih) / (b.w * b.h) > overlapMax;
  });
  return people.filter((b) => !mine.includes(b) && !hasFace(b) && !insideMine(b)).length;
}

export class Detector {
  constructor(cfg) {
    this.cfg = cfg;
    this.lastFaceT = 0;
    this.lastObjT = 0;
    this.phoneHistory = [];
    this.phoneModel = null;       // our trained YOLO model
    this.phoneSource = "mediapipe";
    this.phoneBusy = false;
    this.lastPhoneT = 0;
    this.mpBoxes = [];
    this.phoneBoxes = [];
    this.noise = 0;
    this.noiseReady = false;
    this.baseline = { yaw: 0, pitch: 0, eyeH: 0, eyeV: 0 };
    this.calibrated = false;
    this.objectModelName = "";
    this.obs = {
      faces: 0, faceBoxes: [], landmarks: null,
      yaw: 0, pitch: 0, eyeH: 0, eyeV: 0, blink: 0,
      dYaw: 0, dPitch: 0, dEyeH: 0, dEyeV: 0,
      lookingAway: false, awayWhy: "",
      persons: 0, extraPersons: 0, phone: false, phoneHits: 0, objBoxes: [],
      rms: 0, threshold: 0, speaking: false,
    };
  }

  /* ---------- setup ---------- */

  async init(stream, { objectModel = this.cfg.OBJECT_MODEL, allObjects = false } = {}) {
    this.stream = stream;

    // Video element outside the page, so detection keeps running whatever is on screen
    this.video = document.createElement("video");
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.srcObject = stream;
    await this.video.play();

    this.audioCtx = new AudioContext();
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 2048;
    this.audioCtx.createMediaStreamSource(stream).connect(this.analyser);

    this.vision = await FilesetResolver.forVisionTasks(WASM_URL);
    this.face = await createTask(FaceLandmarker, this.vision, {
      baseOptions: { modelAssetPath: FACE_MODEL },
      runningMode: "VIDEO",
      numFaces: 3,
      outputFaceBlendshapes: true,            // eye direction
      outputFacialTransformationMatrixes: true, // head direction
    });
    if (this.cfg.PHONE_MODEL === "ours") {
      try {
        this.phoneModel = await PhoneModel.load(this.cfg.PHONE_MODEL_URLS);
        this.phoneSource = "ours";
      } catch (e) {
        console.warn("Our phone model could not be loaded, using MediaPipe for phones", e);
      }
    }
    await this.loadObjectModel(objectModel, allObjects);
  }

  // Switch the phone detector: "ours" (trained YOLO) or "mediapipe"
  async setPhoneSource(name, allObjects = false) {
    if (name === "ours" && !this.phoneModel) return false;
    this.phoneSource = name;
    this.phoneHistory = [];
    this.phoneBoxes = [];
    await this.loadObjectModel(this.objectModelName || this.cfg.OBJECT_MODEL, allObjects);
    return true;
  }

  // Loads lite2 (or the one asked for). Falls back to lite0 if it fails.
  async loadObjectModel(name, allObjects = false) {
    const opts = (url) => ({
      baseOptions: { modelAssetPath: url },
      runningMode: "VIDEO",
      scoreThreshold: allObjects ? 0.2 : Math.min(this.cfg.PHONE_MIN_SCORE, this.cfg.PERSON_MIN_SCORE),
      maxResults: allObjects ? 10 : 6,
      ...(allObjects ? {} : {
        categoryAllowlist: this.phoneSource === "ours" ? ["person"] : ["person", ...this.cfg.PHONE_LABELS],
      }),
    });
    let task;
    try {
      task = await createTask(ObjectDetector, this.vision, opts(OBJECT_MODELS[name]));
      this.objectModelName = name;
    } catch (e) {
      console.warn("Object model " + name + " failed, using lite0", e);
      task = await createTask(ObjectDetector, this.vision, opts(OBJECT_MODELS.lite0));
      this.objectModelName = "lite0";
    }
    // Swap only when the new model is ready, so detection never stops
    const old = this.objects;
    this.objects = task;
    if (old) old.close();
    this.lastObjT = 0;
    this.phoneHistory = [];
  }

  /* ---------- per frame ---------- */

  // Call this every animation frame. t = performance.now()
  analyze(t) {
    if (this.video.readyState >= 2) {
      if (t - this.lastFaceT >= 100) { this.lastFaceT = t; this.analyzeFace(t); }
      if (t - this.lastObjT >= this.cfg.OBJECT_EVERY_MS) { this.lastObjT = t; this.analyzeObjects(t); }
      if (this.phoneSource === "ours" && !this.phoneBusy && t - this.lastPhoneT >= this.cfg.PHONE_EVERY_MS) {
        this.lastPhoneT = t;
        this.analyzePhoneOurs();
      }
    }
    this.analyzeMic();
    return this.obs;
  }

  analyzeFace(t) {
    const o = this.obs, c = this.cfg;
    const res = this.face.detectForVideo(this.video, t);
    const faces = res.faceLandmarks || [];
    o.faces = faces.length;
    o.landmarks = faces[0] || null;
    o.faceBoxes = faces.map((lm) => {
      const xs = lm.map((p) => p.x), ys = lm.map((p) => p.y);
      const x = Math.min(...xs), y = Math.min(...ys);
      return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
    });

    if (faces.length !== 1) { o.lookingAway = false; o.awayWhy = ""; return; }

    // Head direction from the face's rotation matrix (column-major 4x4)
    const m = res.facialTransformationMatrixes?.[0]?.data;
    if (m) {
      const R = (row, col) => m[col * 4 + row];
      o.pitch = deg(Math.atan2(R(2, 1), R(2, 2)));
      o.yaw = deg(Math.atan2(-R(2, 0), Math.hypot(R(2, 1), R(2, 2))));
    }

    // Eye direction from the blendshape scores (0..1)
    const b = {};
    for (const cat of res.faceBlendshapes?.[0]?.categories || []) b[cat.categoryName] = cat.score;
    o.blink = ((b.eyeBlinkLeft || 0) + (b.eyeBlinkRight || 0)) / 2;
    o.eyeH = ((b.eyeLookOutLeft || 0) + (b.eyeLookInRight || 0) - (b.eyeLookInLeft || 0) - (b.eyeLookOutRight || 0)) / 2;
    o.eyeV = ((b.eyeLookUpLeft || 0) + (b.eyeLookUpRight || 0) - (b.eyeLookDownLeft || 0) - (b.eyeLookDownRight || 0)) / 2;

    // Compare with where the student looked during calibration
    const base = this.baseline;
    o.dYaw = o.yaw - base.yaw;
    o.dPitch = o.pitch - base.pitch;
    o.dEyeH = o.eyeH - base.eyeH;
    o.dEyeV = o.eyeV - base.eyeV;

    const why = [];
    if (Math.abs(o.dYaw) > c.LOOK_YAW_DEG) why.push("head side");
    if (Math.abs(o.dPitch) > c.LOOK_PITCH_DEG) why.push("head up/down");
    if (c.EYE_GAZE_CHECK && o.blink < 0.5) {   // eyes are not judged during a blink
      if (Math.abs(o.dEyeH) > c.EYE_H_LIMIT) why.push("eyes side");
      if (Math.abs(o.dEyeV) > c.EYE_V_LIMIT) why.push("eyes up/down");
    }
    o.lookingAway = why.length > 0;
    o.awayWhy = why.join(", ");
  }

  analyzeObjects(t) {
    const o = this.obs, c = this.cfg;
    const res = this.objects.detectForVideo(this.video, t);
    const useMp = this.phoneSource === "mediapipe";
    let phoneNow = false;
    const boxes = [], people = [];
    for (const d of res.detections || []) {
      const cat = d.categories[0];
      const isPhone = useMp && c.PHONE_LABELS.includes(cat.categoryName) && cat.score >= c.PHONE_MIN_SCORE;
      const b = d.boundingBox;
      if (cat.categoryName === "person" && cat.score >= c.PERSON_MIN_SCORE)
        people.push({ x: b.originX, y: b.originY, w: b.width, h: b.height });
      if (isPhone) phoneNow = true;
      boxes.push({ label: cat.categoryName, score: cat.score, isPhone, ...b });
    }
    o.persons = people.length;
    o.extraPersons = extraPeople(people, o.faceBoxes, this.video.videoWidth, this.video.videoHeight, c.PERSON_OVERLAP_MAX);
    this.mpBoxes = boxes;
    o.objBoxes = [...this.mpBoxes, ...this.phoneBoxes];
    if (useMp) this.countPhone(phoneNow);
  }

  // Our YOLO model runs in the background (it takes longer than one frame),
  // and its result is used as soon as it is ready.
  analyzePhoneOurs() {
    this.phoneBusy = true;
    this.phoneModel.detect(this.video, this.cfg.OUR_PHONE_MIN_SCORE)
      .then((found) => {
        if (this.phoneSource !== "ours") return;
        this.phoneBoxes = found.map((b) => ({ label: "phone", isPhone: true, ...b }));
        this.obs.objBoxes = [...this.mpBoxes, ...this.phoneBoxes];
        this.countPhone(found.length > 0, Math.max(0, ...found.map((b) => b.score)));
      })
      .catch((e) => console.warn("phone model", e))
      .finally(() => { this.phoneBusy = false; });
  }

  // A phone can flicker in and out between frames, so count it as present
  // when it was seen in enough of the last few runs.
  // A very sure single check (PHONE_INSTANT_SCORE) counts at once.
  countPhone(seen, top = 0) {
    const o = this.obs, c = this.cfg;
    this.phoneHistory.push(seen);
    if (this.phoneHistory.length > c.PHONE_HITS_WINDOW) this.phoneHistory.shift();
    o.phoneHits = this.phoneHistory.filter(Boolean).length;
    o.phoneTop = top;
    o.phone = o.phoneHits >= c.PHONE_HITS_NEEDED || (c.PHONE_INSTANT_SCORE > 0 && top >= c.PHONE_INSTANT_SCORE);
  }

  micLevel() {
    const a = this.analyser;
    const wave = new Float32Array(a.fftSize);
    a.getFloatTimeDomainData(wave);
    let sum = 0;
    for (const v of wave) sum += v * v;
    const rms = Math.sqrt(sum / wave.length);

    // Share of the energy in the human voice band (300-3400 Hz)
    const spec = new Float32Array(a.frequencyBinCount);
    a.getFloatFrequencyData(spec);
    const hzPerBin = this.audioCtx.sampleRate / a.fftSize;
    let voice = 0, total = 0;
    spec.forEach((db, i) => {
      const p = Math.pow(10, db / 10);
      total += p;
      const hz = i * hzPerBin;
      if (hz >= 300 && hz <= 3400) voice += p;
    });
    return { rms, voiceShare: total > 0 ? voice / total : 0 };
  }

  analyzeMic() {
    const o = this.obs, c = this.cfg;
    const { rms, voiceShare } = this.micLevel();
    o.rms = rms;
    o.threshold = Math.max(this.noise * c.SPEECH_NOISE_FACTOR, c.SPEECH_MIN_RMS);
    o.speaking = this.noiseReady && rms > o.threshold && voiceShare > 0.5;
  }

  /* ---------- calibration ---------- */

  /**
   * The student looks at the middle of the screen and stays quiet.
   * Saves their normal head and eye position (the camera is usually above
   * the screen, so "looking at the screen" is not exactly straight) and
   * the room noise. Returns false if one face was not visible most of the time.
   */
  async calibrate(seconds = this.cfg.CALIBRATION_SECONDS) {
    const samples = [], noise = [];
    this.baseline = { yaw: 0, pitch: 0, eyeH: 0, eyeV: 0 };
    const end = performance.now() + seconds * 1000;
    while (performance.now() < end) {
      await new Promise((r) => setTimeout(r, 100));
      noise.push(this.micLevel().rms);
      const o = this.obs;
      if (o.faces === 1 && o.blink < 0.5) samples.push({ yaw: o.yaw, pitch: o.pitch, eyeH: o.eyeH, eyeV: o.eyeV });
    }
    noise.sort((a, b) => a - b);
    this.noise = noise[Math.floor(noise.length / 2)] || 0;  // median ignores one click or cough
    this.noiseReady = true;

    if (samples.length < seconds * 5) return false;          // face seen less than half the time
    const med = (k) => {
      const v = samples.map((s) => s[k]).sort((a, b) => a - b);
      return v[Math.floor(v.length / 2)];
    };
    this.baseline = { yaw: med("yaw"), pitch: med("pitch"), eyeH: med("eyeH"), eyeV: med("eyeV") };
    this.calibrated = true;
    return true;
  }
}

// Try the GPU first, fall back to the CPU on machines without WebGL support
async function createTask(Task, vision, options) {
  try {
    return await Task.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: "GPU" } });
  } catch (e) {
    return await Task.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: "CPU" } });
  }
}
