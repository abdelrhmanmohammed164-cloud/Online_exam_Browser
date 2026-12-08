// Our trained phone detector in the browser (YOLO11n .onnx files).
// Same steps as phone_model.py: letterbox to 640x640, run, keep boxes above
// the confidence, remove overlapping boxes (NMS), map back to video pixels.
// With several models (v1 + v2) the image is prepared once, every model runs on it,
// and their boxes are merged: a phone counts if ANY of them sees it.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export class PhoneModel {
  /** urls: one .onnx path or a list of them */
  static async load(urls, size = 640) {
    const list = Array.isArray(urls) ? urls : [urls];
    const sessions = [];
    for (const u of list) {
      sessions.push(await ort.InferenceSession.create(u, { executionProviders: ["wasm"] }));
    }
    return new PhoneModel(sessions, size);
  }

  constructor(sessions, size) {
    this.sessions = sessions;
    this.size = size;
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = size;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  /** source: a <video>, <img> or <canvas>. Returns [{originX, originY, width, height, score}] in source pixels. */
  async detect(source, conf = 0.25, iouLimit = 0.5) {
    const W = source.videoWidth || source.naturalWidth || source.width;
    const H = source.videoHeight || source.naturalHeight || source.height;
    const S = this.size;
    const scale = S / Math.max(W, H);
    const nw = Math.round(W * scale), nh = Math.round(H * scale);
    const left = Math.floor((S - nw) / 2), top = Math.floor((S - nh) / 2);

    // Letterbox: keep the shape, pad with grey like in training
    const g = this.ctx;
    g.fillStyle = "rgb(114,114,114)";
    g.fillRect(0, 0, S, S);
    g.drawImage(source, left, top, nw, nh);
    const px = g.getImageData(0, 0, S, S).data;

    // RGBA pixels -> 3 x 640 x 640 floats in 0..1 (prepared once for all models)
    const area = S * S;
    const input = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      input[i] = px[i * 4] / 255;
      input[area + i] = px[i * 4 + 1] / 255;
      input[2 * area + i] = px[i * 4 + 2] / 255;
    }
    const tensor = new ort.Tensor("float32", input, [1, 3, S, S]);

    const cands = [];
    for (const session of this.sessions) {
      const out = (await session.run({ [session.inputNames[0]]: tensor }))[session.outputNames[0]].data;
      const n = out.length / 5;   // rows: cx, cy, w, h, score; each row has n values
      for (let i = 0; i < n; i++) {
        const score = out[4 * n + i];
        if (score < conf) continue;
        const cx = out[i], cy = out[n + i], w = out[2 * n + i], h = out[3 * n + i];
        cands.push({
          x: (cx - w / 2 - left) / scale, y: (cy - h / 2 - top) / scale,
          w: w / scale, h: h / scale, score,
        });
      }
    }
    cands.sort((a, b) => b.score - a.score);

    // One NMS over the boxes of all models
    const kept = [];
    for (const c of cands) {
      if (kept.every((k) => iou(k, c) < iouLimit)) kept.push(c);
    }
    return kept.map((b) => {
      const x0 = Math.max(0, b.x), y0 = Math.max(0, b.y);
      const x1 = Math.min(W, b.x + b.w), y1 = Math.min(H, b.y + b.h);
      return { originX: x0, originY: y0, width: x1 - x0, height: y1 - y0, score: b.score };
    });
  }
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  return inter / (a.w * a.h + b.w * b.h - inter + 1e-9);
}
