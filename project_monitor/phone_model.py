"""
Our trained phone detector for Python, using onnxruntime.
The website runs the same .onnx files with onnxruntime-web, with the same steps.

One model:
    det = PhoneDetector("models/best.onnx")
Several models combined (a phone counts if ANY of them sees it):
    det = PhoneDetector(["models/best.onnx", "models/compare/v5.onnx"])
A COCO model (class 67 = cell phone):
    det = PhoneDetector("path/to/yolo_coco.onnx", class_ids=[67])

    boxes = det.detect(frame_bgr)   # [(x, y, w, h, score), ...] in pixels
"""

import cv2
import numpy as np
import onnxruntime as ort


class PhoneDetector:
    def __init__(self, paths, class_ids=(0,), size=640, conf=0.25, iou=0.5):
        if isinstance(paths, str):
            paths = [paths]
        self.sessions = [ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in paths]
        self.class_ids = list(class_ids)
        # input size comes from the model file itself (640, 480, 416, 320...)
        shape = self.sessions[0].get_inputs()[0].shape
        self.size = shape[2] if isinstance(shape[2], int) else size
        self.conf, self.iou = conf, iou

    def _letterbox(self, img):
        """Resize keeping the shape, pad to a square with grey (as in training)."""
        h, w = img.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return canvas, scale, left, top

    def detect(self, frame_bgr):
        img, scale, left, top = self._letterbox(frame_bgr)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]                  # 1 x 3 x 640 x 640, prepared once for all models

        rects, scores = [], []
        for s in self.sessions:
            out = s.run(None, {s.get_inputs()[0].name: x})[0][0]   # (4 + classes) x 8400: cx, cy, w, h, scores
            sc = out[[4 + c for c in self.class_ids]].max(0)      # only the classes we care about
            keep = sc >= self.conf
            cx, cy, bw, bh = out[0][keep], out[1][keep], out[2][keep], out[3][keep]
            # back to the original frame's pixels
            rects += np.stack([(cx - bw / 2 - left) / scale, (cy - bh / 2 - top) / scale,
                               bw / scale, bh / scale], 1).tolist()
            scores += sc[keep].tolist()
        if not scores:
            return []

        # One NMS over the boxes of all models: overlapping boxes on the same phone become one
        idx = cv2.dnn.NMSBoxes(rects, scores, self.conf, self.iou)
        H, W = frame_bgr.shape[:2]
        boxes = []
        for i in np.array(idx).flatten():
            bx, by, bw_, bh_ = rects[i]
            bx0, by0 = max(0.0, bx), max(0.0, by)
            bx1, by1 = min(W, bx + bw_), min(H, by + bh_)
            boxes.append((int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0), float(scores[i])))
        return boxes
