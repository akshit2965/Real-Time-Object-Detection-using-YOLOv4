"""Shared, bounded CPU inference for the web application."""
from pathlib import Path
import os
import threading
import time
import tempfile

import cv2
import numpy as np
from scripts.download_weights import ensure_weights

BASE_DIR = Path(__file__).resolve().parent


class Detector:
    def __init__(self):
        cv2.setNumThreads(int(os.environ.get("OPENCV_THREADS", "2")))
        self.net = None
        self.layers = None
        self.classes = (BASE_DIR / "coco.names").read_text().splitlines()
        self.lock = threading.Lock()

    @property
    def ready(self):
        return self.net is not None

    def _load(self):
        if self.net is not None:
            return
        # Vercel's application directory is read-only. Cache the model in /tmp.
        weights = (Path(tempfile.gettempdir()) / "object-lens" / "yolov4.weights"
                   if os.environ.get("VERCEL") == "1" else BASE_DIR / "yolov4.weights")
        weights = ensure_weights(weights)
        net = cv2.dnn.readNetFromDarknet(str(BASE_DIR / "yolov4.cfg"), str(weights))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.layers = net.getUnconnectedOutLayersNames()
        self.net = net

    def detect(self, frame, threshold=0.5):
        # One network per process. OpenCV Net is mutable and must not run concurrently.
        if not self.lock.acquire(blocking=False):
            return None
        try:
            self._load()
            started = time.perf_counter()
            height, width = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(frame, 1 / 255, (416, 416), swapRB=True)
            self.net.setInput(blob)
            outputs = self.net.forward(self.layers)
            groups = {}
            for output in outputs:
                for row in output:
                    class_id = int(np.argmax(row[5:]))
                    # OpenCV's Darknet output already includes objectness in class scores.
                    confidence = float(row[5 + class_id])
                    if confidence < threshold:
                        continue
                    cx, cy, w, h = row[:4] * [width, height, width, height]
                    x1, y1 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
                    x2, y2 = min(width, int(cx + w / 2)), min(height, int(cy + h / 2))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes, scores = groups.setdefault(class_id, ([], []))
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
                    scores.append(confidence)
            detections = []
            for class_id, (boxes, scores) in groups.items():
                for index in np.asarray(cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)).flatten():
                    detections.append({"label": self.classes[class_id],
                                       "confidence": round(scores[index], 4),
                                       "box": boxes[index]})
            detections.sort(key=lambda item: item["confidence"], reverse=True)
            return {"detections": detections, "width": width, "height": height,
                    "inference_ms": round((time.perf_counter() - started) * 1000)}
        finally:
            self.lock.release()
