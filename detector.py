"""
detector.py — YOLOv8 inference running in a background thread
"""
from __future__ import annotations
import threading
import time
import cv2
import numpy as np
from ultralytics import YOLO


# 80 COCO class names
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
    "toothbrush",
]

# Color palette per class (consistent across frames)
np.random.seed(42)
CLASS_COLORS = {
    name: tuple(int(c) for c in np.random.randint(80, 255, 3))
    for name in COCO_CLASSES
}
# Override some important ones
CLASS_COLORS.update({
    "person":     (93,  202, 165),
    "car":        (255, 180,  50),
    "cell phone": (180, 100, 255),
    "laptop":     (100, 160, 255),
    "cat":        (255, 130, 130),
    "dog":        (130, 200, 255),
})


class Detection:
    __slots__ = ("label", "confidence", "box", "color")

    def __init__(self, label: str, confidence: float, box: tuple):
        self.label      = label
        self.confidence = confidence
        self.box        = box   # (x1, y1, x2, y2) in pixels
        self.color      = CLASS_COLORS.get(label, (200, 200, 200))


class Detector:
    def __init__(self, model_size: str = "n"):
        self.model      = YOLO(f"yolov8{model_size}.pt")
        self.confidence = 0.45
        self.paused     = False

        self._cap:      cv2.VideoCapture = None  # type: ignore
        self._thread:   threading.Thread = None  # type: ignore
        self._lock      = threading.Lock()
        self._running   = False

        # shared state updated by background thread
        self.frame:      np.ndarray | None = None
        self.detections: list[Detection]   = []
        self.inference_ms: float           = 0.0
        self.frame_count: int              = 0

    # ── public ───────────────────────────────────────────────────────────────

    def start(self, cam_index: int = 0):
        self._cap = cv2.VideoCapture(cam_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()

    def get_state(self):
        """Thread-safe snapshot of current frame + detections."""
        with self._lock:
            frame = self.frame.copy() if self.frame is not None else None
            dets  = list(self.detections)
            ms    = self.inference_ms
        return frame, dets, ms

    # ── background loop ───────────────────────────────────────────────────────

    def _loop(self):
        while self._running:
            if self.paused:
                time.sleep(0.05)
                continue

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)  # mirror like a selfie

            t0      = time.perf_counter()
            results = self.model(frame, conf=self.confidence,
                                 verbose=False, stream=False)
            ms      = (time.perf_counter() - t0) * 1000

            detections = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    label  = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
                    conf   = float(box.conf[0])
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                    detections.append(Detection(label, conf, (x1, y1, x2, y2)))

            # convert BGR → RGB for Pygame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            with self._lock:
                self.frame        = rgb
                self.detections   = detections
                self.inference_ms = ms
                self.frame_count += 1
