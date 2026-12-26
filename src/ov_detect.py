"""Text-prompted detection with YOLO-World, the alternative to showing an exemplar."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    score: float
    label: str


class TextDetector:
    def __init__(self, weights: str = "weights/yolov8s-worldv2.pt", device: str = "cpu"):
        from ultralytics import YOLOWorld

        self.model = YOLOWorld(weights)
        self.device = device
        self._prompt = None

    def detect(self, image: np.ndarray, prompt: str, min_score: float = 0.01) -> list[Detection]:
        """Boxes for a free-text prompt such as "red backpack", best first."""
        if prompt != self._prompt:
            self.model.set_classes([prompt])
            self._prompt = prompt
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        boxes = self.model.predict(bgr, conf=min_score, device=self.device, verbose=False)[0].boxes
        found = [
            Detection(tuple(xyxy), float(score), prompt)
            for xyxy, score in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True)
        ]
        return sorted(found, key=lambda d: -d.score)
