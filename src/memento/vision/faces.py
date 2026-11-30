"""Face detection and embedding on CPU with OpenCV Zoo YuNet (MIT) and SFace (Apache-2.0)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import SFACE, YUNET, ensure_model

EMBEDDING_SIZE = 128


@dataclass(frozen=True)
class FaceDetection:
    """One detected face: `box` is (x, y, width, height) in pixels, `raw` is the YuNet row."""

    box: tuple[float, float, float, float]
    score: float
    raw: np.ndarray

    @property
    def size(self) -> float:
        return float(min(self.box[2], self.box[3]))

    @property
    def yaw_proxy(self) -> float:
        """Horizontal nose offset between the eyes, 0 for a frontal face, about 1 for a profile."""

        right_eye_x, left_eye_x, nose_x = self.raw[4], self.raw[6], self.raw[8]
        span = abs(left_eye_x - right_eye_x)
        if span < 1e-3:
            return 1.0
        return float(abs(nose_x - (left_eye_x + right_eye_x) / 2.0) / span * 2.0)


@dataclass(frozen=True)
class FaceObservation:
    """A detection with its embedding and quality score in [0, 1]."""

    detection: FaceDetection
    embedding: np.ndarray
    quality: float


class FaceEngine:
    """YuNet detector plus SFace embedder.

    `flip_augment` averages the embedding of the aligned crop and of its mirror
    image, which costs one extra SFace pass per face.
    """

    def __init__(
        self,
        *,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        max_side: int = 640,
        flip_augment: bool = True,
    ) -> None:
        import cv2

        self._cv2 = cv2
        self._detector = cv2.FaceDetectorYN.create(str(ensure_model(YUNET)), "", (320, 320), score_threshold, nms_threshold, 50)
        self._recognizer = cv2.FaceRecognizerSF.create(str(ensure_model(SFACE)), "")
        self._max_side = max_side
        self._flip_augment = flip_augment

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        """Detect faces, largest first. Coordinates are in the input image."""

        cv2 = self._cv2
        height, width = image.shape[:2]
        scale = min(self._max_side / max(height, width), 1.0)
        resized = cv2.resize(image, (int(width * scale), int(height * scale))) if scale < 1.0 else image
        self._detector.setInputSize((resized.shape[1], resized.shape[0]))
        _, rows = self._detector.detect(resized)
        detections = []
        for row in rows if rows is not None else ():
            row = row.astype(np.float32).copy()
            row[:14] /= scale
            detections.append(FaceDetection(box=tuple(float(v) for v in row[:4]), score=float(row[14]), raw=row))
        detections.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return detections

    def align(self, image: np.ndarray, detection: FaceDetection) -> np.ndarray:
        return self._recognizer.alignCrop(image, detection.raw)

    def embed_aligned(self, crop: np.ndarray) -> np.ndarray:
        feature = self._recognizer.feature(crop).reshape(-1).astype(np.float32)
        if self._flip_augment:
            feature = feature + self._recognizer.feature(self._cv2.flip(crop, 1)).reshape(-1).astype(np.float32)
        return _unit(feature)

    def observe(self, image: np.ndarray, detection: FaceDetection | None = None) -> FaceObservation | None:
        """Embed one face (the largest one when `detection` is not given)."""

        if detection is None:
            detections = self.detect(image)
            if not detections:
                return None
            detection = detections[0]
        crop = self.align(image, detection)
        return FaceObservation(detection=detection, embedding=self.embed_aligned(crop), quality=self.quality(crop, detection))

    def observe_all(self, image: np.ndarray, *, max_faces: int = 4) -> list[FaceObservation]:
        observations = []
        for detection in self.detect(image)[:max_faces]:
            observation = self.observe(image, detection)
            if observation is not None:
                observations.append(observation)
        return observations

    def quality(self, crop: np.ndarray, detection: FaceDetection) -> float:
        """Quality in [0, 1] from sharpness, exposure, face size and detector score."""

        cv2 = self._cv2
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 150.0, 1.0)
        mean = float(gray.mean())
        exposure = float(np.clip(1.0 - abs(mean - 120.0) / 120.0, 0.0, 1.0))
        size = min(detection.size / 80.0, 1.0)
        frontal = float(np.clip(1.0 - detection.yaw_proxy, 0.0, 1.0))
        score = float(np.clip((detection.score - 0.5) / 0.4, 0.0, 1.0))
        return float(0.3 * sharpness + 0.15 * exposure + 0.25 * size + 0.15 * frontal + 0.15 * score)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector
