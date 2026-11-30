"""Temporal smoothing: follow faces across frames and fuse their embeddings."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .faces import FaceObservation
from .gallery import FaceGallery, Identification


@dataclass
class FaceTrack:
    track_id: int
    box: tuple[float, float, float, float]
    last_seen: float
    first_seen: float
    observations: deque = field(default_factory=lambda: deque(maxlen=8))
    frames: int = 0
    identification: Identification = field(default_factory=lambda: Identification(None, 0.0, 0.0))
    stable_person_id: str | None = None
    stable_frames: int = 0

    def fused_embedding(self) -> np.ndarray:
        """Quality-weighted mean of the recent embeddings of this track."""

        weights = np.array([max(quality, 0.05) for _, quality in self.observations], dtype=np.float32)
        matrix = np.stack([embedding for embedding, _ in self.observations])
        fused = (matrix * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(fused))
        return fused / norm if norm > 0 else fused


class FaceTracker:
    """Associates detections across frames (IoU) and identifies each track.

    A track is identified from the fused embedding of its last frames, and its
    name becomes stable only after `min_stable_frames` consecutive frames with
    the same accepted identity. A single good-looking frame never names anyone,
    a face that replaces another one at the same place starts a new track, and
    the current frame can veto the fused decision.
    """

    def __init__(
        self,
        gallery: FaceGallery,
        *,
        iou_threshold: float = 0.2,
        max_gap_seconds: float = 2.5,
        min_quality: float = 0.25,
        min_stable_frames: int = 3,
        window: int = 8,
        same_face_cosine: float = 0.3,
        frame_floor: float = 0.1,
    ) -> None:
        self._gallery = gallery
        self._iou_threshold = iou_threshold
        self._max_gap = max_gap_seconds
        self._min_quality = min_quality
        self._min_stable = min_stable_frames
        self._window = window
        self._same_face_cosine = same_face_cosine
        self._frame_floor = frame_floor
        self._tracks: dict[int, FaceTrack] = {}
        self._next_id = 1

    @property
    def tracks(self) -> list[FaceTrack]:
        return list(self._tracks.values())

    def update(self, observations: list[FaceObservation], timestamp: float) -> list[FaceTrack]:
        """Feed the faces of one frame; returns the tracks seen in this frame."""

        for track_id in [t for t, track in self._tracks.items() if timestamp - track.last_seen > self._max_gap]:
            del self._tracks[track_id]

        updated: list[FaceTrack] = []
        free = dict(self._tracks)
        for observation in observations:
            box = observation.detection.box
            best_id, best_iou = None, self._iou_threshold
            for track_id, track in free.items():
                overlap = iou(box, track.box)
                # A different face at the same place in the image must not inherit the track.
                if track.observations and float(track.fused_embedding() @ observation.embedding) < self._same_face_cosine:
                    continue
                if overlap >= best_iou:
                    best_id, best_iou = track_id, overlap
            if best_id is None:
                track = FaceTrack(track_id=self._next_id, box=box, last_seen=timestamp, first_seen=timestamp)
                track.observations = deque(maxlen=self._window)
                self._tracks[track.track_id] = track
                self._next_id += 1
            else:
                track = free.pop(best_id)
            track.box = box
            track.last_seen = timestamp
            track.frames += 1
            if observation.quality >= self._min_quality:
                track.observations.append((observation.embedding, observation.quality))
            self._identify(track, observation)
            updated.append(track)
        return updated

    def _identify(self, track: FaceTrack, observation: FaceObservation) -> None:
        if not track.observations:
            track.identification = Identification(None, 0.0, 0.0)
        else:
            fused = self._gallery.identify(track.fused_embedding())
            # The current frame alone must not contradict the fused decision.
            if fused.person_id is not None:
                current = self._gallery.scores(observation.embedding)
                if max(current, key=current.get) != fused.person_id or current[fused.person_id] < self._gallery.threshold - self._frame_floor:
                    fused = Identification(None, fused.score, fused.margin, fused.best_candidate)
            track.identification = fused
        person_id = track.identification.person_id
        if person_id is not None and person_id == track.stable_person_id:
            track.stable_frames += 1
        elif person_id is not None:
            track.stable_person_id = person_id
            track.stable_frames = 1
        else:
            track.stable_person_id = None
            track.stable_frames = 0

    def is_stable(self, track: FaceTrack) -> bool:
        return track.stable_person_id is not None and track.stable_frames >= self._min_stable


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(right - left, 0.0) * max(bottom - top, 0.0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0
