"""Places and objects: few-shot matching of enrolled rooms and personal objects.

A carer enrols each room and each object (keys, glasses, pill box) with a few
photos. At run time a frame is compared with the enrolled examples through
MobileNetV2 features (OpenCV Zoo, Apache-2.0). Anything below the gate is
reported as not recognised.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .models import MOBILENET, ensure_model

PLACE = "place"
OBJECT = "object"
# Pooled features before the classifier: tensor name (OpenCV 5) or layer name (OpenCV 4).
_FEATURE_NAMES = ("472", "Reshape_103")
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0


class SceneEmbedder:
    """Global image descriptor (1280 values, unit norm) from MobileNetV2."""

    def __init__(self) -> None:
        import cv2

        self._cv2 = cv2
        self._net = cv2.dnn.readNet(str(ensure_model(MOBILENET)))
        self._feature_name: str | None = None

    def embed(self, image: np.ndarray) -> np.ndarray:
        return self.embed_many([image])[0]

    def embed_many(self, images: list[np.ndarray]) -> np.ndarray:
        cv2 = self._cv2
        batch = []
        for image in images:
            rgb = cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            batch.append(((rgb.astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1))
        self._net.setInput(np.stack(batch))
        features = None
        for name in (self._feature_name,) if self._feature_name else _FEATURE_NAMES:
            try:
                features = self._net.forward(name)
                self._feature_name = name
                break
            except cv2.error:
                continue
        if features is None:
            raise RuntimeError("MobileNetV2 feature layer not found in this OpenCV version")
        features = features.reshape(len(images), -1).astype(np.float32)
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)


def object_crops(image: np.ndarray) -> list[np.ndarray]:
    """Overlapping crops in which a hand-sized object fills a large part of the view."""

    height, width = image.shape[:2]
    crops = []
    for rows, cols in ((3, 3),):
        crop_h, crop_w = int(height / rows * 1.3), int(width / cols * 1.3)
        for r in range(rows):
            for c in range(cols):
                top = min(int(r * height / rows), height - crop_h)
                left = min(int(c * width / cols), width - crop_w)
                crops.append(image[top : top + crop_h, left : left + crop_w])
    return crops


@dataclass(frozen=True)
class SceneMatch:
    item_id: str
    label: str
    kind: str
    score: float


class SceneGallery:
    """Enrolled places and objects with a similarity gate."""

    def __init__(self, *, place_threshold: float = 0.62, object_threshold: float = 0.75, margin: float = 0.03) -> None:
        self.place_threshold = place_threshold
        self.object_threshold = object_threshold
        self.margin = margin
        self._items: dict[str, dict] = {}

    def enrol(self, item_id: str, label: str, kind: str, embeddings: np.ndarray) -> None:
        if kind not in (PLACE, OBJECT):
            raise ValueError("kind must be 'place' or 'object'")
        self._items[item_id] = {"label": label, "kind": kind, "embeddings": np.asarray(embeddings, dtype=np.float32)}

    def delete(self, item_id: str) -> bool:
        return self._items.pop(item_id, None) is not None

    def items(self, kind: str | None = None) -> list[tuple[str, str, str]]:
        return [(i, v["label"], v["kind"]) for i, v in self._items.items() if kind in (None, v["kind"])]

    def match(self, embeddings: np.ndarray, kind: str) -> SceneMatch | None:
        """Best enrolled item of `kind` over the given embeddings (one per crop), or None."""

        embeddings = np.atleast_2d(embeddings)
        ranked = []
        for item_id, item in self._items.items():
            if item["kind"] != kind:
                continue
            ranked.append((float((embeddings @ item["embeddings"].T).max()), item_id))
        if not ranked:
            return None
        ranked.sort(reverse=True)
        best, item_id = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else -1.0
        threshold = self.place_threshold if kind == PLACE else self.object_threshold
        if best < threshold or best - second < self.margin:
            return None
        return SceneMatch(item_id=item_id, label=self._items[item_id]["label"], kind=kind, score=best)

    def match_objects(self, embeddings: np.ndarray) -> list[SceneMatch]:
        """Enrolled objects found in the crops: per crop, the best object if it passes the gate."""

        embeddings = np.atleast_2d(embeddings)
        objects = [(item_id, item) for item_id, item in self._items.items() if item["kind"] == OBJECT]
        if not objects:
            return []
        scores = np.stack([(embeddings @ item["embeddings"].T).max(axis=1) for _, item in objects], axis=1)
        found: dict[str, float] = {}
        for row in scores:
            order = np.argsort(row)[::-1]
            best = float(row[order[0]])
            second = float(row[order[1]]) if len(order) > 1 else -1.0
            if best >= self.object_threshold and best - second >= self.margin:
                item_id = objects[order[0]][0]
                found[item_id] = max(found.get(item_id, 0.0), best)
        return sorted(
            (SceneMatch(item_id=i, label=self._items[i]["label"], kind=OBJECT, score=v) for i, v in found.items()),
            key=lambda m: m.score,
            reverse=True,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {i: {"label": v["label"], "kind": v["kind"]} for i, v in self._items.items()}
        arrays = {f"e_{n}": v["embeddings"] for n, v in enumerate(self._items.values())}
        with open(path, "wb") as handle:
            np.savez_compressed(handle, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str | Path, **options) -> SceneGallery:
        gallery = cls(**options)
        path = Path(path)
        if not path.exists():
            return gallery
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            for n, (item_id, info) in enumerate(meta.items()):
                gallery.enrol(item_id, info["label"], info["kind"], data[f"e_{n}"])
        return gallery
