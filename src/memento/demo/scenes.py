"""Synthetic first-person material for the demo, the tests and the tutorial.

Faces are CC0 synthetic portraits (see `assets/faces/SOURCE.md`). Rooms and
objects are drawn procedurally. Everything is seeded: the same call returns the
same pixels.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

FACES_DIR = Path(__file__).parent / "assets" / "faces"
FRAME_SIZE = (640, 480)
DEMO_START = datetime(2026, 11, 30, 9, 40, 0)

ROOMS = {
    "kitchen": "la cuisine",
    "living_room": "le salon",
}
OBJECTS = {
    "keys": "vos clés",
    "pill_box": "votre pilulier bleu",
}


def load_face(name: str) -> np.ndarray:
    import cv2

    image = cv2.imread(str(FACES_DIR / f"{name}.jpg"))
    if image is None:
        raise FileNotFoundError(name)
    return image


def face_views(name: str, count: int = 4, *, seed: int = 0) -> list[np.ndarray]:
    """Enrolment photos of one synthetic person: the portrait under small pose and light changes."""

    import cv2

    rng = np.random.default_rng([seed, sum(name.encode())])
    base = load_face(name)
    height, width = base.shape[:2]
    views = []
    for index in range(count):
        if index == 0:
            views.append(base.copy())
            continue
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(rng.uniform(-10, 10)), float(rng.uniform(0.9, 1.1)))
        matrix[:, 2] += rng.uniform(-8, 8, 2)
        view = cv2.warpAffine(base, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        if rng.random() < 0.5:
            source = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
            squeeze = float(rng.uniform(0.05, 0.12)) * width
            target = np.float32([[squeeze, squeeze / 2], [width, 0], [squeeze, height - squeeze / 2], [width, height]])
            view = cv2.warpPerspective(view, cv2.getPerspectiveTransform(source, target), (width, height), borderMode=cv2.BORDER_REFLECT)
        view = np.clip(view.astype(np.float32) * float(rng.uniform(0.75, 1.2)) + float(rng.uniform(-12, 12)), 0, 255).astype(np.uint8)
        views.append(view)
    return views


def room_image(room: str, *, seed: int = 0, size: tuple[int, int] = FRAME_SIZE) -> np.ndarray:
    """A drawn room seen from eye height, with a small viewpoint change per seed."""

    import cv2

    rng = np.random.default_rng([seed, sum(room.encode())])
    width, height = size
    shift = int(rng.integers(-30, 31))
    image = np.zeros((height, width, 3), np.uint8)
    if room == "kitchen":
        image[:] = (200, 225, 235)
        cv2.rectangle(image, (0, int(height * 0.68)), (width, height), (120, 150, 175), -1)
        for column in range(0, width, 40):
            cv2.line(image, (column + shift, 0), (column + shift, int(height * 0.3)), (230, 240, 245), 2)
        for row in range(0, int(height * 0.3), 40):
            cv2.line(image, (0, row), (width, row), (230, 240, 245), 2)
        cv2.rectangle(image, (40 + shift, int(height * 0.36)), (300 + shift, int(height * 0.68)), (70, 110, 150), -1)
        cv2.rectangle(image, (60 + shift, int(height * 0.40)), (160 + shift, int(height * 0.64)), (50, 85, 120), 3)
        cv2.rectangle(image, (180 + shift, int(height * 0.40)), (280 + shift, int(height * 0.64)), (50, 85, 120), 3)
        cv2.rectangle(image, (430 + shift, 60), (600 + shift, 230), (235, 200, 140), -1)
        cv2.rectangle(image, (430 + shift, 60), (600 + shift, 230), (250, 250, 250), 6)
        cv2.line(image, (515 + shift, 60), (515 + shift, 230), (250, 250, 250), 4)
        cv2.ellipse(image, (470 + shift, int(height * 0.8)), (150, 40), 0, 0, 360, (60, 200, 230), -1)
    elif room == "living_room":
        image[:] = (150, 175, 150)
        cv2.rectangle(image, (0, int(height * 0.7)), (width, height), (60, 80, 110), -1)
        cv2.rectangle(image, (60 + shift, int(height * 0.45)), (400 + shift, int(height * 0.75)), (70, 60, 150), -1)
        cv2.rectangle(image, (60 + shift, int(height * 0.36)), (400 + shift, int(height * 0.5)), (85, 75, 170), -1)
        cv2.circle(image, (150 + shift, int(height * 0.55)), 30, (200, 200, 90), -1)
        cv2.rectangle(image, (460 + shift, 70), (590 + shift, 190), (40, 40, 40), -1)
        cv2.rectangle(image, (470 + shift, 80), (580 + shift, 180), (190, 150, 90), -1)
        cv2.rectangle(image, (480 + shift, int(height * 0.5)), (500 + shift, int(height * 0.75)), (30, 50, 70), -1)
        cv2.ellipse(image, (490 + shift, int(height * 0.47)), (45, 30), 0, 180, 360, (200, 230, 250), -1)
    else:
        raise ValueError(room)
    noise = rng.normal(0, 3, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def object_image(name: str, *, seed: int = 0, size: int = 200) -> np.ndarray:
    """A drawn close-up of a personal object on a table."""

    import cv2

    rng = np.random.default_rng([seed, sum(name.encode())])
    image = np.full((size, size, 3), (95, 140, 180), np.uint8)
    cx, cy = size // 2 + int(rng.integers(-8, 9)), size // 2 + int(rng.integers(-8, 9))
    if name == "keys":
        cv2.circle(image, (cx - 30, cy - 20), 26, (60, 60, 200), 8)
        for offset, length in ((0, 70), (14, 60), (-14, 52)):
            cv2.line(image, (cx - 10, cy), (cx + length, cy + 30 + offset), (200, 210, 215), 9)
            cv2.circle(image, (cx - 10, cy), 12, (190, 200, 205), -1)
            cv2.rectangle(image, (cx + length - 12, cy + 30 + offset), (cx + length - 4, cy + 44 + offset), (200, 210, 215), -1)
    elif name == "pill_box":
        cv2.rectangle(image, (cx - 80, cy - 30), (cx + 80, cy + 30), (220, 120, 40), -1)
        for cell in range(7):
            left = cx - 78 + cell * 22
            cv2.rectangle(image, (left, cy - 28), (left + 20, cy + 28), (245, 170, 90), 2)
            cv2.putText(image, "LMMJVSD"[cell], (left + 4, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    else:
        raise ValueError(name)
    return np.clip(image.astype(np.float32) + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)


def compose_frame(
    room: str,
    *,
    face: str | None = None,
    face_position: tuple[int, int] = (320, 200),
    face_size: int = 170,
    obj: str | None = None,
    seed: int = 0,
) -> np.ndarray:
    """One first-person frame: a room, optionally a person facing the wearer and an object on the table."""

    import cv2

    frame = room_image(room, seed=seed)
    if obj is not None:
        patch = cv2.resize(object_image(obj, seed=seed), (150, 150))
        frame[315:465, 30:180] = patch
    if face is not None:
        rng = np.random.default_rng([seed, 99])
        portrait = cv2.resize(load_face(face), (face_size, face_size), interpolation=cv2.INTER_AREA)
        portrait = np.clip(portrait.astype(np.float32) * float(rng.uniform(0.9, 1.1)), 0, 255).astype(np.uint8)
        x = int(face_position[0] - face_size / 2 + rng.integers(-6, 7))
        y = int(face_position[1] - face_size / 2 + rng.integers(-4, 5))
        cv2.rectangle(frame, (x - 25, y + face_size - 10), (x + face_size + 25, 480), (90, 70, 60), -1)
        frame[y : y + face_size, x : x + face_size] = portrait
    return frame


def demo_frames() -> list[tuple[np.ndarray, str]]:
    """The replay scenario at 2 fps: (frame, what happens).

    Kitchen with the pill box, the grandson comes in, living room with the keys,
    then a person who is not enrolled.
    """

    script = []
    script += [("kitchen", None, "pill_box", "cuisine, pilulier sur la table")] * 4
    script += [("kitchen", "grandson", "pill_box", "le petit-fils entre")] * 8
    script += [("living_room", None, "keys", "salon, clés sur la table")] * 4
    script += [("living_room", "stranger_1", "keys", "une personne non enrôlée")] * 6
    script += [("living_room", "daughter", "keys", "la fille arrive")] * 6
    frames = []
    for index, (room, face, obj, caption) in enumerate(script):
        frames.append((compose_frame(room, face=face, obj=obj, seed=index), caption))
    return frames
