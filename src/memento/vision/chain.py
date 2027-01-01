"""The recognition chain: frames in, identities, context, events and whispers out."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter

import numpy as np

from .events import (
    OBJECT_SEEN,
    PERSON_SEEN,
    PLACE_ENTERED,
    UNKNOWN_SEEN,
    EventLog,
    ObservationEvent,
    bare_relationship,
)
from .faces import FaceEngine
from .gallery import FaceGallery
from .scene import OBJECT, PLACE, SceneEmbedder, SceneGallery, SceneMatch, object_crops
from .tracking import FaceTrack, FaceTracker


@dataclass(frozen=True)
class SeenFace:
    track_id: int
    box: tuple[float, float, float, float]
    person_id: str | None
    name: str | None
    score: float
    stable: bool


@dataclass
class FrameResult:
    timestamp: float
    faces: list[SeenFace] = field(default_factory=list)
    place: SceneMatch | None = None
    objects: list[SceneMatch] = field(default_factory=list)
    whispers: list[str] = field(default_factory=list)
    new_events: list[ObservationEvent] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


class ProactiveWhisperer:
    """Says who is there, once: after `min_frames` stable frames, then silent for `cooldown_seconds`.

    Only enrolled people are announced. An unknown face never produces a whisper.
    """

    def __init__(self, *, min_frames: int = 4, cooldown_seconds: float = 600.0) -> None:
        self.min_frames = min_frames
        self.cooldown_seconds = cooldown_seconds
        self._last: dict[str, float] = {}

    def consider(self, track: FaceTrack, name: str, relationship: str, timestamp: float) -> str | None:
        person_id = track.stable_person_id
        if person_id is None or track.stable_frames < self.min_frames:
            return None
        last = self._last.get(person_id)
        if last is not None and timestamp - last < self.cooldown_seconds:
            return None
        self._last[person_id] = timestamp
        return whisper_text(name, relationship)

    def forget(self, person_id: str) -> None:
        self._last.pop(person_id, None)


def whisper_text(name: str, relationship: str) -> str:
    first_name = name.split()[0]
    relationship = bare_relationship(relationship)
    if not relationship:
        return f"C'est {first_name}."
    possessive = "ton" if relationship[0].lower() in "aeiouyhéèê" or _masculine(relationship) else "ta"
    return f"C'est {first_name}, {possessive} {relationship}."


def _masculine(relationship: str) -> bool:
    feminine = ("fille", "petite-fille", "sœur", "soeur", "femme", "épouse", "mère", "nièce", "voisine", "cousine", "belle-fille", "tante")
    return relationship.lower().split()[0] not in feminine


class RecognitionChain:
    """Runs faces at every frame and scene context every `scene_every` frames.

    Frames are processed and dropped: nothing in this class keeps or writes an image.
    """

    def __init__(
        self,
        gallery: FaceGallery,
        *,
        engine: FaceEngine | None = None,
        scene_gallery: SceneGallery | None = None,
        scene_embedder: SceneEmbedder | None = None,
        event_log: EventLog | None = None,
        whisperer: ProactiveWhisperer | None = None,
        tracker: FaceTracker | None = None,
        scene_every: int = 4,
        log_unknown: bool = False,
    ) -> None:
        self.gallery = gallery
        self.engine = engine or FaceEngine()
        self.scene_gallery = scene_gallery
        self.scene_embedder = scene_embedder or (SceneEmbedder() if scene_gallery is not None and scene_gallery.items() else None)
        self.event_log = event_log if event_log is not None else EventLog()
        self.whisperer = whisperer or ProactiveWhisperer()
        self.tracker = tracker or FaceTracker(gallery)
        self.scene_every = max(scene_every, 1)
        self.log_unknown = log_unknown
        self._frame_count = 0
        self._place: SceneMatch | None = None

    @property
    def current_place(self) -> SceneMatch | None:
        return self._place

    def process(self, image: np.ndarray, timestamp: float) -> FrameResult:
        result = FrameResult(timestamp=timestamp)
        moment = datetime.fromtimestamp(timestamp)

        started = perf_counter()
        if self.scene_embedder is not None and self._frame_count % self.scene_every == 0:
            self._update_scene(image, moment, result)
        result.place = self._place
        result.timings_ms["scene"] = (perf_counter() - started) * 1000.0

        started = perf_counter()
        observations = self.engine.observe_all(image)
        tracks = self.tracker.update(observations, timestamp)
        result.timings_ms["faces"] = (perf_counter() - started) * 1000.0

        for track in tracks:
            stable = self.tracker.is_stable(track)
            person = self.gallery.get(track.stable_person_id) if stable else None
            result.faces.append(
                SeenFace(
                    track_id=track.track_id,
                    box=track.box,
                    person_id=person.person_id if person else None,
                    name=person.name if person else None,
                    score=track.identification.score,
                    stable=stable,
                )
            )
            if person is not None:
                event, created = self.event_log.record(
                    PERSON_SEEN,
                    person.person_id,
                    person.name,
                    moment,
                    place_id=self._place.item_id if self._place else None,
                    place_label=self._place.label if self._place else None,
                    score=track.identification.score,
                )
                if created:
                    result.new_events.append(event)
                text = self.whisperer.consider(track, person.name, person.relationship, timestamp)
                if text:
                    result.whispers.append(text)
            elif self.log_unknown and track.frames == 3:
                self.event_log.record(UNKNOWN_SEEN, "unknown", "personne inconnue", moment)
        self._frame_count += 1
        return result

    def _update_scene(self, image: np.ndarray, moment: datetime, result: FrameResult) -> None:
        crops = object_crops(image) if self.scene_gallery.items(OBJECT) else []
        embeddings = self.scene_embedder.embed_many([image, *crops])
        place = self.scene_gallery.match(embeddings[:1], PLACE)
        if place is not None:
            self._place = place
            event, created = self.event_log.record(PLACE_ENTERED, place.item_id, place.label, moment, score=place.score)
            if created:
                result.new_events.append(event)
        if crops:
            for match in self.scene_gallery.match_objects(embeddings[1:]):
                result.objects.append(match)
                event, created = self.event_log.record(
                    OBJECT_SEEN,
                    match.item_id,
                    match.label,
                    moment,
                    place_id=self._place.item_id if self._place else None,
                    place_label=self._place.label if self._place else None,
                    score=match.score,
                )
                if created:
                    result.new_events.append(event)

    def delete_person(self, person_id: str) -> bool:
        """Remove a person from the gallery, the whisper state and the event log."""

        removed = self.gallery.delete_person(person_id)
        self.whisperer.forget(person_id)
        self.event_log.delete_subject(person_id)
        return removed
