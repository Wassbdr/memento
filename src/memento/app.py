"""Python API of the assistant: one object for enrolment, vision, questions and speech.

    from memento.app import Memento

    memento = Memento.open("~/.memento")
    memento.enrol_person("lucas", "Lucas Martin", "son petit-fils", images, consent_given_by="Lucas Martin")
    for frame in device.frames.frames():
        for text in memento.see(frame.image, frame.timestamp).whispers:
            ...
    print(memento.ask("Qui ai-je vu ce matin ?").text)

Everything is stored under one home directory: `snapshot.json` (the personal graph as JSON),
`faces.bin` and `faces.key` (encrypted face embeddings), `scene.npz` (places and objects)
and `events.sqlite` (local log of recognitions). No frame is ever written.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
import urllib.request

import numpy as np

from memento.conversation.grounded import ABSTENTION_TEXT, GroundedAnswer, GroundedAnswerer, GroundedConfig, fold
from memento.memory import PatientMemorySnapshot, PatientProfile, PersonProfile, PlaceProfile

DEFAULT_HOME = "~/.memento"
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"
UNKNOWN_PERSON_TEXT = "Je ne reconnais pas cette personne."
NOBODY_TEXT = "Je ne vois personne devant vous."

_WHO_IS_THIS = re.compile(r"\b(qui est[- ]ce|c'est qui|qui est (la|devant moi|cette personne|ce monsieur|cette dame)|qui me parle)\b")
_WHERE_AM_I = re.compile(r"\b(ou suis[- ]je|ou est[- ]ce que je suis|dans quelle piece suis[- ]je)\b")


def ollama_generate(model: str = DEFAULT_LLM_MODEL, *, base_url: str | None = None, max_tokens: int = 96) -> Callable[[list[dict]], str]:
    """Chat completion against a local Ollama server, deterministic settings."""

    base_url = (base_url or os.getenv("MEMENTO_OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")

    def generate(messages: list[dict]) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0.0, "seed": 0, "num_predict": max_tokens},
        }
        request = urllib.request.Request(f"{base_url}/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())["message"]["content"].strip()

    return generate


class Memento:
    """Local assistant state for one patient."""

    def __init__(
        self,
        home: str | Path = DEFAULT_HOME,
        *,
        snapshot: PatientMemorySnapshot | None = None,
        generate: Callable[[list[dict]], str] | None = None,
        embed_model: object | None = None,
        grounded_config: GroundedConfig | None = None,
        whisper_frames: int = 4,
        whisper_cooldown_seconds: float = 600.0,
    ) -> None:
        self.home = Path(home).expanduser()
        self.home.mkdir(parents=True, exist_ok=True)
        if snapshot is not None:
            self._snapshot = snapshot
            self._write_snapshot()
        elif self.snapshot_path.exists():
            from memento.runtime.bootstrap import load_snapshot_from_json_file

            self._snapshot = load_snapshot_from_json_file(self.snapshot_path)
        else:
            self._snapshot = PatientMemorySnapshot(patient=PatientProfile("patient", "Patient"))
        self._generate = generate or ollama_generate()
        self._embed_model = embed_model
        self._grounded_config = grounded_config
        self._whisper_options = {"min_frames": whisper_frames, "cooldown_seconds": whisper_cooldown_seconds}
        self._chain = None
        self._answerer: GroundedAnswerer | None = None
        self._last_frame = None

    @classmethod
    def open(cls, home: str | Path = DEFAULT_HOME, **options) -> Memento:
        return cls(home, **options)

    # ------------------------------------------------------------------ paths
    @property
    def snapshot_path(self) -> Path:
        return self.home / "snapshot.json"

    @property
    def gallery_path(self) -> Path:
        return self.home / "faces.bin"

    @property
    def scene_path(self) -> Path:
        return self.home / "scene.npz"

    @property
    def events_path(self) -> Path:
        return self.home / "events.sqlite"

    @property
    def snapshot(self) -> PatientMemorySnapshot:
        return self._snapshot

    # ------------------------------------------------------------- recognition
    @property
    def chain(self):
        """Recognition chain, built on first use so that text-only use needs no vision dependency."""

        if self._chain is None:
            from memento.vision import (
                EncryptedGalleryStore,
                EventLog,
                ProactiveWhisperer,
                RecognitionChain,
                SceneGallery,
            )

            self._chain = RecognitionChain(
                EncryptedGalleryStore(self.gallery_path).load(),
                scene_gallery=SceneGallery.load(self.scene_path),
                event_log=EventLog(self.events_path),
                whisperer=ProactiveWhisperer(**self._whisper_options),
            )
        return self._chain

    def enrol_person(
        self,
        person_id: str,
        name: str,
        relationship: str,
        images: Sequence[np.ndarray],
        *,
        consent_given_by: str,
        notes: str = "",
    ) -> int:
        """Enrol a consenting person from 3 to 5 photos. Returns the number of usable photos.

        The photos are read, turned into embeddings and dropped. `consent_given_by` is mandatory.
        """

        from memento.vision import EncryptedGalleryStore

        if not consent_given_by.strip():
            raise ValueError("enrolment needs the name of the person who gave consent")
        observations = [self.chain.engine.observe(image) for image in images]
        embeddings = [o.embedding for o in observations if o is not None]
        self.chain.gallery.enrol(person_id, name, relationship, embeddings, consent_given_by=consent_given_by)
        EncryptedGalleryStore(self.gallery_path).save(self.chain.gallery)
        if notes or all(p.person_id != person_id for p in self._snapshot.people):
            people = tuple(p for p in self._snapshot.people if p.person_id != person_id)
            self._set_snapshot(replace(self._snapshot, people=(*people, PersonProfile(person_id, name, relationship, notes=notes))))
        return len(embeddings)

    def delete_person(self, person_id: str, *, keep_in_graph: bool = False) -> bool:
        """Erase a person: embeddings, recognition log entries and, unless asked otherwise, the graph entry."""

        from memento.vision import EncryptedGalleryStore

        removed = self.chain.delete_person(person_id)
        EncryptedGalleryStore(self.gallery_path).save(self.chain.gallery)
        if not keep_in_graph:
            self._set_snapshot(
                replace(
                    self._snapshot,
                    people=tuple(p for p in self._snapshot.people if p.person_id != person_id),
                    episodes=tuple(
                        replace(e, people_ids=tuple(i for i in e.people_ids if i != person_id)) for e in self._snapshot.episodes
                    ),
                )
            )
        self._answerer = None
        return removed

    def enrol_place(self, place_id: str, label: str, images: Sequence[np.ndarray]) -> None:
        self._enrol_scene(place_id, label, "place", images)
        if all(p.place_id != place_id for p in self._snapshot.places):
            self._set_snapshot(replace(self._snapshot, places=(*self._snapshot.places, PlaceProfile(place_id, label, "home_room"))))

    def enrol_object(self, object_id: str, label: str, images: Sequence[np.ndarray]) -> None:
        self._enrol_scene(object_id, label, "object", images)

    def _enrol_scene(self, item_id: str, label: str, kind: str, images: Sequence[np.ndarray]) -> None:
        from memento.vision.scene import SceneEmbedder

        chain = self.chain
        if chain.scene_embedder is None:
            chain.scene_embedder = SceneEmbedder()
        chain.scene_gallery.enrol(item_id, label, kind, chain.scene_embedder.embed_many(list(images)))
        chain.scene_gallery.save(self.scene_path)

    def people(self) -> list[dict]:
        return [
            {"person_id": p.person_id, "name": p.name, "relationship": p.relationship, "photos": len(p.embeddings)}
            for p in self.chain.gallery.people()
        ]

    def see(self, image: np.ndarray, timestamp: float):
        """Process one camera frame. The frame is not kept. Returns the chain's `FrameResult`."""

        result = self.chain.process(image, timestamp)
        self._last_frame = result
        if result.new_events:
            self._answerer = None
        return result

    def recognition_log(self, *, since: datetime | None = None) -> list[dict]:
        return [asdict(event) for event in self.chain.event_log.events(since=since)]

    # ---------------------------------------------------------------- questions
    def memory(self) -> PatientMemorySnapshot:
        """Personal graph plus the events observed by the recognition chain."""

        if not self.events_path.exists() and self._chain is None:
            return self._snapshot
        from memento.vision import events_to_episodes

        relationships = {p.person_id: p.relationship_to_patient for p in self._snapshot.people}
        observed = events_to_episodes(
            self.chain.event_log.events(),
            relationships,
            known_people=set(relationships),
            known_places={p.place_id for p in self._snapshot.places},
        )
        return replace(self._snapshot, episodes=(*self._snapshot.episodes, *observed))

    def sync_graph(self, engine) -> object:
        """Write the personal graph and the observed events to Neo4j and ChromaDB through a `MemorySyncEngine`."""

        return engine.sync_snapshot(self.memory())

    def ask(self, question: str, *, now: datetime | None = None) -> GroundedAnswer:
        """Answer from memory, or say that the information is not there."""

        now = now or datetime.now()
        folded = fold(question)
        if _WHO_IS_THIS.search(folded):
            return self._who_is_this()
        if _WHERE_AM_I.search(folded) and self._chain is not None and self._chain.current_place is not None:
            return GroundedAnswer(f"Vous êtes dans {self._chain.current_place.label}.", False, "live_place")
        if self._answerer is None:
            self._answerer = GroundedAnswerer(
                self.memory(), generate=self._generate, embed_model=self._embed_model, config=self._grounded_config
            )
        return self._answerer.answer(question, now=now)

    def ask_stream(self, question: str, *, now: datetime | None = None) -> Iterator[str]:
        """Answer sentence by sentence, for speech. The guards run on the full answer first."""

        from memento.audio.fast import split_sentences

        yield from split_sentences(self.ask(question, now=now).text)

    def _who_is_this(self) -> GroundedAnswer:
        from memento.vision import whisper_text

        frame = self._last_frame
        if frame is None or not frame.faces:
            return GroundedAnswer(NOBODY_TEXT, True, "no_face")
        named = [face for face in frame.faces if face.stable and face.person_id]
        if not named:
            return GroundedAnswer(UNKNOWN_PERSON_TEXT, True, "unknown_person")
        parts = []
        for face in named:
            person = self.chain.gallery.get(face.person_id)
            parts.append(whisper_text(person.name, person.relationship))
        return GroundedAnswer(" ".join(parts), False, "live_face")

    # ------------------------------------------------------------------ storage
    def _set_snapshot(self, snapshot: PatientMemorySnapshot) -> None:
        self._snapshot = snapshot
        self._answerer = None
        self._write_snapshot()

    def _write_snapshot(self) -> None:
        temporary = self.snapshot_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(asdict(self._snapshot), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.snapshot_path)

    def close(self) -> None:
        if self._chain is not None:
            self._chain.event_log.close()


__all__ = ["ABSTENTION_TEXT", "DEFAULT_HOME", "NOBODY_TEXT", "UNKNOWN_PERSON_TEXT", "Memento", "ollama_generate"]
