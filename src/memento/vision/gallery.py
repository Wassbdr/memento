"""Enrolled people, open-set identification and encrypted storage of face embeddings."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

# Tuned on the dev split of the face benchmark (bench/face_bench.py), never on held-out.
DEFAULT_THRESHOLD = 0.45
DEFAULT_MARGIN = 0.05
UNKNOWN_PERSON = "unknown"
_MAGIC = b"MEMENTO-GALLERY-1\n"


@dataclass(frozen=True)
class Consent:
    """Who agreed to the enrolment, and when. Enrolment is refused without it."""

    given_by: str
    recorded_at: str
    note: str = ""


@dataclass
class EnrolledPerson:
    person_id: str
    name: str
    relationship: str
    consent: Consent
    embeddings: list[np.ndarray] = field(default_factory=list)


@dataclass(frozen=True)
class Identification:
    """Result of matching one embedding against the gallery.

    `person_id` is None for an unknown person. `score` and `margin` are reported
    even when the gate rejects, for the recognition log and for tuning.
    """

    person_id: str | None
    score: float
    margin: float
    best_candidate: str | None = None

    @property
    def known(self) -> bool:
        return self.person_id is not None


class FaceGallery:
    """Consent-based set of enrolled people with a confidence gate for strangers.

    A probe is named only if its score against the best person reaches
    `threshold` and beats the second-best person by `margin`. The score of a
    person is the mean of the cosine to the person's centroid and of the best
    cosine to one of the person's enrolment photos.
    """

    def __init__(self, *, threshold: float = DEFAULT_THRESHOLD, margin: float = DEFAULT_MARGIN) -> None:
        self.threshold = threshold
        self.margin = margin
        self._people: dict[str, EnrolledPerson] = {}

    # --- enrolment -------------------------------------------------------
    def enrol(
        self,
        person_id: str,
        name: str,
        relationship: str,
        embeddings: list[np.ndarray],
        *,
        consent_given_by: str,
        consent_note: str = "",
    ) -> EnrolledPerson:
        if not consent_given_by.strip():
            raise PermissionError("enrolment requires the consent of the person (consent_given_by)")
        if not embeddings:
            raise ValueError("at least one face embedding is required")
        person = EnrolledPerson(
            person_id=person_id,
            name=name,
            relationship=relationship,
            consent=Consent(
                given_by=consent_given_by.strip(),
                recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                note=consent_note,
            ),
            embeddings=[_unit(np.asarray(e, dtype=np.float32)) for e in embeddings],
        )
        self._people[person_id] = person
        return person

    def delete_person(self, person_id: str) -> bool:
        """Remove a person and every embedding of them. Returns False if not enrolled."""

        return self._people.pop(person_id, None) is not None

    def people(self) -> list[EnrolledPerson]:
        return list(self._people.values())

    def get(self, person_id: str) -> EnrolledPerson | None:
        return self._people.get(person_id)

    def __len__(self) -> int:
        return len(self._people)

    # --- identification --------------------------------------------------
    def scores(self, embedding: np.ndarray) -> dict[str, float]:
        probe = _unit(np.asarray(embedding, dtype=np.float32))
        return {person_id: person_score(probe, person.embeddings) for person_id, person in self._people.items()}

    def identify(self, embedding: np.ndarray) -> Identification:
        scores = self.scores(embedding)
        if not scores:
            return Identification(person_id=None, score=0.0, margin=0.0)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_id, best = ranked[0]
        margin = best - ranked[1][1] if len(ranked) > 1 else 1.0
        accepted = best >= self.threshold and margin >= self.margin
        return Identification(person_id=best_id if accepted else None, score=best, margin=margin, best_candidate=best_id)

    # --- serialisation ---------------------------------------------------
    def to_bytes(self) -> bytes:
        payload = {
            "threshold": self.threshold,
            "margin": self.margin,
            "people": [
                {
                    "person_id": p.person_id,
                    "name": p.name,
                    "relationship": p.relationship,
                    "consent": {"given_by": p.consent.given_by, "recorded_at": p.consent.recorded_at, "note": p.consent.note},
                    "embeddings": [base64.b64encode(e.astype("<f4").tobytes()).decode("ascii") for e in p.embeddings],
                }
                for p in self._people.values()
            ],
        }
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> FaceGallery:
        payload = json.loads(data.decode("utf-8"))
        gallery = cls(threshold=payload["threshold"], margin=payload["margin"])
        for item in payload["people"]:
            gallery._people[item["person_id"]] = EnrolledPerson(
                person_id=item["person_id"],
                name=item["name"],
                relationship=item["relationship"],
                consent=Consent(**item["consent"]),
                embeddings=[np.frombuffer(base64.b64decode(e), dtype="<f4").copy() for e in item["embeddings"]],
            )
        return gallery


def person_score(probe: np.ndarray, templates: list[np.ndarray]) -> float:
    """Score of a unit probe against one person's unit templates."""

    matrix = np.stack(templates)
    best = float((matrix @ probe).max())
    centroid = _unit(matrix.mean(axis=0))
    return 0.5 * best + 0.5 * float(centroid @ probe)


class EncryptedGalleryStore:
    """Gallery file encrypted with AES-256-GCM.

    The key comes from `MEMENTO_GALLERY_PASSPHRASE` (scrypt) when set, otherwise
    from a random key file created next to the gallery with mode 0600. Deleting
    the key file makes every stored embedding unreadable.
    """

    def __init__(self, path: str | Path, *, passphrase: str | None = None, key_path: str | Path | None = None) -> None:
        self.path = Path(path)
        self._passphrase = passphrase if passphrase is not None else os.getenv("MEMENTO_GALLERY_PASSPHRASE")
        self.key_path = Path(key_path) if key_path else self.path.with_suffix(".key")

    def save(self, gallery: FaceGallery) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        salt = os.urandom(16)
        nonce = os.urandom(12)
        ciphertext = AESGCM(self._key(salt, create=True)).encrypt(nonce, gallery.to_bytes(), _MAGIC)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as handle:
            handle.write(_MAGIC + salt + nonce + ciphertext)
        temporary.replace(self.path)

    def load(self) -> FaceGallery:
        """Load the gallery, or return an empty one when nothing was enrolled yet."""

        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not self.path.exists():
            return FaceGallery()
        blob = self.path.read_bytes()
        if not blob.startswith(_MAGIC):
            raise ValueError("not a Memento gallery file")
        body = blob[len(_MAGIC) :]
        salt, nonce, ciphertext = body[:16], body[16:28], body[28:]
        return FaceGallery.from_bytes(AESGCM(self._key(salt, create=False)).decrypt(nonce, ciphertext, _MAGIC))

    def _key(self, salt: bytes, *, create: bool) -> bytes:
        if self._passphrase:
            from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

            return Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(self._passphrase.encode("utf-8"))
        if not self.key_path.exists():
            if not create:
                raise FileNotFoundError(f"gallery key not found: {self.key_path}")
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            with open(os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(os.urandom(32))
        return self.key_path.read_bytes()


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector
