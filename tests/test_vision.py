"""Recognition chain: gallery gate, encrypted store, tracker, events, whisper, full replay."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("cryptography")

from memento.vision import (  # noqa: E402
    OBJECT,
    OBJECT_SEEN,
    PERSON_SEEN,
    PLACE,
    EncryptedGalleryStore,
    EventLog,
    FaceGallery,
    FaceTracker,
    ProactiveWhisperer,
    RecognitionChain,
    SceneGallery,
    events_to_episodes,
    time_of_day,
    whisper_text,
)
from memento.vision.faces import FaceDetection, FaceObservation  # noqa: E402


def _unit(seed: int, size: int = 128) -> np.ndarray:
    vector = np.random.default_rng(seed).normal(size=size).astype(np.float32)
    return vector / np.linalg.norm(vector)


def _near(vector: np.ndarray, seed: int, noise: float = 0.03) -> np.ndarray:
    out = vector + np.random.default_rng(seed).normal(scale=noise, size=vector.shape).astype(np.float32)
    return out / np.linalg.norm(out)


def _gallery() -> tuple[FaceGallery, np.ndarray, np.ndarray]:
    lucas, claire = _unit(1), _unit(2)
    gallery = FaceGallery()
    gallery.enrol("lucas", "Lucas Martin", "petit-fils", [_near(lucas, i) for i in range(4)], consent_given_by="Lucas Martin")
    gallery.enrol("claire", "Claire Martin", "fille", [_near(claire, 10 + i) for i in range(3)], consent_given_by="Claire Martin")
    return gallery, lucas, claire


def _observation(embedding: np.ndarray, box=(100.0, 100.0, 80.0, 80.0), quality: float = 0.8) -> FaceObservation:
    return FaceObservation(FaceDetection(box=box, score=0.9, raw=np.zeros(15, np.float32)), embedding, quality)


def test_gallery_names_enrolled_people_and_rejects_strangers() -> None:
    gallery, lucas, _ = _gallery()
    assert gallery.identify(_near(lucas, 50)).person_id == "lucas"
    stranger = gallery.identify(_unit(99))
    assert stranger.person_id is None and not stranger.known


def test_gallery_rejects_a_probe_between_two_people() -> None:
    lucas, claire = _unit(1), _unit(2)
    gallery = FaceGallery()
    gallery.enrol("lucas", "Lucas", "petit-fils", [lucas], consent_given_by="Lucas")
    gallery.enrol("claire", "Claire", "fille", [claire], consent_given_by="Claire")
    ambiguous = lucas + claire
    result = gallery.identify(ambiguous / np.linalg.norm(ambiguous))
    assert result.person_id is None
    assert result.margin < gallery.margin


def test_enrolment_requires_consent() -> None:
    with pytest.raises(PermissionError):
        FaceGallery().enrol("x", "X", "ami", [_unit(3)], consent_given_by="  ")


def test_delete_person_removes_every_embedding() -> None:
    gallery, lucas, _ = _gallery()
    assert gallery.delete_person("lucas") is True
    assert gallery.delete_person("lucas") is False
    assert gallery.identify(_near(lucas, 50)).person_id is None
    assert b"lucas" not in gallery.to_bytes()


def test_encrypted_store_round_trip_and_no_plaintext(tmp_path) -> None:
    gallery, lucas, _ = _gallery()
    store = EncryptedGalleryStore(tmp_path / "gallery.enc")
    store.save(gallery)
    blob = (tmp_path / "gallery.enc").read_bytes()
    assert b"Lucas" not in blob and b"petit-fils" not in blob
    assert gallery.people()[0].embeddings[0].tobytes()[:16] not in blob
    assert (tmp_path / "gallery.key").stat().st_mode & 0o077 == 0
    loaded = store.load()
    assert loaded.identify(_near(lucas, 50)).person_id == "lucas"
    assert loaded.get("lucas").consent.given_by == "Lucas Martin"


def test_encrypted_store_with_passphrase_rejects_wrong_key(tmp_path) -> None:
    from cryptography.exceptions import InvalidTag

    gallery, _, _ = _gallery()
    EncryptedGalleryStore(tmp_path / "g.enc", passphrase="correct horse").save(gallery)
    assert not (tmp_path / "g.key").exists()
    assert len(EncryptedGalleryStore(tmp_path / "g.enc", passphrase="correct horse").load()) == 2
    with pytest.raises(InvalidTag):
        EncryptedGalleryStore(tmp_path / "g.enc", passphrase="wrong").load()


def test_tracker_needs_several_frames_before_naming() -> None:
    gallery, lucas, _ = _gallery()
    tracker = FaceTracker(gallery, min_stable_frames=3)
    stable = []
    for frame in range(4):
        (track,) = tracker.update([_observation(_near(lucas, 100 + frame))], frame * 0.5)
        stable.append(tracker.is_stable(track))
    assert stable == [False, False, True, True]


def test_tracker_does_not_pass_a_name_to_a_different_face_at_the_same_place() -> None:
    gallery, lucas, _ = _gallery()
    tracker = FaceTracker(gallery)
    for frame in range(4):
        (track,) = tracker.update([_observation(_near(lucas, 100 + frame))], frame * 0.5)
    assert tracker.is_stable(track)
    stranger = _unit(77)
    for frame in range(4, 10):
        (other,) = tracker.update([_observation(_near(stranger, 200 + frame))], frame * 0.5)
        assert other.track_id != track.track_id
        assert not tracker.is_stable(other)
        assert other.identification.person_id is None


def test_tracker_ignores_low_quality_frames() -> None:
    gallery, lucas, _ = _gallery()
    tracker = FaceTracker(gallery, min_quality=0.5)
    (track,) = tracker.update([_observation(_near(lucas, 1), quality=0.1)], 0.0)
    assert track.identification.person_id is None and not track.observations


def test_whisper_once_then_cooldown_and_never_for_unknown() -> None:
    gallery, lucas, _ = _gallery()
    tracker = FaceTracker(gallery, min_stable_frames=2)
    whisperer = ProactiveWhisperer(min_frames=3, cooldown_seconds=60.0)
    said = []
    for frame in range(8):
        (track,) = tracker.update([_observation(_near(lucas, 100 + frame))], frame * 0.5)
        said.append(whisperer.consider(track, "Lucas Martin", "petit-fils", frame * 0.5))
    assert [s for s in said if s] == ["C'est Lucas, ton petit-fils."]
    (track,) = tracker.update([_observation(_near(lucas, 300))], 100.0)
    assert whisperer.consider(track, "Lucas Martin", "petit-fils", 100.0) is None
    stranger_tracker = FaceTracker(gallery, min_stable_frames=1)
    for frame in range(6):
        (track,) = stranger_tracker.update([_observation(_near(_unit(77), frame))], frame * 0.5)
        assert whisperer.consider(track, "?", "", frame * 0.5) is None


def test_whisper_text_gender_and_possessive() -> None:
    assert whisper_text("Lucas Martin", "son petit-fils") == "C'est Lucas, ton petit-fils."
    assert whisper_text("Sylvie Garnier", "sa fille") == "C'est Sylvie, ta fille."
    assert whisper_text("Fatou Diallo", "son aide à domicile") == "C'est Fatou, ton aide à domicile."


def test_event_log_merges_a_continuous_visit_and_answers_last_seen() -> None:
    log = EventLog()
    start = datetime(2026, 11, 30, 9, 40)
    _, created_first = log.record(PERSON_SEEN, "lucas", "Lucas", start, place_id="kitchen", place_label="la cuisine")
    _, created_again = log.record(PERSON_SEEN, "lucas", "Lucas", start + timedelta(minutes=5))
    _, created_later = log.record(PERSON_SEEN, "lucas", "Lucas", start + timedelta(hours=6))
    assert (created_first, created_again, created_later) == (True, False, True)
    log.record(OBJECT_SEEN, "keys", "vos clés", start, place_id="kitchen", place_label="la cuisine")
    log.record(OBJECT_SEEN, "keys", "vos clés", start + timedelta(minutes=3), place_id="living", place_label="le salon")
    assert log.last_seen(OBJECT_SEEN, "keys").place_label == "le salon"
    assert len(log.events(kind=PERSON_SEEN, since=start + timedelta(hours=1))) == 1
    assert log.delete_subject("lucas") == 2
    assert log.events(kind=PERSON_SEEN) == []


def test_events_become_dated_episodes_for_the_memory_graph() -> None:
    log = EventLog()
    start = datetime(2026, 11, 30, 9, 40)
    log.record(PERSON_SEEN, "lucas", "Lucas Martin", start, place_id="kitchen", place_label="la cuisine")
    log.record(OBJECT_SEEN, "keys", "vos clés", start, place_id="kitchen", place_label="la cuisine")
    log.record("unknown_person_seen", "unknown", "personne inconnue", start)
    episodes = events_to_episodes(log.events(), {"lucas": "son petit-fils"})
    assert len(episodes) == 2
    person = episodes[0]
    assert person.happened_on == "2026-11-30" and person.people_ids == ("lucas",) and person.place_id == "kitchen"
    assert "9h40 (matin)" in person.narrative and "votre petit-fils" in person.narrative and "la cuisine" in person.narrative
    assert "matin" in person.tags
    assert "Dernière position connue : la cuisine" in episodes[1].narrative


def test_time_of_day() -> None:
    assert [time_of_day(datetime(2026, 1, 1, h)) for h in (7, 13, 16, 20, 2)] == ["matin", "midi", "après-midi", "soir", "nuit"]


def test_scene_gallery_gate_and_persistence(tmp_path) -> None:
    kitchen, salon, keys = _unit(1, 64), _unit(2, 64), _unit(3, 64)
    gallery = SceneGallery()
    gallery.enrol("kitchen", "la cuisine", PLACE, np.stack([_near(kitchen, i) for i in range(3)]))
    gallery.enrol("salon", "le salon", PLACE, np.stack([_near(salon, i) for i in range(3)]))
    gallery.enrol("keys", "vos clés", OBJECT, np.stack([_near(keys, i) for i in range(3)]))
    assert gallery.match(_near(kitchen, 9), PLACE).item_id == "kitchen"
    assert gallery.match(_unit(50, 64), PLACE) is None
    assert [m.item_id for m in gallery.match_objects(np.stack([_unit(51, 64), _near(keys, 8)]))] == ["keys"]
    gallery.save(tmp_path / "scene.npz")
    assert SceneGallery.load(tmp_path / "scene.npz").match(_near(salon, 9), PLACE).label == "le salon"


@pytest.fixture(scope="module")
def models():
    """Real YuNet, SFace and MobileNetV2; skipped when the weights cannot be downloaded."""

    try:
        from memento.vision.faces import FaceEngine
        from memento.vision.scene import SceneEmbedder

        return FaceEngine(), SceneEmbedder()
    except Exception as error:  # network or OpenCV build without the face module
        pytest.skip(f"vision models unavailable: {error}")


def test_replay_scenario_names_relatives_never_the_stranger_and_logs_events(models) -> None:
    from memento.demo import scenes
    from memento.demo.fictional import build_fictional_snapshot
    from memento.demo.recognition import enrol_demo_family, enrol_demo_scene

    engine, embedder = models
    snapshot = build_fictional_snapshot()
    gallery = enrol_demo_family(engine, snapshot)
    chain = RecognitionChain(gallery, engine=engine, scene_gallery=enrol_demo_scene(embedder), scene_embedder=embedder, scene_every=2)
    start = scenes.DEMO_START.timestamp()
    named_during_stranger, whispers = set(), []
    for index, (frame, caption) in enumerate(scenes.demo_frames()):
        result = chain.process(frame, start + index / 2)
        whispers.extend(result.whispers)
        if "non enrôlée" in caption:
            named_during_stranger.update(face.name for face in result.faces)
    assert named_during_stranger == {None}
    assert whispers == ["C'est Hugo, ton petit-fils.", "C'est Sylvie, ta fille."]
    seen = {(e.kind, e.subject_id, e.place_id) for e in chain.event_log.events()}
    assert ("person_seen", "grandson", "kitchen") in seen
    assert ("person_seen", "daughter", "living_room") in seen
    assert chain.event_log.last_seen(OBJECT_SEEN, "keys").place_id == "living_room"
    assert chain.event_log.last_seen(OBJECT_SEEN, "pill_box").place_id == "kitchen"
    for name in ("stranger_1", "stranger_2", "stranger_3"):
        assert gallery.identify(engine.observe(scenes.load_face(name)).embedding).person_id is None
    assert chain.delete_person("grandson") is True
    assert chain.event_log.events(subject_id="grandson") == []
