"""Python API and CLI on the synthetic family: enrol, replay, ask, delete."""

from __future__ import annotations

from datetime import datetime

import pytest

pytest.importorskip("cv2")
pytest.importorskip("cryptography")

from memento.app import NOBODY_RECENT_TEXT, NOBODY_TEXT, UNKNOWN_PERSON_TEXT, Memento  # noqa: E402
from memento.cli import main  # noqa: E402
from memento.demo import scenes  # noqa: E402
from memento.device import replay_device  # noqa: E402
from memento.runner import EndOfSpeech, Runner  # noqa: E402

START = datetime(2026, 11, 30, 9, 0).timestamp()


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    path = tmp_path_factory.mktemp("memento-home")
    assert main(["--home", str(path), "init", "--demo"]) == 0
    return path


def _open(home, reply="ignored"):
    return Memento.open(home, generate=lambda messages: reply)


def test_replay_whispers_only_for_enrolled_people_and_answers_from_events(home) -> None:
    memento = _open(home, "Vos clés sont dans le salon.")
    frames = [frame for frame, _ in scenes.demo_frames()]
    device = replay_device(video=frames, fps=2.0, start_time=START)
    report = Runner(memento, device).run(sequential=True)
    assert report.frames == len(frames)
    assert [w.split(",")[0] for w in report.whispers] == ["C'est Hugo", "C'est Sylvie"]
    assert device.display.shown == report.whispers

    now = datetime(2026, 11, 30, 15, 0)
    seen = memento.ask("Qui ai-je vu ce matin ?", now=now)
    assert "Hugo Garnier, votre petit-fils" in seen.text and "Sylvie Garnier, votre fille" in seen.text
    assert memento.ask("Où sont mes clés ?", now=now).text == "Vos clés sont dans le salon."
    assert memento.ask("Qui ai-je vu hier ?", now=now).abstained
    assert memento.ask("Qui est-ce ?").text == "C'est Sylvie, ta fille."
    assert all(event["kind"] != "unknown_person_seen" for event in memento.recognition_log())
    last_frame = datetime.fromtimestamp(START + len(frames) / 2.0)
    # The stranger of the replay came after Hugo and before Sylvie: only enrolled people are ever named.
    assert memento.ask("Qui c'était ?", now=last_frame).text == "C'était Sylvie Garnier, votre fille."
    heard: list[str] = []
    assert memento.ask_stream("C'était qui ?", heard.append, now=last_frame).text == heard[0]
    late = memento.ask("Qui c'était ?", now=now)
    assert late.abstained and late.text == NOBODY_RECENT_TEXT
    memento.close()


def test_who_is_this_never_names_a_stranger(home) -> None:
    memento = _open(home)
    assert memento.ask("Qui est-ce ?").text == NOBODY_TEXT
    for index in range(6):
        memento.see(scenes.compose_frame("living_room", face="stranger_2", seed=index), START + 3600 + index / 2)
    answer = memento.ask("C'est qui ?")
    assert answer.text == UNKNOWN_PERSON_TEXT and answer.abstained
    memento.close()


def test_nothing_but_embeddings_is_stored_and_the_gallery_is_encrypted(home) -> None:
    names = sorted(p.name for p in home.iterdir())
    assert names == ["events.sqlite", "faces.bin", "faces.key", "scene.npz", "snapshot.json"]
    blob = (home / "faces.bin").read_bytes()
    assert b"Garnier" not in blob and b"grandson" not in blob
    assert (home / "faces.bin").stat().st_mode & 0o077 == 0


def test_delete_person_removes_embeddings_log_and_graph(home) -> None:
    assert main(["--home", str(home), "delete-person", "grandson"]) == 0
    memento = _open(home)
    assert "grandson" not in {p["person_id"] for p in memento.people()}
    assert all(event["subject_id"] != "grandson" for event in memento.recognition_log())
    assert all(p.person_id != "grandson" for p in memento.snapshot.people)
    for index in range(8):
        result = memento.see(scenes.compose_frame("kitchen", face="grandson", seed=index), START + 7200 + index / 2)
        assert not result.whispers
    assert memento.ask("Qui est-ce ?").text == UNKNOWN_PERSON_TEXT
    memento.close()
    assert main(["--home", str(home), "delete-person", "grandson"]) == 1


def test_enrolment_needs_consent(home) -> None:
    memento = _open(home)
    with pytest.raises(ValueError):
        memento.enrol_person("x", "X Y", "son ami", scenes.face_views("stranger_1", 3), consent_given_by=" ")
    memento.close()


def test_end_of_speech_cuts_one_utterance() -> None:
    import numpy as np

    from memento.device import AudioChunk

    rate = 16_000
    speech = 0.2 * np.sin(np.linspace(0, 2000, rate)).astype(np.float32)
    signal = np.concatenate([np.zeros(rate // 2, np.float32), speech, np.zeros(rate, np.float32)])
    chunks = [AudioChunk(signal[i : i + 480], rate, i / rate) for i in range(0, len(signal), 480)]
    utterances = list(EndOfSpeech().utterances(chunks))
    assert len(utterances) == 1
    assert 1.0 <= len(utterances[0][0]) / rate <= 1.6
