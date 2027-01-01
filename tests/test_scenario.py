"""The replay scenario behind the bridge: one whisper, two answers, a time for every stage."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("cryptography")
pytest.importorskip("websockets")

from memento.app import Memento  # noqa: E402
from memento.cli import main  # noqa: E402
from memento.demo.scenario import Question, Shot, run_scenario  # noqa: E402

SHOTS = (
    Shot(1.0, "living_room", None, "keys", "salon"),
    Shot(2.0, "living_room", "grandson", "keys", "le petit-fils entre"),
    Shot(4.5, "living_room", None, "keys", "il repart"),
    Shot(1.5, "living_room", "grandson", "keys", "il revient"),
)
QUESTIONS = (Question(3.3, "Qui c'était ?"), Question(5.4, "Où sont mes clés ?"))


class _Tone:
    def synthesize(self, text: str):
        return np.full(3200, 0.1, dtype=np.float32), 16_000


def test_relative_walks_in_then_two_questions_behind_the_bridge(tmp_path) -> None:
    assert main(["--home", str(tmp_path), "init", "--demo"]) == 0
    memento = Memento.open(tmp_path, generate=lambda messages: "Vos clés sont dans le salon.")
    heard = iter(q.text for q in QUESTIONS)
    burst = (np.random.default_rng(0).uniform(-0.4, 0.4, 12_800).astype(np.float32), 16_000)
    run = run_scenario(
        memento,
        transcribe=lambda samples, rate: next(heard),
        speech=_Tone(),
        question_clips=[burst, burst],
        shots=SHOTS,
        questions=QUESTIONS,
        fps=4.0,
        linger_seconds=1.5,
    )
    memento.close()

    assert run.whispers == ["C'est Hugo, ton petit-fils."]  # once, although he comes back
    whisper, who, keys = run.spoken
    assert whisper.kind == "whisper" and 0.5 < whisper.total < 2.0
    assert (who.question, who.text, who.abstained) == ("Qui c'était ?", "C'était Hugo Garnier, votre petit-fils.", False)
    assert (keys.question, keys.text) == ("Où sont mes clés ?", "Vos clés sont dans le salon.")
    for spoken in run.spoken:
        assert all(math.isfinite(v) and v >= 0 for v in spoken.stages.values()), spoken.stages
        assert abs(sum(spoken.stages.values()) - spoken.total) < 0.01
    # The end-of-speech gate waits 0.45 s; with instant models the rest is the bridge.
    assert 0.4 < who.stages["end of speech wait and bridge"] < 1.0 and who.total < 1.2
    assert run.summary()["frame_bridge_ms_median"] < 100
