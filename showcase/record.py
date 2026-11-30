"""Record the showcase run: the replay scenario through the recognition chain, then spoken questions.

Nothing here is staged: frames go through `Memento.see`, questions are synthesized, transcribed by
faster-whisper, answered by the grounded path on the local LLM and spoken by the fast TTS. Only
detections, events, texts and timings are written; frames are regenerated from the seeded demo scenes.

    uv run python showcase/record.py --out showcase/run/run.json
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile
from time import perf_counter
import wave

import numpy as np

QUESTIONS = (
    "Qui ai-je vu ce matin ?",
    "Où se trouvent mes clés ?",
    "Comment s'appelle mon petit-fils ?",
    "Quel est le numéro de téléphone de mon médecin ?",
)
MORNING = datetime(2026, 11, 30, 9, 0)
ASKED_AT = datetime(2026, 11, 30, 15, 0)


def _wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def record(out: Path, *, llm: str, stt_model: str, voice: str) -> None:
    from memento.app import Memento, ollama_generate
    from memento.audio.fast import FastTranscriber, open_speech, split_sentences
    from memento.cli import main as cli
    from memento.demo import scenes

    home = tempfile.mkdtemp()
    cli(["--home", home, "init", "--demo"])
    memento = Memento.open(home, generate=ollama_generate(llm))
    frames = []
    for index, (frame, caption) in enumerate(scenes.demo_frames()):
        result = memento.see(frame, MORNING.timestamp() + index / 2)
        frames.append(
            {
                "caption": caption,
                "faces": [{"box": [round(v, 1) for v in f.box], "name": f.name, "stable": f.stable, "score": round(f.score, 3)} for f in result.faces],
                "place": result.place.label if result.place else None,
                "objects": [o.label for o in result.objects],
                "whispers": result.whispers,
                "events": [{"kind": e.kind, "label": e.label} for e in result.new_events],
                "ms": round(sum(result.timings_ms.values()), 1),
            }
        )

    transcriber = FastTranscriber(stt_model)
    speech = open_speech(voice)
    spoken = [speech.synthesize(text) for text in QUESTIONS]
    transcriber.transcribe(*spoken[0])
    memento.ask("Bonjour", now=ASKED_AT)
    out.parent.mkdir(parents=True, exist_ok=True)
    turns = []
    for index, (text, (samples, rate)) in enumerate(zip(QUESTIONS, spoken, strict=True), start=1):
        start = perf_counter()
        heard = transcriber.transcribe(samples, rate)
        stt = perf_counter() - start
        answer = memento.ask(heard, now=ASKED_AT)
        answered = perf_counter() - start - stt
        pieces, first = [], None
        for sentence in split_sentences(answer.text):
            pieces.append(speech.synthesize(sentence))
            first = first if first is not None else perf_counter() - start
        total = perf_counter() - start
        _wav(out.parent / f"q{index}_question.wav", samples, rate)
        _wav(out.parent / f"q{index}_answer.wav", np.concatenate([p[0] for p in pieces]), pieces[0][1])
        turns.append(
            {
                "question": text,
                "heard": heard,
                "answer": answer.text,
                "abstained": answer.abstained,
                "reason": answer.reason,
                "facts": [f.text for f in answer.facts[:3]],
                "stt": round(stt, 3),
                "answer_stage": round(answered, 3),
                "tts": round(total - stt - answered, 3),
                "first_audio": round(first, 3),
                "round_trip": round(total, 3),
            }
        )
        print(f"{total:.2f} s | {heard} -> {answer.text}", flush=True)
    log = memento.recognition_log()
    memento.close()
    out.write_text(
        json.dumps(
            {"llm": llm, "stt": f"faster-whisper {stt_model}", "tts": voice, "morning": MORNING.isoformat(), "asked_at": ASKED_AT.isoformat(), "frames": frames, "turns": turns, "log": [{"kind": e["kind"], "label": e["label"]} for e in log]},
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("showcase/run/run.json"))
    parser.add_argument("--llm", default="qwen2.5:1.5b")
    parser.add_argument("--stt-model", default="small")
    parser.add_argument("--voice", default="kokoro")
    args = parser.parse_args()
    record(args.out, llm=args.llm, stt_model=args.stt_model, voice=args.voice)
