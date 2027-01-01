"""CPU latency of the voice round trip and of the face pipeline, with a MOS proxy for each TTS voice.

    python bench/latency.py voice --out bench/results/latency_voice.json
    python bench/latency.py face  --out bench/results/latency_face.json

Voice: each question is first rendered to a WAV with a synthetic voice (not timed), then timed through
speech to text (faster-whisper), grounded answer (Ollama) and speech. The streamed path (default) hands the first clause to the
voice while the model writes the rest; the blocking path waits for the checked answer. Both are timed.
`first_audio` runs from the end of the question to the first playable samples; `round_trip` ends when the
last sentence is synthesized. End-of-speech detection waits 0.45 s of silence before this clock starts;
that constant is reported separately. MOS proxy: UTMOS22 strong (SpeechMOS, MIT).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from time import perf_counter

import numpy as np

SEED = 7
QUESTIONS = (
    "Qui vient déjeuner dimanche ?",
    "Comment s'appelle mon petit-fils ?",
    "Qu'est-ce qu'on a fait pour mon anniversaire ?",
    "Qui ai-je vu ce matin ?",
    "Où sont mes clés ?",
    "Où est mon pilulier ?",
    "Qui est ma voisine ?",
    "Où est-ce que j'habite ?",
    "Qui est mon aide à domicile ?",
    "Où est mon parapluie ?",
    "Qui ai-je vu hier soir ?",
    "Comment s'appelle ma fille ?",
)


def _stats(values: list[float]) -> dict:
    rng = np.random.default_rng(SEED)
    medians = [float(np.median(rng.choice(values, len(values)))) for _ in range(1000)]
    return {
        "median": round(statistics.median(values), 3),
        "ci95": [round(float(np.percentile(medians, 2.5)), 3), round(float(np.percentile(medians, 97.5)), 3)],
        "p90": round(float(np.percentile(values, 90)), 3),
        "n": len(values),
    }


def _machine() -> str:
    model = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), platform.processor())
    return f"{model}, {os.cpu_count()} vCPU, no GPU"


def _mos(clips_by_voice: dict[str, list[tuple[np.ndarray, int]]]) -> dict:
    import torch

    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True, skip_validation=True)
    out = {}
    for voice_name, clips in clips_by_voice.items():
        scores = []
        for samples, rate in clips:
            with torch.no_grad():
                scores.append(float(predictor(torch.from_numpy(samples).float().unsqueeze(0), rate)))
        out[voice_name] = _stats(scores)
    return out


def _demo_home() -> str:
    """Fictitious family, synthetic portraits, and the replay scenario played this morning at 9:00."""

    from memento.app import Memento
    from memento.cli import main as cli
    from memento.demo import scenes

    home = tempfile.mkdtemp()
    cli(["--home", home, "init", "--demo"])
    memento = Memento.open(home)
    start = datetime(2026, 11, 30, 9, 0).timestamp()
    for index, (frame, _) in enumerate(scenes.demo_frames()):
        memento.see(frame, start + index / 2)
    memento.close()
    return home


def voice(out: Path, *, stt_model: str, repeats: int, voices: list[str], llm: str) -> None:
    from memento.app import Memento, ollama_generate, ollama_generate_stream
    from memento.audio.fast import FastTranscriber, open_speech, split_sentences

    memento = Memento.open(_demo_home(), generate=ollama_generate(llm), generate_stream=ollama_generate_stream(llm))
    transcriber = FastTranscriber(stt_model)
    speeches = {name: open_speech(name) for name in voices}
    question_voice = speeches.get("piper") or next(iter(speeches.values()))
    questions = [question_voice.synthesize(text) for text in QUESTIONS]
    now = datetime(2026, 11, 30, 15, 0)
    transcriber.transcribe(*questions[0])  # warm-up
    memento.ask("Bonjour", now=now)
    for speech in speeches.values():
        speech.synthesize("Bonjour.")

    rows, clips = [], {name: [] for name in voices}
    for repeat in range(repeats):
        for text, (samples, rate) in zip(QUESTIONS, questions, strict=True):
            started = perf_counter()
            heard = transcriber.transcribe(samples, rate)
            stt = perf_counter() - started
            answer = memento.ask(heard, now=now)
            answer_stage = perf_counter() - started - stt
            row = {
                "question": text,
                "heard": heard,
                "answer": answer.text,
                "abstained": answer.abstained,
                "question_seconds": len(samples) / rate,
                "stt": stt,
                "answer_stage": answer_stage,
            }
            for name, speech in speeches.items():
                # Blocking path: the whole answer is checked, then spoken sentence by sentence.
                first, total = None, 0.0
                for sentence in split_sentences(answer.text):
                    tick = perf_counter()
                    speech.synthesize(sentence)
                    total += perf_counter() - tick
                    first = first if first is not None else total
                row[name] = {"blocking_first_audio": stt + answer_stage + first, "blocking_round_trip": stt + answer_stage + total}
                # Streamed path (the default): the first clause is synthesized while the model writes the rest.
                marks, spent, audio = [], 0.0, 0.0
                begin = [0.0]

                def speak(clause, speech=speech, name=name, marks=marks, repeat=repeat, begin=begin):
                    nonlocal spent, audio
                    tick = perf_counter()
                    pcm, pcm_rate = speech.synthesize(clause)
                    spent += perf_counter() - tick
                    audio += len(pcm) / pcm_rate
                    marks.append(perf_counter() - begin[0])
                    if repeat == 0:
                        clips[name].append((pcm, pcm_rate))

                begin[0] = perf_counter()
                streamed = memento.ask_stream(heard, speak, now=now)
                row[name].update({
                    "tts_total": spent,
                    "audio_seconds": audio,
                    "clauses": len(marks),
                    "retracted": streamed.reason.startswith("retracted:"),
                    "same_answer": streamed.text == answer.text,
                    "first_audio": stt + marks[0],
                    "round_trip": stt + marks[-1],
                })
            rows.append(row)
            print(f"{stt:.2f} {answer_stage:.2f} " + " ".join(f"{n}={row[n]['round_trip']:.2f}" for n in voices) + f" | {heard} -> {answer.text}", flush=True)

    partial_rows = []
    for text, (samples, rate) in list(zip(QUESTIONS, questions, strict=True))[:4]:
        pieces = [samples[i : i + rate // 2] for i in range(0, len(samples), rate // 2)]
        tick = perf_counter()
        updates = list(transcriber.stream(pieces, rate, every_seconds=1.0))
        partial_rows.append({"question": text, "partials": [u[0] for u in updates[:-1]], "final": updates[-1][0], "decode_seconds_total": round(perf_counter() - tick, 3), "audio_seconds": round(len(samples) / rate, 2)})

    result = {
        "machine": _machine(),
        "stt": f"faster-whisper {stt_model} int8",
        "llm": llm,
        "questions": len(QUESTIONS),
        "repeats": repeats,
        "end_of_speech_silence_seconds": 0.45,
        "stt_seconds": _stats([r["stt"] for r in rows]),
        "answer_seconds": _stats([r["answer_stage"] for r in rows]),
        "voices": {
            name: {
                "blocking_first_audio_seconds": _stats([r[name]["blocking_first_audio"] for r in rows]),
                "blocking_round_trip_seconds": _stats([r[name]["blocking_round_trip"] for r in rows]),
                "first_audio_under_1_5_s": round(sum(r[name]["first_audio"] < 1.5 for r in rows) / len(rows), 3),
                "retracted": sum(r[name]["retracted"] for r in rows),
                "same_answer_as_blocking": sum(r[name]["same_answer"] for r in rows),
                "first_audio_seconds": _stats([r[name]["first_audio"] for r in rows]),
                "round_trip_seconds": _stats([r[name]["round_trip"] for r in rows]),
                "real_time_factor": round(sum(r[name]["tts_total"] for r in rows) / sum(r[name]["audio_seconds"] for r in rows), 3),
            }
            for name in voices
        },
        "streaming_stt": partial_rows,
        "rows": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in voices} for r in rows[: len(QUESTIONS)]],
    }
    try:
        result["utmos22_strong"] = _mos(clips)
    except Exception as error:  # the proxy needs network on first use
        result["utmos22_strong"] = {"error": str(error)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "streaming_stt")}, ensure_ascii=False, indent=1))


def face(out: Path, *, repeats: int) -> None:
    from memento.app import Memento
    from memento.demo import scenes

    memento = Memento.open(_demo_home())
    frames = [frame for frame, _ in scenes.demo_frames()]
    total, faces, scene = [], [], []
    start = datetime(2026, 11, 30, 10, 0).timestamp()
    for repeat in range(repeats + 1):
        for index, frame in enumerate(frames):
            tick = perf_counter()
            result = memento.see(frame, start + repeat * 3600 + index / 2)
            if repeat:  # first pass is warm-up
                total.append((perf_counter() - tick) * 1000)
                faces.append(result.timings_ms["faces"])
                if result.timings_ms["scene"] > 1.0:
                    scene.append(result.timings_ms["scene"])
    result = {
        "machine": _machine(),
        "frames": len(total),
        "frame_size": list(frames[0].shape[:2][::-1]),
        "ms_per_frame": _stats(total),
        "faces_ms": _stats(faces),
        "scene_ms_when_run": _stats(scene),
        "scene_every_frames": memento.chain.scene_every,
        "cpu_share_at_2_fps": round(float(np.mean(total)) / 500.0, 3),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("voice")
    v.add_argument("--out", type=Path, default=Path("bench/results/latency_voice.json"))
    v.add_argument("--stt-model", default="small")
    v.add_argument("--repeats", type=int, default=3)
    v.add_argument("--voices", nargs="+", default=["kokoro", "piper"])
    v.add_argument("--llm", default="qwen2.5:1.5b")
    f = sub.add_parser("face")
    f.add_argument("--out", type=Path, default=Path("bench/results/latency_face.json"))
    f.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.command == "voice":
        voice(args.out, stt_model=args.stt_model, repeats=args.repeats, voices=args.voices, llm=args.llm)
    else:
        face(args.out, repeats=args.repeats)


if __name__ == "__main__":
    sys.exit(main())
