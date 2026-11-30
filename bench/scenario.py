"""End-to-end replay scenario behind the bridge, with the latency budget of every stage.

    python bench/scenario.py --out bench/results/scenario.json

A relative walks in, Memento whispers the name once; the patient asks "Qui c'était ?", "Qui est-ce ?"
in front of a person who is not enrolled, "Où sont mes clés ?" and a question memory cannot answer.
Frames (2 fps, JPEG) and microphone audio go through the WebSocket bridge from a device process that
only forwards them, as a glasses adapter would; the speaker audio comes back the same way. The clock of
each answer starts at the last voiced microphone sample and stops at the first speaker samples received
by the device. The questions are spoken by a synthetic voice (Piper when installed, else Kokoro).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("bench/results/scenario.json"))
    parser.add_argument("--tts", default="kokoro", choices=("kokoro", "piper"))
    parser.add_argument("--stt-model", default="small")
    parser.add_argument("--llm", default="qwen2.5:1.5b")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    from memento.app import Memento, ollama_generate, ollama_generate_stream
    from memento.audio.fast import FastTranscriber, open_speech
    from memento.cli import main as cli
    from memento.demo.scenario import QUESTIONS, run_scenario

    speech = open_speech(args.tts)
    try:
        patient_voice = open_speech("piper")
    except Exception:  # the optional GPL voice is not installed
        patient_voice = speech
    clips = [patient_voice.synthesize(question.text) for question in QUESTIONS]
    transcriber = FastTranscriber(args.stt_model)
    transcriber.transcribe(*clips[0])
    speech.synthesize("Bonjour.")

    runs = []
    for repeat in range(args.repeats):
        home = tempfile.mkdtemp()
        cli(["--home", home, "init", "--demo"])
        memento = Memento.open(home, generate=ollama_generate(args.llm), generate_stream=ollama_generate_stream(args.llm))
        memento.ask("Bonjour")  # loads the model and the embedder
        run = run_scenario(
            memento,
            transcribe=transcriber.transcribe,
            speech=speech,
            question_clips=clips,
            on_event=lambda at, kind, text: print(f"  {at:6.2f} s  {kind:<6} {text}", flush=True) if kind in ("heard", "say") else None,
        )
        memento.close()
        runs.append(run.summary())
        print(f"run {repeat + 1}: whispers {run.whispers}, first audio {runs[-1]['answer_first_audio_seconds']}", flush=True)

    stages: dict[str, dict[str, list[float]]] = {}
    for run in runs:
        for spoken in run["spoken"]:
            key = spoken["question"] or "whisper"
            for stage, seconds in {**spoken["stages_seconds"], "total": spoken["total_seconds"]}.items():
                stages.setdefault(key, {}).setdefault(stage, []).append(seconds)
    result = {
        "tts": args.tts,
        "stt": f"faster-whisper {args.stt_model} int8",
        "llm": args.llm,
        "repeats": args.repeats,
        "whispers_per_run": [run["whispers"] for run in runs],
        "budget_seconds_median": {key: {stage: round(statistics.median(values), 3) for stage, values in table.items()} for key, table in stages.items()},
        "answer_first_audio_seconds_median": round(statistics.median(s for run in runs for s in run["answer_first_audio_seconds"]), 3),
        "answer_first_audio_seconds_max": round(max(s for run in runs for s in run["answer_first_audio_seconds"]), 3),
        "frame_bridge_ms_median": statistics.median(run["frame_bridge_ms_median"] for run in runs),
        "frame_chain_ms_median": statistics.median(run["frame_chain_ms_median"] for run in runs),
        "uplink_kbit_s": statistics.median(run["uplink_kbit_s"] for run in runs),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
