"""Write showcase.json from the recorded run and the benchmark result files."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"
MACHINE = "Intel Xeon, 8 vCPU, 31 GB RAM, no GPU"


def _load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _pct(entry: dict) -> str:
    low, high = entry["ci95"]
    return f"{100 * entry['value']:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def results() -> list[dict]:
    rows = []
    qa = _load("memory_qa_heldout.json")
    if qa:
        setup = f"{qa['systems']['memento']['n']} held-out questions on fictitious patients, {qa['model']} via Ollama for every system, seed {qa['seed']}, 95% bootstrap CI, {MACHINE}"
        command = "uv run python bench/memory_qa/run.py report --split heldout"
        for name, label in (("memento", "Memento"), ("vector_rag", "vector RAG reference"), ("full_context", "full-context reference"), ("mem0", "Mem0 reference")):
            system = qa["systems"].get(name)
            if system:
                rows.append({"label": f"Held-out memory QA accuracy, {label}", "value": _pct(system["accuracy"]), "command": command, "setup": setup})
                rows.append({"label": f"Held-out unsupported-answer rate, {label}", "value": _pct(system["unsupported_rate"]), "command": command, "setup": setup})
    face = _load("face_openset.json")
    if face:
        protocol = face["protocol"]
        setup = f"LFW funneled, {protocol['heldout_identities']} held-out identities, {protocol['enrolled_per_trial']} enrolled people with {protocol['enrolment_photos']} photos, {protocol['trials']} trials, seed {face['seed']}, threshold fixed on dev, {MACHINE}"
        command = "uv run python bench/face_bench.py report --out bench/results/face_openset.json"
        for name, entry in face["pipelines"].items():
            clean = entry["heldout"]["clean"]
            if "false_identification_at_memento_tar" in clean:
                rate = clean["false_identification_at_memento_tar"]
                value = f"{100 * rate:.3f}%" if rate == rate else "does not reach Memento's TAR"
                rows.append({"label": f"Stranger named as a relative at Memento's TAR, {name}", "value": value, "command": command, "setup": setup})
        clean = face["pipelines"]["memento"]["heldout"]["clean"]
        rows.append({"label": "Memento TAR at FAR 1e-3, open-set, held-out", "value": f"{100 * clean['tar_at_far_1e-3']:.1f}%", "command": command, "setup": setup})
    voice = _load("latency_voice.json")
    if voice:
        setup = f"{voice['questions']} spoken questions x {voice['repeats']}, {voice['stt']}, {voice['llm']}, {MACHINE}"
        command = "uv run python bench/latency.py voice"
        for name, entry in voice["voices"].items():
            rows.append({"label": f"Median voice round trip on CPU, {name}", "value": f"{entry['round_trip_seconds']['median']:.2f} s", "command": command, "setup": setup})
            rows.append({"label": f"Median time to first audio on CPU, {name}", "value": f"{entry['first_audio_seconds']['median']:.2f} s", "command": command, "setup": setup})
            mos = voice.get("utmos22_strong", {}).get(name)
            if mos:
                rows.append({"label": f"UTMOS22 MOS proxy, {name}", "value": f"{mos['median']:.2f}", "command": command, "setup": setup})
    latency = _load("latency_face.json")
    if latency:
        rows.append({"label": "Recognition chain per frame on CPU (median)", "value": f"{latency['ms_per_frame']['median']:.0f} ms", "command": "uv run python bench/latency.py face", "setup": f"{latency['frames']} synthetic 640x480 frames, faces every frame, scene every {latency['scene_every_frames']} frames, {MACHINE}"})
    return rows


def write_showcase_json(path: Path, run: dict, *, role: str) -> None:
    payload = {
        "slug": "memento",
        "title": "Memento",
        "tagline": "A local voice memory assistant for people with Alzheimer's disease that recognises consenting relatives and answers from a personal memory graph.",
        "problem": "People with Alzheimer's disease ask the same orienting questions many times a day: who is this, who came this morning, where are my keys. Generic assistants do not know their family, and a confident wrong answer or a stranger named as a relative harms the patient.",
        "approach": "A CPU recognition chain (YuNet, SFace, MobileNetV2) turns enrolled relatives, rooms and objects into timestamped events in the patient's memory graph; non-enrolled people stay unknown. A spoken question is transcribed by faster-whisper, answered from retrieved facts by a small local LLM behind grounding guards that abstain when the memory lacks the fact, and spoken by a fast local TTS. A device layer (webcam, replay, WebSocket bridge) keeps the glasses SDK open.",
        "stack": ["Python", "OpenCV YuNet + SFace", "Neo4j", "ChromaDB", "LlamaIndex", "Ollama", "Qwen2.5", "faster-whisper", "Kokoro", "WebSocket", "Docker Compose", "pytest"],
        "demo": {
            "gif": "showcase/demo.gif",
            "mp4": "showcase/demo.mp4",
            "poster": "showcase/poster.png",
            "kind": "replay",
            "caption": f"Replay of a synthetic first-person scenario: enrolled relatives are named once, a non-enrolled person stays unknown, then {len(run['turns'])} spoken questions are answered from the recorded events. Rendered from the run recorded by showcase/make_showcase.sh; synthetic faces, fictitious family.",
        },
        "reproduce": [
            "docker compose up -d ollama && docker compose exec ollama ollama pull qwen2.5:1.5b",
            "uv sync --extra dev --extra vision --extra bridge --extra voice-fast",
            "bash showcase/make_showcase.sh",
        ],
        "results": results(),
        "limits": LIMITS,
        "role": role,
        "repo": "https://github.com/Wassbdr/memento",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


LIMITS = [
    "Median time to first audio on CPU meets the 1.5 s target with the optional Piper voice (GPL-3.0 runtime) and misses it with the default Kokoro voice; the local LLM answer stage is the largest part. The 3 s round-trip target is met with both.",
    "InsightFace buffalo_l (non-commercial weights, benchmark reference only, not shipped) has a lower stranger false identification than Memento at equal TAR. Memento is the lowest among the permissively licensed pipelines measured.",
    "In low light Memento's TAR at FAR 1e-3 drops to 77%; glasses conditions are simulated on LFW stills, not recorded on glasses.",
    "Memory QA is measured on a fictitious French set (140 dev and 140 held-out questions) with qwen2.5:1.5b; LongMemEval, LoCoMo, Graphiti/Zep and Letta were not run. Mem0 is run in its raw mode because its extraction returned nothing with this LLM.",
    "Spoken questions in the demo and the latency benchmark are synthesized; Whisper small mishears some short French questions (\"ai-je\" heard as \"est-je\").",
    "No smart-glasses SDK is integrated; the bridge is exercised by tests and replay only. No clinical evaluation and no real patient data.",
]
