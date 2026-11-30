#!/usr/bin/env bash
# Rebuild everything in showcase/ from a clean clone.
#
# Requirements: uv, ffmpeg, espeak-ng, an Ollama server on localhost:11434
# (`docker compose up -d ollama`), internet on first run (model weights).
# No GPU needed.
#
# Steps: record the replay scenario through the recognition chain and four
# spoken questions (showcase/record.py), then render demo.mp4, demo.gif,
# poster.png and showcase.json from that run and from bench/results/*.json.
# The benchmark results themselves are rebuilt by the commands listed in the
# README; BENCH=1 reruns the two latency measurements first.
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0
LLM="${MEMENTO_LLM_MODEL:-qwen2.5:1.5b}"

for tool in uv ffmpeg; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done

uv sync --extra dev --extra vision --extra bridge --extra voice-fast
curl -fsS http://localhost:11434/api/pull -d "{\"name\": \"$LLM\"}" >/dev/null

if [[ "${BENCH:-0}" == "1" ]]; then
  uv run python bench/latency.py face --out bench/results/latency_face.json
  uv run python bench/latency.py voice --out bench/results/latency_voice.json
fi
uv run python showcase/record.py --llm "$LLM" --out showcase/run/run.json
uv run python showcase/render.py
echo "showcase rebuilt: $(ls showcase)"
