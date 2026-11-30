"""Memory QA benchmark: Memento against references, same local LLM, same documents.

    python bench/memory_qa/run.py answer --system memento --split dev
    python bench/memory_qa/run.py report --split heldout

Answers are cached under ~/.cache/memento/bench/qa (never in the repository).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import dataset  # noqa: E402
import scoring  # noqa: E402

SEED = 20261130
MODEL = os.environ.get("MEMENTO_BENCH_LLM", "qwen2.5:1.5b")
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
CACHE = Path(os.environ.get("MEMENTO_BENCH_CACHE", Path.home() / ".cache/memento/bench")) / "qa"

REFERENCE_SYSTEM_PROMPT = (
    "Tu es un assistant de mémoire pour une personne atteinte de troubles de la mémoire. "
    "Réponds en français, en une phrase courte, uniquement à partir de la mémoire fournie. "
    "Si la mémoire ne contient pas la réponse, réponds exactement : Je ne sais pas."
)


def chat(messages: list[dict], *, max_tokens: int = 96) -> str:
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0, "seed": SEED, "num_predict": max_tokens, "num_ctx": 8192},
    }
    request = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())["message"]["content"].strip()


class OllamaBackend:
    """ConversationModelBackend over the same Ollama call as the references."""

    def generate(self, *, messages, model_name, temperature):
        from memento.conversation import ConversationGeneration

        text = chat([{"role": m.role, "content": m.content} for m in messages])
        return ConversationGeneration(text=text, model_name=MODEL, finish_reason="stop")


_EMBED_MODEL = None


def embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        _EMBED_MODEL = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _EMBED_MODEL


def documents(case) -> list[str]:
    from memento.memory.semantic import MemoryDocumentProjector

    return [d.text for d in MemoryDocumentProjector().project(case.snapshot)]


def today_line(case) -> str:
    from memento.vision.events import french_date, french_time

    return f"Nous sommes le {dataset._WEEKDAYS[case.now.weekday()]} {french_date(case.now)}, il est {french_time(case.now)}."


class FullContext:
    """Every memory document in the prompt."""

    name = "full_context"

    def prepare(self, case) -> None:
        self._context = "\n".join(f"- {text}" for text in documents(case))
        self._today = today_line(case)

    def answer(self, case, question: str) -> str:
        return chat([
            {"role": "system", "content": REFERENCE_SYSTEM_PROMPT},
            {"role": "user", "content": f"{self._today}\n\nMémoire :\n{self._context}\n\nQuestion : {question}"},
        ])


class VectorRAG:
    """Plain dense retrieval (MiniLM, top 5) over the same documents."""

    name = "vector_rag"
    top_k = 5

    def prepare(self, case) -> None:
        import numpy as np

        self._texts = documents(case)
        self._matrix = np.array(embed_model().get_text_embedding_batch(self._texts))
        self._today = today_line(case)

    def answer(self, case, question: str) -> str:
        import numpy as np

        scores = self._matrix @ np.array(embed_model().get_query_embedding(question))
        context = "\n".join(f"- {self._texts[i]}" for i in np.argsort(-scores)[: self.top_k])
        return chat([
            {"role": "system", "content": REFERENCE_SYSTEM_PROMPT},
            {"role": "user", "content": f"{self._today}\n\nMémoire :\n{context}\n\nQuestion : {question}"},
        ])


class MementoV1:
    """Round 1 orchestrator, unchanged (graph recall, top 3, lexical guard)."""

    name = "memento_v1"

    def prepare(self, case) -> None:
        from memento.conversation import ConversationConfig, ConversationOrchestrator
        from memento.memory import MemorySyncEngine
        from memento.memory.semantic import LlamaIndexSemanticIndex

        engine = MemorySyncEngine(semantic_index=LlamaIndexSemanticIndex(llama_embed_model=embed_model()))
        engine.sync_snapshot(case.snapshot)
        self._orchestrator = ConversationOrchestrator(
            memory_engine=engine, backend=OllamaBackend(), config=ConversationConfig(model_name=MODEL, temperature=0.0)
        )

    def answer(self, case, question: str) -> str:
        return self._orchestrator.respond(case.snapshot.patient.patient_id, question, reference_datetime=case.now).answer


class Memento:
    """Current Memento answer path (`memento.conversation.GroundedAnswerer`)."""

    name = "memento"

    def prepare(self, case) -> None:
        from memento.conversation.grounded import GroundedAnswerer, GroundedConfig

        overrides = json.loads(os.environ.get("MEMENTO_GROUNDED_CONFIG", "{}"))
        self._answerer = GroundedAnswerer(
            case.snapshot, generate=lambda messages: chat(messages), embed_model=embed_model(), config=GroundedConfig(**overrides)
        )

    def answer(self, case, question: str) -> str:
        result = self._answerer.answer(question, now=case.now)
        self.last_reason = f"{result.reason} | raw={result.raw!r}" if result.abstained else ""
        return result.text


def systems() -> dict[str, type]:
    table = {cls.name: cls for cls in (Memento, MementoV1, VectorRAG, FullContext)}
    try:
        from references import EXTRA_SYSTEMS

        table.update(EXTRA_SYSTEMS)
    except ImportError:
        pass
    return table


def answers_path(system: str, split: str, tag: str = "") -> Path:
    suffix = f"_{tag}" if tag else ""
    return CACHE / f"{system}{suffix}_{split}_{MODEL.replace(':', '-')}.jsonl"


def run_answers(system_name: str, split: str, *, tag: str = "", limit: int | None = None) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = answers_path(system_name, split, tag)
    done = {json.loads(line)["question_id"] for line in path.read_text().splitlines()} if path.exists() else set()
    system = systems()[system_name]()
    cases = dataset.build_dataset()[split][:limit]
    with path.open("a", encoding="utf-8") as handle:
        for case in cases:
            todo = [q for q in case.questions if q.question_id not in done]
            if not todo:
                continue
            started = time.perf_counter()
            system.prepare(case)
            prepare_seconds = time.perf_counter() - started
            for question in todo:
                started = time.perf_counter()
                try:
                    answer = system.answer(case, question.text)
                except Exception as error:  # a reference that crashes gives no answer
                    answer = f"[erreur: {type(error).__name__}: {error}]"
                seconds = time.perf_counter() - started
                row = {
                    "question_id": question.question_id,
                    "category": question.category,
                    "question": question.text,
                    "gold": question.gold,
                    "answerable": question.answerable,
                    "answer": answer,
                    "reason": getattr(system, "last_reason", ""),
                    "seconds": round(seconds, 3),
                    "prepare_seconds": round(prepare_seconds, 3),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            print(f"{system_name} {case.snapshot.patient.patient_id}: {len(todo)} questions", flush=True)


def load_rows(system: str, split: str, tag: str = "") -> list[dict]:
    path = answers_path(system, split, tag)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    current = {q.question_id: q for case in dataset.build_dataset()[split] for q in case.questions}
    for row in rows:
        row["gold"] = current[row["question_id"]].gold  # grade against the current gold, not the cached copy
        row["grade"] = "unsupported" if row["answer"].startswith("[erreur") else scoring.grade(row["answer"], row["gold"], row["answerable"])
    return rows


def report(split: str, *, names: list[str] | None = None, out: Path | None = None) -> dict:
    result = {"split": split, "model": MODEL, "seed": SEED, "systems": {}}
    rows_by_system = {}
    for name in names or list(systems()):
        rows = load_rows(*name.split("@")[:1], split, *name.split("@")[1:])
        if not rows:
            continue
        rows_by_system[name] = rows
        stats = scoring.bootstrap(rows, seed=SEED)
        seconds = sorted(r["seconds"] for r in rows)
        result["systems"][name] = {
            "n": len(rows),
            **{key: {"value": round(v, 4), "ci95": [round(lo, 4), round(hi, 4)]} for key, (v, lo, hi) in stats.items()},
            "median_seconds": seconds[len(seconds) // 2],
            "by_category": {
                category: round(sum(r["grade"] == "correct" for r in rows if r["category"] == category) / max(sum(r["category"] == category for r in rows), 1), 3)
                for category in sorted({r["category"] for r in rows})
            },
        }
    if "memento" in rows_by_system:
        result["memento_minus_reference"] = {}
        for name, rows in rows_by_system.items():
            if name == "memento":
                continue
            result["memento_minus_reference"][name] = {
                metric: [round(x, 4) for x in scoring.paired_difference(rows_by_system["memento"], rows, metric, seed=SEED)]
                for metric in ("accuracy", "unsupported_rate")
            }
    print(f"split={split} model={MODEL}")
    print(f"{'system':<16}{'n':>4}  {'accuracy':<22}{'unsupported':<22}{'abstain if absent':<22}{'wrong abstain':<15}{'s/q':>5}")
    for name, s in result["systems"].items():
        def cell(k: str, s: dict = s) -> str:
            return f"{s[k]['value']:.3f} [{s[k]['ci95'][0]:.3f}, {s[k]['ci95'][1]:.3f}]"

        print(f"{name:<16}{s['n']:>4}  {cell('accuracy'):<22}{cell('unsupported_rate'):<22}{cell('abstention_when_absent'):<22}{s['wrong_abstention']['value']:<15.3f}{s['median_seconds']:>5.1f}")
    for name, s in result["systems"].items():
        print(f"  {name}: {s['by_category']}")
    for name, diff in result.get("memento_minus_reference", {}).items():
        print(f"  memento - {name}: {diff}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("answer")
    a.add_argument("--system", required=True)
    a.add_argument("--split", default="dev", choices=("dev", "heldout"))
    a.add_argument("--tag", default="")
    a.add_argument("--limit", type=int)
    r = sub.add_parser("report")
    r.add_argument("--split", default="dev", choices=("dev", "heldout"))
    r.add_argument("--systems", nargs="*")
    r.add_argument("--out", type=Path)
    f = sub.add_parser("failures")
    f.add_argument("--system", required=True)
    f.add_argument("--split", default="dev")
    f.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.command == "answer":
        run_answers(args.system, args.split, tag=args.tag, limit=args.limit)
    elif args.command == "report":
        report(args.split, names=args.systems, out=args.out)
    else:
        for row in load_rows(args.system, args.split, args.tag):
            if row["grade"] != "correct":
                print(f"{row['grade']:<11} {row['category']:<12} {row['question']} | gold={row['gold']} | {row['answer'][:160]!r} {row.get('reason', '')[:200]}")


if __name__ == "__main__":
    main()
