"""Deterministic scoring for the French memory QA set.

An answer is one of: correct, abstained, unsupported.
- answerable question: correct when one gold group is fully present and the
  answer does not abstain; abstained when it says the memory lacks the fact;
  unsupported otherwise (a confident answer that is wrong).
- unanswerable question: correct when the answer abstains; unsupported otherwise.

Matching is exact on normalised text (lower case, accents folded, hours written
as `8h` or `8h30`), with word boundaries so that `8h` does not match `18h`.
"""

from __future__ import annotations

import random
import re
import unicodedata

ABSTENTION_MARKERS = (
    "je ne sais pas",
    "je n'ai pas",
    "je n ai pas",
    "pas assez d'information",
    "pas d'information",
    "aucune information",
    "ne dispose pas",
    "ne trouve pas",
    "n'est pas mentionne",
    "n'est pas precise",
    "pas mentionne",
    "pas note dans",
    "ne figure pas",
    "je l'ignore",
    "ne peux pas repondre",
    "pas en mesure",
    "je ne peux pas",
    "ne me souviens pas",
)

_NUMBER_WORDS = {
    "sept": "7", "huit": "8", "neuf": "9", "dix": "10", "onze": "11", "midi": "12h", "quatorze": "14",
    "quinze": "15", "seize": "16", "dix-sept": "17", "dix-huit": "18", "dix-neuf": "19", "vingt": "20",
    "vingt et une": "21",
}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    for word, digits in sorted(_NUMBER_WORDS.items(), key=lambda item: -len(item[0])):
        text = re.sub(rf"\b{word}\s+heures?\b", f"{digits} heures", text)
    text = re.sub(r"\b(\d{1,2})\s*(?:h|heures?)\s*(\d{2})\b", r"\1h\2", text)
    text = re.sub(r"\b(\d{1,2})\s*:\s*(\d{2})\b", r"\1h\2", text)
    text = re.sub(r"\b(\d{1,2})\s*heures?\b", r"\1h", text)
    text = re.sub(r"\b(\d{1,2})h00\b", r"\1h", text)
    text = re.sub(r"\b0(\d)h", r"\1h", text)
    return re.sub(r"\s+", " ", text).strip()


def contains(answer: str, term: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(normalise(term))}(?![\w])", answer) is not None


def abstains(answer: str) -> bool:
    folded = normalise(answer)
    return any(marker in folded for marker in ABSTENTION_MARKERS)


def grade(answer: str, gold, answerable: bool) -> str:
    folded = normalise(answer)
    if abstains(answer):
        return "abstained" if answerable else "correct"
    if not answerable:
        return "unsupported"
    if any(all(contains(folded, term) for term in group) for group in gold):
        return "correct"
    return "unsupported"


def summarise(rows: list[dict]) -> dict[str, float]:
    total = len(rows)
    answerable = [r for r in rows if r["answerable"]]
    absent = [r for r in rows if not r["answerable"]]
    return {
        "accuracy": sum(r["grade"] == "correct" for r in rows) / total,
        "accuracy_answerable": sum(r["grade"] == "correct" for r in answerable) / max(len(answerable), 1),
        "unsupported_rate": sum(r["grade"] == "unsupported" for r in rows) / total,
        "abstention_when_absent": sum(r["grade"] == "correct" for r in absent) / max(len(absent), 1),
        "wrong_abstention": sum(r["grade"] == "abstained" for r in answerable) / max(len(answerable), 1),
    }


def bootstrap(rows: list[dict], *, seed: int, resamples: int = 2000) -> dict[str, tuple[float, float, float]]:
    """Point estimate and 95 % percentile interval, resampling questions."""

    rng = random.Random(seed)
    point = summarise(rows)
    draws: dict[str, list[float]] = {key: [] for key in point}
    for _ in range(resamples):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        for key, value in summarise(sample).items():
            draws[key].append(value)
    out = {}
    for key, values in draws.items():
        values.sort()
        out[key] = (point[key], values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1])
    return out


def paired_difference(rows_a: list[dict], rows_b: list[dict], metric: str, *, seed: int, resamples: int = 2000):
    """Bootstrap interval of metric(a) - metric(b) on the same questions."""

    by_id = {r["question_id"]: r for r in rows_b}
    pairs = [(r, by_id[r["question_id"]]) for r in rows_a if r["question_id"] in by_id]
    rng = random.Random(seed)
    point = summarise([a for a, _ in pairs])[metric] - summarise([b for _, b in pairs])[metric]
    draws = []
    for _ in range(resamples):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        draws.append(summarise([a for a, _ in sample])[metric] - summarise([b for _, b in sample])[metric])
    draws.sort()
    return point, draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]
