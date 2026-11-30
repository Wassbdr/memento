"""Grounded answers over the personal memory graph.

The answer path is built around one rule: a confident wrong answer harms the
patient more than "je ne sais pas". It works in four steps.

1. The snapshot becomes short French facts, each linked to the people and
   places it mentions (the edges of the memory graph). Observation events
   written by the recognition chain keep their timestamp; for an object only
   the latest sighting is kept.
2. Retrieval mixes three signals: entities named in the question (first name,
   relationship, object), dense similarity and lexical overlap. Time
   expressions ("ce matin", "hier") restrict observation facts to that period.
3. The local LLM answers in one sentence from the few selected facts.
4. Guards turn the answer into an abstention when the period asked about has
   no event, when the question names something the memory never mentions, or
   when the answer contains a name, number or hour absent from the facts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
import re
import unicodedata

from memento.memory import PatientMemorySnapshot

ABSTENTION_TEXT = "Je ne sais pas, je n'ai pas cette information en mémoire."

_WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
_MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre")
_POSSESSIVES = ("sa", "son", "ses", "votre", "vos", "ta", "ton", "tes", "ma", "mon", "mes")
_STOPWORDS = frozenset(
    """a ai aie ais ait as au aux avec avez avais avait avoir c ce cela ces cet cette chez comment combien d dans de des dois
    doit dont du elle en es est et ete etait etais ete etre eu il ils j je l la le les leur lui m ma mais me mes moi mon n ne
    nos notre nous on ou où par pas pour qu quand que quel quelle quelles quels qui quoi s sa se ses si son sont suis sur t ta
    te tes toi ton tu un une vos votre vous y est-ce t-il t-elle estce que-ce qu-est
    appelle appelles nom prenom prénom faire fait fais vais va vient viens venu venue vu vue vus voir prend prends prendre
    passe mis mise deja d-habitude habitude quelle heure jour jours annee année piece pièce lieu personne
    hier avant-hier demain aujourd hui couleur endroit date adresse age quoi lequel laquelle
    trouve trouvent
    dois-je ai-je suis-je vient-elle vient-il a-t-il a-t-elle""".split()
)
_OBSERVATION_VERBS = ("vu", "vue", "venu", "venue", "croise", "rencontre", "passe me voir", "rendu visite")
_ABSTAIN_MARKERS = (
    "je ne sais pas", "je n'ai pas", "pas d'information", "aucune information", "ne dispose pas", "pas mentionne", "n'est pas precise",
    "je ne peux pas", "ne me souviens pas", "je ne suis pas", "je ne m'identifie",
)


_FRENCH_SUFFIXES = ("ez", "es", "s", "x", "e")


@dataclass(frozen=True)
class Language:
    """Wording and function words of one language. The gates and guards are the same for every language."""

    code: str
    stopwords: frozenset[str]
    abstention_text: str
    abstain_markers: tuple[str, ...]
    system: str  # `{name}` is the person the assistant talks to
    abstain_clause: str
    facts_label: str
    question_label: str  # `{name}`
    today_label: str = ""  # `{date}`; empty to leave the date out of the prompt
    suffixes: tuple[str, ...] = _FRENCH_SUFFIXES  # stripped from words longer than four letters


FRENCH = Language(
    code="fr",
    stopwords=_STOPWORDS,
    abstention_text=ABSTENTION_TEXT,
    abstain_markers=_ABSTAIN_MARKERS,
    system=(
        "Tu es Memento, l'assistant de mémoire de {name}. Réponds à sa question en une seule phrase courte, en le vouvoyant, "
        "en reprenant uniquement les faits ci-dessous. N'ajoute rien."
    ),
    abstain_clause=" Si la réponse n'est pas dans les faits, dis : Je ne sais pas.",
    facts_label="Faits :",
    question_label="Question de {name} :",
)
ENGLISH = Language(
    code="en",
    stopwords=frozenset(
        """a about after again all also am an and any are as at be because been before being both but by can could did do does
        doing done during each ever for from get got had has have having he her here him his how i if in into is it its just
        last like made make many may me might more most much my new no not now of off on one only or other our out over own
        previous previously recently said same she should so some still such than that the their them then there these they
        this those through to too under until up us very was we were what when where which while who whom whose why will
        with would you your yours myself yourself himself herself itself themselves hadn hasn haven didn doesn don isn wasn weren won wouldn couldn shouldn ll ve re
        tell told ask asked mention mentioned remember remind recall talked discussed conversation chat said say
        name called kind type time times day days ago long many much often number total did go went""".split()
    ),
    abstention_text="I don't know, I do not have this information in memory.",
    abstain_markers=(
        "i don't know", "i do not know", "i do not have", "i don't have", "no information", "not mentioned", "not specified",
        "not provided", "cannot answer", "can't answer", "unable to", "not enough information", "does not mention", "do not mention",
    ),
    system=(
        "You are Memento, the memory assistant of {name}. Answer the question in one short sentence, "
        "using only the facts below. Add nothing."
    ),
    abstain_clause=" If the answer is not in the facts, say: I don't know.",
    facts_label="Facts:",
    question_label="Question from {name}:",
    today_label="Today is {date}.",
    suffixes=("ing", "ed", "es", "s", "ly", "e"),
)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c))


def stem(token: str, suffixes: tuple[str, ...] = _FRENCH_SUFFIXES) -> str:
    for suffix in suffixes:
        if len(token) > 4 and token.endswith(suffix) and not token[0].isdigit():
            return token[: -len(suffix)]
    return token


def content_terms(text: str, stopwords: frozenset[str] | None = None, suffixes: tuple[str, ...] = _FRENCH_SUFFIXES) -> list[str]:
    """Accent-folded content stems; hyphenated words stay whole (`petit-fils`)."""

    folded = fold(text)
    folded = re.sub(r"\b(\d{1,2})\s*(?:h|heures?)(?:\s*(\d{2}))?\b", lambda m: f"{int(m.group(1))}h{m.group(2) or ''}", folded)
    folded = re.sub(r"-(?:t-)?(?:je|tu|il|elle|on|nous|vous|ils|elles|ce)\b", " ", folded)
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", folded)
    stopwords = _STOPWORDS if stopwords is None else stopwords
    return [stem(t, suffixes) for t in tokens if t not in stopwords and len(t) > 1]


def bare(relationship: str) -> str:
    words = relationship.split()
    return " ".join(words[1:]) if words and words[0].lower() in _POSSESSIVES else relationship


def _date_text(moment: datetime) -> str:
    day = "1er" if moment.day == 1 else str(moment.day)
    return f"{_WEEKDAYS[moment.weekday()]} {day} {_MONTHS[moment.month - 1]} {moment.year}"


def part_of_day(moment: datetime) -> str:
    hour = moment.hour
    if 5 <= hour < 12:
        return "matin"
    if 12 <= hour < 14:
        return "midi"
    if 14 <= hour < 18:
        return "après-midi"
    if 18 <= hour < 23:
        return "soir"
    return "nuit"


@dataclass(frozen=True)
class Fact:
    fact_id: str
    kind: str  # patient, person, place, routine, episode, person_seen, object_seen, place_entered
    text: str
    entities: tuple[str, ...] = ()
    when: datetime | None = None
    subject: str = ""
    aliases: tuple[str, ...] = ()

    @property
    def observation(self) -> bool:
        return self.kind in ("person_seen", "object_seen", "place_entered")


@dataclass(frozen=True)
class Period:
    start: datetime
    end: datetime
    label: str

    def contains(self, moment: datetime) -> bool:
        return self.start <= moment < self.end


@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    abstained: bool
    reason: str = ""
    facts: tuple[Fact, ...] = ()
    raw: str = ""


@dataclass(frozen=True)
class GroundedConfig:
    top_k: int = 3
    relative_floor: float = 0.5
    dense_weight: float = 0.5
    lexical_weight: float = 0.5
    entity_weight: float = 0.6
    min_score: float = 0.0
    period_gate: bool = True
    unknown_term_gate: bool = True
    support_guard: bool = True
    constraint_guard: bool = True
    novelty_guard: bool = True
    direct_sightings: bool = True
    direct_identity: bool = True
    second_person: bool = True
    novelty_ratio: float = 0.34
    abstain_instruction: bool = True
    retry_on_model_abstention: bool = True
    known_prefix: int = 4
    keep_latest_object_sighting: bool = True


def _parse_observation_id(episode_id: str) -> tuple[str, str, datetime] | None:
    match = re.match(r"obs-(person_seen|object_seen|place_entered)-(.+)-(\d{8}T\d{6})$", episode_id)
    if not match:
        return None
    return match.group(1), match.group(2), datetime.strptime(match.group(3), "%Y%m%dT%H%M%S")


def _observation_text(kind: str, title: str, narrative: str) -> str:
    """Object sightings as a plain sentence: `Vos clés sont dans la chambre (vues le ...)`."""

    match = re.match(r"Objet repéré : (.+?)\. Dernière position connue : (.+?), (le .+)\.$", narrative)
    if kind != "object_seen" or not match:
        return narrative
    label, place, moment = match.groups()
    verb = "sont" if label.split()[0].lower() in ("vos", "mes", "ses", "les") else "est"
    preposition = "à" if place == "lieu non reconnu" else "dans"
    return f"{label[0].upper()}{label[1:]} {verb} {preposition} {place} (dernière observation {moment})."


def facts_from_snapshot(snapshot: PatientMemorySnapshot, *, keep_latest_object_sighting: bool = True) -> list[Fact]:
    """Project the snapshot into short second-person facts with their graph links."""

    patient = snapshot.patient
    people = {p.person_id: p for p in snapshot.people}
    places = {p.place_id: p for p in snapshot.places}
    facts = [Fact("patient", "patient", f"Vous vous appelez {patient.display_name}.")]
    for index, anchor in enumerate(patient.anchors):
        facts.append(Fact(f"anchor-{index}", "patient", anchor))
    for person in snapshot.people:
        relationship = bare(person.relationship_to_patient)
        text = f"{person.name} est votre {relationship}."
        if person.notes:
            text += f" {person.notes}"
        facts.append(Fact(f"person-{person.person_id}", "person", text, (person.person_id,), aliases=(relationship, person.name.split()[0])))
    for place in snapshot.places:
        if place.notes:
            facts.append(Fact(f"place-{place.place_id}", "place", f"{place.name} : {place.notes}", (place.place_id,)))
    for routine in snapshot.routines:
        if routine.archived_on:
            continue
        linked = tuple(pid for pid, p in people.items() if p.name.split()[0] in f"{routine.title} {routine.description}")
        text = f"{routine.title} : {routine.schedule[0].lower() + routine.schedule[1:]}. {routine.description}"
        facts.append(Fact(f"routine-{routine.routine_id}", "routine", text, linked + ((routine.place_id,) if routine.place_id else ())))
    latest_object: dict[str, Fact] = {}
    for episode in snapshot.episodes:
        if episode.archived_on:
            continue
        entities = tuple(episode.people_ids) + ((episode.place_id,) if episode.place_id else ())
        observation = _parse_observation_id(episode.episode_id)
        if observation:
            kind, subject, when = observation
            fact = Fact(episode.episode_id, kind, _observation_text(kind, episode.title, episode.narrative), entities, when, subject)
            if kind == "object_seen" and keep_latest_object_sighting:
                previous = latest_object.get(subject)
                if previous is None or previous.when < when:
                    latest_object[subject] = fact
                continue
            facts.append(fact)
            continue
        when = None
        text = episode.narrative
        if episode.happened_on:
            try:
                when = datetime.strptime(episode.happened_on, "%Y-%m-%d")
            except ValueError:
                when = None
        if when and str(when.year) not in text:
            text = f"Le {_date_text(when)} : {text}"
        if episode.place_id and places[episode.place_id].name not in text and places[episode.place_id].category != "home":
            text += f" Lieu : {places[episode.place_id].name}."
        facts.append(Fact(f"episode-{episode.episode_id}", "episode", text, entities, when, aliases=(episode.title, *episode.tags)))
    facts.extend(latest_object.values())
    return facts


def parse_period(question: str, now: datetime) -> Period | None:
    """Time expression of the question as a half-open interval."""

    folded = fold(question)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    parts = {"matin": (5, 12), "midi": (12, 14), "apres-midi": (14, 18), "soir": (18, 23)}

    def day(offset: int, part: str | None, label: str) -> Period:
        start = midnight + timedelta(days=offset)
        if part:
            low, high = parts[part]
            return Period(start + timedelta(hours=low), start + timedelta(hours=high), label)
        return Period(start, start + timedelta(days=1), label)

    for part in ("apres-midi", "matin", "soir", "midi"):
        if re.search(rf"\bhier\s+(?:\w+\s+)?{part}\b", folded):
            return day(-1, part, f"hier {part}")
        if re.search(rf"\b(?:ce|cet)\s+{part}\b", folded):
            return day(0, part, f"ce {part}")
        if re.search(rf"\bdemain\s+{part}\b", folded):
            return day(1, part, f"demain {part}")
    if re.search(r"\bavant-hier\b", folded):
        return day(-2, None, "avant-hier")
    if re.search(r"\bhier\b", folded):
        return day(-1, None, "hier")
    if re.search(r"\baujourd'?hui\b|\btout a l'heure\b", folded):
        return day(0, None, "aujourd'hui")
    if re.search(r"\bdemain\b", folded):
        return day(1, None, "demain")
    return None


def _has_phrase(folded_text: str, phrase: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(fold(phrase))}(?![\w-])", folded_text) is not None


def _common_prefix(a: str, b: str) -> int:
    size = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        size += 1
    return size


_CONSTRAINT_WORDS = ("matin", "midi", "apres-midi", "soir", "nuit", "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


def constraint_words(question: str) -> list[str]:
    """Parts of day and weekdays the question asks about."""

    folded = fold(question)
    found = [word for word in _CONSTRAINT_WORDS if _has_phrase(folded, word)]
    if "apres-midi" in found and "midi" in found:
        found.remove("midi")
    return found


@dataclass
class _Index:
    facts: list[Fact]
    terms: list[set[str]] = field(default_factory=list)
    idf: dict[str, float] = field(default_factory=dict)
    vectors: object | None = None


class GroundedAnswerer:
    """Answer one patient's questions from their memory, or say the memory lacks the fact."""

    def __init__(
        self,
        snapshot: PatientMemorySnapshot,
        *,
        generate: Callable[[list[dict]], str],
        embed_model: object | None = None,
        config: GroundedConfig | None = None,
        language: Language = FRENCH,
        facts: Sequence[Fact] | None = None,
    ) -> None:
        """`facts` replaces the projection of the snapshot, for a memory that is not a patient graph."""

        self._config = config or GroundedConfig()
        self._language = language
        self._given_facts = list(facts) if facts is not None else None
        self._generate = generate
        self._embed_model = embed_model
        self._snapshot = snapshot
        self._index = self._build_index(snapshot)

    def _terms(self, text: str) -> list[str]:
        return content_terms(text, self._language.stopwords, self._language.suffixes)

    @property
    def facts(self) -> Sequence[Fact]:
        return tuple(self._index.facts)

    def refresh(self, snapshot: PatientMemorySnapshot) -> None:
        """Rebuild after new events or a deletion."""

        self._snapshot = snapshot
        self._index = self._build_index(snapshot)

    def _build_index(self, snapshot: PatientMemorySnapshot) -> _Index:
        facts = self._given_facts
        if facts is None:
            facts = facts_from_snapshot(snapshot, keep_latest_object_sighting=self._config.keep_latest_object_sighting)
        index = _Index(facts)
        index.terms = [set(self._terms(f.text + " " + " ".join(f.aliases))) for f in facts]
        counts: dict[str, int] = {}
        for terms in index.terms:
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
        index.idf = {term: math.log(1 + len(facts) / count) for term, count in counts.items()}
        if self._embed_model is not None:
            import numpy as np

            index.vectors = np.array(self._embed_model.get_text_embedding_batch([f.text for f in facts]))
        return index

    # Retrieval -------------------------------------------------------------------------------

    def linked_entities(self, question: str) -> set[str]:
        """People named in the question by first name or by relationship."""

        folded = fold(question)
        linked: set[str] = set()
        relationships = sorted(
            ((bare(p.relationship_to_patient), p.person_id) for p in self._snapshot.people), key=lambda item: -len(item[0])
        )
        consumed = folded
        for relationship, person_id in relationships:
            if _has_phrase(consumed, relationship):
                linked.add(person_id)
                consumed = re.sub(rf"(?<![\w-]){re.escape(fold(relationship))}(?![\w-])", " ", consumed)
        for person in self._snapshot.people:
            if _has_phrase(folded, person.name.split()[0]):
                linked.add(person.person_id)
        return linked

    def retrieve(self, question: str, now: datetime) -> tuple[list[tuple[float, Fact]], Period | None, set[str]]:
        index, config = self._index, self._config
        question_terms = set(self._terms(question))
        period = parse_period(question, now)
        linked = self.linked_entities(question)
        folded = fold(question)
        about_observation = any(_has_phrase(folded, verb) for verb in _OBSERVATION_VERBS)
        dense = None
        if index.vectors is not None:
            import numpy as np

            dense = index.vectors @ np.array(self._embed_model.get_query_embedding(question))
        weight_total = sum(index.idf.get(term, 0.0) for term in question_terms) or 1.0
        scored: list[tuple[float, Fact]] = []
        for position, fact in enumerate(index.facts):
            if period is not None and fact.observation and (fact.when is None or not period.contains(fact.when)):
                continue
            if period is not None and about_observation and not fact.observation:
                continue
            lexical = sum(index.idf.get(term, 0.0) for term in question_terms & index.terms[position]) / weight_total
            score = config.lexical_weight * lexical
            if dense is not None:
                score += config.dense_weight * float(dense[position])
            if linked & set(fact.entities):
                score += config.entity_weight * (1.0 if fact.kind == "person" or about_observation else 0.5)
            if period is not None and fact.when is not None and period.contains(fact.when):
                score += 0.5
            scored.append((score, fact))
        scored.sort(key=lambda item: -item[0])
        if scored:
            floor = scored[0][0] * config.relative_floor
            scored = [item for item in scored if item[0] >= floor]
        return scored[: config.top_k], period, linked

    def unknown_terms(self, question: str) -> list[str]:
        """Content words of the question that the whole memory never mentions."""

        vocabulary = self._index.idf
        prefix = self._config.known_prefix
        unknown = []
        for term in self._terms(question):
            if term in vocabulary:
                continue
            if len(term) >= prefix and any(
                known.startswith(term[:prefix]) and (known.startswith(term) or term.startswith(known) or _common_prefix(known, term) >= max(prefix, len(term) - 2))
                for known in vocabulary
            ):
                continue
            unknown.append(term)
        return unknown

    # Answer ----------------------------------------------------------------------------------

    def build_messages(self, question: str, facts: Iterable[Fact], now: datetime, *, may_abstain: bool = True) -> list[dict]:
        patient = self._snapshot.patient
        name = patient.preferred_name or patient.display_name
        lines = []
        for number, fact in enumerate(facts, start=1):
            text = fact.text
            if fact.when is not None and fact.observation:
                days = (now.date() - fact.when.date()).days
                marker = {0: "aujourd'hui", 1: "hier", 2: "avant-hier"}.get(days)
                if marker:
                    text = f"({marker}) {text}"
            lines.append(f"{number}. {text}")
        language = self._language
        system = language.system.format(name=name)
        if may_abstain:
            system += language.abstain_clause
        today = language.today_label.format(date=now.strftime("%A %d %B %Y")) + "\n\n" if language.today_label else ""
        user = f"{today}{language.facts_label}\n" + "\n".join(lines) + f"\n\n{language.question_label.format(name=name)} {question}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _gate(self, question: str, now: datetime) -> tuple[GroundedAnswer | None, tuple[Fact, ...]]:
        """Everything decided before the model is called: an answer or an abstention, or the facts to generate from."""

        config = self._config
        abstention = self._language.abstention_text
        scored, period, _linked = self.retrieve(question, now)
        facts = tuple(fact for score, fact in scored if score >= config.min_score)
        if config.period_gate and period is not None and not any(f.when is not None and period.contains(f.when) for f in facts):
            return GroundedAnswer(abstention, True, f"no_fact_in_period:{period.label}", facts), facts
        if config.direct_sightings and period is not None and _WHO_SEEN.search(fold(question)):
            seen = sorted((f for f in self._index.facts if f.kind == "person_seen" and period.contains(f.when)), key=lambda f: f.when)
            people = list(dict.fromkeys(m.group(1) for f in seen if (m := _SEEN_WHO.search(f.text))))
            if people:
                listed = people[0] if len(people) == 1 else ", ".join(people[:-1]) + " et " + people[-1]
                label = period.label.replace("apres-midi", "après-midi")
                return GroundedAnswer(f"{label[0].upper()}{label[1:]}, vous avez vu {listed}.", False, "direct_sightings", tuple(seen)), facts
        if config.direct_identity and (asked := _WHO_IS.match(fold(question))):
            named = [
                f for f in self._index.facts
                if f.kind == "person" and asked.group(1) in {fold(name) for name in (f.text.split(" est votre ")[0], *f.aliases[1:])}
            ]
            if len(named) == 1:
                return GroundedAnswer(named[0].text, False, "direct_identity", (named[0],)), facts
        if config.unknown_term_gate:
            unknown = self.unknown_terms(question)
            if unknown:
                return GroundedAnswer(abstention, True, f"unknown_terms:{','.join(unknown)}", facts), facts
        if not facts:
            return GroundedAnswer(abstention, True, "no_fact", facts), facts
        if config.constraint_guard and period is None:
            wanted = constraint_words(question)
            if wanted:
                kept = tuple(f for f in facts if all(_has_phrase(fold(f.text), word) for word in wanted))
                if not kept:
                    return GroundedAnswer(abstention, True, f"no_fact_for:{','.join(wanted)}", facts), facts
                facts = kept
        return None, facts

    def _rejection(self, raw: str, question: str, facts: Sequence[Fact], now: datetime, *, partial: bool = False) -> str:
        """Why the guards refuse this model output, or an empty string. `partial` checks a first clause."""

        config = self._config
        if _model_abstains(raw, self._language.abstain_markers):
            return "model_abstained"
        if config.support_guard:
            unsupported = unsupported_tokens(raw, " ".join(f.text for f in facts) + " " + question + " " + _date_text(now))
            if unsupported:
                return f"unsupported_tokens:{','.join(sorted(unsupported))}"
        if config.novelty_guard:
            novel, grounded = self._novelty(raw, question, facts)
            if (grounded == 0 and not partial) or len(novel) > max(1, config.novelty_ratio * (len(novel) + grounded)):
                return f"novel_terms:{','.join(novel)}"
        return ""

    def answer(self, question: str, *, now: datetime | None = None) -> GroundedAnswer:
        now = now or datetime.now()
        config = self._config
        abstention = self._language.abstention_text
        decided, facts = self._gate(question, now)
        if decided is not None:
            return decided
        raw = self._generate(self.build_messages(question, facts, now, may_abstain=config.abstain_instruction)).strip()
        if _model_abstains(raw, self._language.abstain_markers) and config.retry_on_model_abstention:
            # The deterministic gates found matching facts: ask again without the way out.
            raw = self._generate(self.build_messages(question, facts, now, may_abstain=False)).strip()
        reason = self._rejection(raw, question, facts, now)
        if reason:
            return GroundedAnswer(abstention, True, reason, facts, raw)
        return GroundedAnswer(second_person(raw) if config.second_person else raw, False, "", facts, raw)

    def answer_stream(
        self,
        question: str,
        generate_stream: Callable[[list[dict]], Iterable[str]],
        on_clause: Callable[[str], None],
        *,
        now: datetime | None = None,
    ) -> GroundedAnswer:
        """Same decision as `answer`, but the first clause is handed to `on_clause` while the model still writes.

        A clause leaves early only once the guards accept it on its own. If the guards then refuse the complete
        answer, the listener hears `RETRACTION_TEXT` and the answer counts as an abstention (`reason` starts with
        `retracted:`). Everything else reaches `on_clause` after the full checks, sentence by sentence.
        """

        now = now or datetime.now()
        config = self._config
        polish = second_person if config.second_person else (lambda text: text)
        decided, facts = self._gate(question, now)
        if decided is not None:
            for piece in split_clauses(decided.text):
                on_clause(piece)
            return decided
        raw, spoken = "", ""
        for piece in generate_stream(self.build_messages(question, facts, now, may_abstain=config.abstain_instruction)):
            raw += piece
            if spoken:
                continue
            cut = first_clause_end(raw)
            if cut and not self._rejection(raw[:cut], question, facts, now, partial=True):
                spoken = raw[:cut]
                on_clause(polish(spoken.strip()))
        raw = raw.strip()
        if not spoken and _model_abstains(raw, self._language.abstain_markers) and config.retry_on_model_abstention:
            raw = self._generate(self.build_messages(question, facts, now, may_abstain=False)).strip()
        reason = self._rejection(raw, question, facts, now)
        if reason:
            if not spoken:
                on_clause(self._language.abstention_text)
                return GroundedAnswer(self._language.abstention_text, True, reason, facts, raw)
            on_clause(RETRACTION_TEXT)
            return GroundedAnswer(f"{polish(spoken.strip())} {RETRACTION_TEXT}", True, f"retracted:{reason}", facts, raw)
        for piece in split_clauses(raw[len(spoken):]):
            on_clause(polish(piece))
        return GroundedAnswer(polish(raw), False, "", facts, raw)

    def _novelty(self, answer: str, question: str, facts: Sequence[Fact]) -> tuple[list[str], int]:
        """Content words of the answer absent from the facts and the question, and how many come from the facts."""

        prefix = self._config.known_prefix
        fact_terms = set(self._terms(" ".join(f.text for f in facts)))
        question_terms = set(self._terms(question))

        def within(term: str, pool: set[str]) -> bool:
            return term in pool or any(len(term) >= prefix and _common_prefix(term, known) >= max(prefix, min(len(term), len(known)) - 2) for known in pool)

        novel, grounded = [], 0
        for term in dict.fromkeys(self._terms(answer)):
            if within(term, fact_terms):
                grounded += 1
            elif not within(term, question_terms):
                novel.append(term)
        return novel, grounded


_WHO_IS = re.compile(r"^\s*qui est ([^?]+?)\s*\??\s*$")
_WHO_SEEN = re.compile(r"\bqui\b.*\b(vu|vue|vus|rencontre|croise)\b|\bqui est (venu|passe)\b")
_SEEN_WHO = re.compile(r"vous avez vu (.+?)(?: dans [^.,]+)?\.")
_SECOND_PERSON = (
    (r"\bJe suis\b", "Vous êtes"), (r"\bJ'ai\b", "Vous avez"), (r"\bJe vais\b", "Vous allez"), (r"\bJe prends\b", "Vous prenez"),
    (r"\bJe dois\b", "Vous devez"), (r"\bJe m'appelle\b", "Vous vous appelez"), (r"\bJ'habite\b", "Vous habitez"),
    (r"\bMon\b", "Votre"), (r"\bMa\b", "Votre"), (r"\bMes\b", "Vos"),
    (r"\bmon\b", "votre"), (r"\bma\b", "votre"), (r"\bmes\b", "vos"),
)


RETRACTION_TEXT = "Je ne suis pas sûr de la suite."
FIRST_CLAUSE_MIN_WORDS = 4
_CLAUSE_END = re.compile(r"[,;:.!?…]\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def first_clause_end(text: str) -> int:
    """Index after the first clause of a partial answer once it holds enough words to be spoken, else 0."""

    for match in _CLAUSE_END.finditer(text):
        if len(text[: match.start()].split()) >= FIRST_CLAUSE_MIN_WORDS:
            return match.end()
    return 0


def split_clauses(text: str) -> list[str]:
    """Sentences of a finished answer, in order."""

    return [part.strip() for part in _SENTENCE_END.split(text.strip()) if part.strip()]


def second_person(text: str) -> str:
    """A small model often echoes the first person of the question; the patient is addressed as `vous`."""

    for pattern, replacement in _SECOND_PERSON:
        text = re.sub(pattern, replacement, text)
    return text


def _model_abstains(text: str, markers: tuple[str, ...] = _ABSTAIN_MARKERS) -> bool:
    folded = fold(text)
    return any(marker in folded for marker in markers)


def _normalise_hours(text: str) -> str:
    text = re.sub(r"\b(\d{1,2})\s*(?:h|heures?)\s*(\d{2})\b", r"\1h\2", text)
    text = re.sub(r"\b(\d{1,2})\s*heures?\b", r"\1h", text)
    return re.sub(r"\b(\d{1,2})h00\b", r"\1h", text)


def unsupported_tokens(answer: str, evidence: str) -> set[str]:
    """Names, numbers and hours of the answer that the evidence does not contain."""

    answer, evidence = _normalise_hours(answer), _normalise_hours(evidence)
    evidence_terms = set(re.findall(r"[a-z0-9]+", fold(evidence)))
    evidence_hours = set(content_terms(evidence))
    suspicious: set[str] = set()
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    for sentence in sentences:
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", sentence)
        for position, word in enumerate(words):
            folded = fold(word)
            is_number = any(c.isdigit() for c in word)
            is_name = position > 0 and word[0].isupper() and len(word) > 2
            if not (is_number or is_name):
                continue
            if folded in evidence_terms or stem(folded) in evidence_hours:
                continue
            if is_number and re.fullmatch(r"\d{1,2}h\d{0,2}", folded):
                normalised = re.sub(r"h00$", "h", folded)
                if normalised in evidence_hours:
                    continue
            suspicious.add(word)
    return suspicious
