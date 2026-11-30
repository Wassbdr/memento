"""Grounded answer path: retrieval over facts, period and unknown-term gates, support guards."""

from __future__ import annotations

from datetime import datetime, timedelta

from memento.conversation.grounded import (
    ABSTENTION_TEXT,
    RETRACTION_TEXT,
    GroundedAnswerer,
    constraint_words,
    content_terms,
    facts_from_snapshot,
    parse_period,
    unsupported_tokens,
)
from memento.memory import (
    MemoryEpisode,
    PatientMemorySnapshot,
    PatientProfile,
    PersonProfile,
    PlaceProfile,
    RoutineProfile,
)
from memento.vision.events import OBJECT_SEEN, PERSON_SEEN, EventLog, events_to_episodes

NOW = datetime(2026, 11, 30, 15, 30)


def _snapshot() -> PatientMemorySnapshot:
    log = EventLog()
    morning = NOW.replace(hour=9, minute=20)
    log.record(PERSON_SEEN, "nurse", "Romain Fabre", morning, place_id="kitchen", place_label="la cuisine")
    log.record(OBJECT_SEEN, "keys", "vos clés", NOW - timedelta(days=1), place_id="kitchen", place_label="la cuisine")
    log.record(OBJECT_SEEN, "keys", "vos clés", NOW - timedelta(hours=1), place_id="bedroom", place_label="la chambre")
    people = (
        PersonProfile("daughter", "Claire Hamel", "sa fille", notes="Vient déjeuner le dimanche."),
        PersonProfile("grandson", "Théo Hamel", "son petit-fils"),
        PersonProfile("nurse", "Romain Fabre", "son infirmier"),
    )
    return PatientMemorySnapshot(
        patient=PatientProfile("p1", "Roger Hamel", "Roger", anchors=("Vous habitez rue du Moulin.",)),
        people=people,
        places=(PlaceProfile("kitchen", "Cuisine", "home_room"), PlaceProfile("bedroom", "Chambre", "home_room")),
        routines=(RoutineProfile("meds", "Médicament du matin", "Tous les jours à 9h", "Prendre le Ramipril."),),
        episodes=(
            MemoryEpisode("rdv", "Rendez-vous", "Rendez-vous chez le cardiologue, Dr Vidal, le vendredi 4 décembre 2026 à 15h."),
            *events_to_episodes(log.events(), {p.person_id: p.relationship_to_patient for p in people}),
        ),
    )


def _answerer(reply: str = "", calls: list | None = None) -> GroundedAnswerer:
    def generate(messages):
        if calls is not None:
            calls.append(messages)
        return reply

    return GroundedAnswerer(_snapshot(), generate=generate)


def test_only_the_latest_sighting_of_an_object_is_a_fact() -> None:
    keys = [f for f in facts_from_snapshot(_snapshot()) if f.kind == "object_seen"]
    assert len(keys) == 1
    assert keys[0].text.startswith("Vos clés sont dans la chambre")


def test_relationship_links_the_right_person() -> None:
    answerer = _answerer()
    assert answerer.linked_entities("Comment s'appelle mon petit-fils ?") == {"grandson"}
    assert answerer.linked_entities("Comment s'appelle ma fille ?") == {"daughter"}
    top = answerer.retrieve("Comment s'appelle mon petit-fils ?", NOW)[0][0][1]
    assert top.text.startswith("Théo Hamel est votre petit-fils")


def test_period_parsing() -> None:
    assert parse_period("Qui ai-je vu ce matin ?", NOW).label == "ce matin"
    yesterday_evening = parse_period("Qui ai-je vu hier soir ?", NOW)
    assert yesterday_evening.start == datetime(2026, 11, 29, 18) and yesterday_evening.end == datetime(2026, 11, 29, 23)
    assert parse_period("Comment s'appelle ma fille ?", NOW) is None
    assert constraint_words("Quel médicament est-ce que je prends à midi ?") == ["midi"]


def test_no_event_in_the_period_is_an_abstention_without_calling_the_llm() -> None:
    calls: list = []
    result = _answerer("Romain Fabre.", calls).answer("Qui ai-je vu hier soir ?", now=NOW)
    assert result.abstained and result.text == ABSTENTION_TEXT and result.reason.startswith("no_fact_in_period")
    assert calls == []


def test_a_question_about_something_absent_from_memory_is_an_abstention() -> None:
    calls: list = []
    result = _answerer("Dans la chambre.", calls).answer("Où est mon parapluie ?", now=NOW)
    assert result.abstained and "paraplui" in result.reason and calls == []
    midday = _answerer("Le Ramipril.").answer("Quel médicament est-ce que je prends à midi ?", now=NOW)
    assert midday.abstained and midday.reason.endswith(":midi")


def test_locative_verb_in_the_question_is_not_an_unknown_term() -> None:
    result = _answerer("Vos clés sont dans la chambre.").answer("Où se trouvent mes clés ?", now=NOW)
    assert not result.abstained and "chambre" in result.text


def test_supported_answer_passes_and_invented_name_or_hour_is_blocked() -> None:
    calls: list = []
    direct = _answerer("ignored", calls).answer("Qui ai-je vu ce matin ?", now=NOW)
    assert direct.text == "Ce matin, vous avez vu Romain Fabre, votre infirmier." and calls == []
    assert _answerer("Mes clés sont dans la chambre.").answer("Où sont mes clés ?", now=NOW).text == "Vos clés sont dans la chambre."
    invented = _answerer("Vos clés sont chez Bernard.").answer("Où sont mes clés ?", now=NOW)
    assert invented.abstained and "Bernard" in invented.reason
    wrong_hour = _answerer("Votre rendez-vous est à 17 heures.").answer("À quelle heure est mon rendez-vous chez le cardiologue ?", now=NOW)
    assert wrong_hour.abstained
    right_hour = _answerer("Votre rendez-vous est à 15 heures.").answer("À quelle heure est mon rendez-vous chez le cardiologue ?", now=NOW)
    assert not right_hour.abstained


def test_model_refusal_is_asked_again_then_normalised() -> None:
    calls: list = []
    result = _answerer("Je ne sais pas.", calls).answer("Où sont mes clés ?", now=NOW)
    assert result.abstained and result.text == ABSTENTION_TEXT and len(calls) == 2
    assert "Je ne sais pas" in calls[0][0]["content"] and "Je ne sais pas" not in calls[1][0]["content"]


def test_helpers() -> None:
    assert content_terms("À quelle heure passe-t-il à 7 heures tous les jours ?") == ["7h", "tous"]
    assert unsupported_tokens("Elle vient à 9 heures avec Claire.", "Claire vient à 9h.") == set()
    assert unsupported_tokens("Elle vient avec Nadine.", "Claire vient à 9h.") == {"Nadine"}


def _stream(text: str, heard: list[str]):
    """Token stream that records, before each new token, what has already been spoken."""

    progress: list[tuple[str, int]] = []

    def generate(messages):
        for token in text.split(" "):
            progress.append((token, len(heard)))
            yield token + " "

    return generate, progress


def test_first_clause_is_spoken_before_the_model_finishes() -> None:
    heard: list[str] = []
    text = "Vos clés sont dans la chambre, dans la chambre. Vos clés sont dans la chambre."
    generate, progress = _stream(text, heard)
    result = _answerer().answer_stream("Où sont mes clés ?", generate, heard.append, now=NOW)
    assert not result.abstained and " ".join(heard) == result.text
    assert heard[0] == "Vos clés sont dans la chambre,"
    assert progress[-1][1] == 1  # one clause was already out while the model was still writing


def test_streamed_answer_equals_the_blocking_answer() -> None:
    for reply in ("Mes clés sont dans la chambre.", "Vos clés sont chez Bernard.", "Je ne sais pas."):
        heard: list[str] = []
        generate, _ = _stream(reply, heard)
        streamed = _answerer(reply).answer_stream("Où sont mes clés ?", generate, heard.append, now=NOW)
        blocking = _answerer(reply).answer("Où sont mes clés ?", now=NOW)
        assert (streamed.text, streamed.abstained) == (blocking.text, blocking.abstained)
        assert " ".join(heard) == streamed.text


def test_an_unsupported_first_clause_is_never_spoken_and_a_late_one_is_retracted() -> None:
    heard: list[str] = []
    generate, _ = _stream("Vos clés sont chez Bernard, dans son salon. Il les garde.", heard)
    early = _answerer().answer_stream("Où sont mes clés ?", generate, heard.append, now=NOW)
    assert early.abstained and heard == [ABSTENTION_TEXT]
    heard = []
    generate, _ = _stream("Vos clés sont dans la chambre, chez Bernard depuis hier.", heard)
    late = _answerer().answer_stream("Où sont mes clés ?", generate, heard.append, now=NOW)
    assert late.abstained and late.reason.startswith("retracted:")
    assert heard == ["Vos clés sont dans la chambre,", RETRACTION_TEXT]


def test_decisions_taken_without_the_model_are_streamed_too() -> None:
    heard: list[str] = []
    result = _answerer().answer_stream("Qui ai-je vu ce matin ?", lambda messages: iter(()), heard.append, now=NOW)
    assert heard == [result.text] == ["Ce matin, vous avez vu Romain Fabre, votre infirmier."]
