"""Timestamped observations (people, places, objects) and their way into the memory graph.

The event log is a local SQLite file. It doubles as the recognition log
required for audit: every time a person is named, a row says who, when, where
and with which score. No image is ever written to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3

PERSON_SEEN = "person_seen"
PLACE_ENTERED = "place_entered"
OBJECT_SEEN = "object_seen"
UNKNOWN_SEEN = "unknown_person_seen"

_MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre")


@dataclass(frozen=True)
class ObservationEvent:
    kind: str
    subject_id: str
    label: str
    started_at: datetime
    ended_at: datetime
    place_id: str | None = None
    place_label: str | None = None
    score: float = 0.0
    event_id: int | None = None


def time_of_day(moment: datetime) -> str:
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


def bare_relationship(relationship: str) -> str:
    """`sa fille` -> `fille`, so that the sentence can choose its own possessive."""

    words = relationship.split()
    if words and words[0].lower() in ("sa", "son", "ses", "votre", "vos", "ta", "ton", "tes", "ma", "mon", "mes"):
        return " ".join(words[1:])
    return relationship


def french_date(moment: datetime) -> str:
    day = "1er" if moment.day == 1 else str(moment.day)
    return f"{day} {_MONTHS[moment.month - 1]} {moment.year}"


def french_time(moment: datetime) -> str:
    return f"{moment.hour}h{moment.minute:02d}"


class EventLog:
    """Append-only local log with merging of continuous observations.

    Seeing the same subject again within `merge_gap` extends the previous event
    instead of creating a new one, so one visit is one event.
    """

    def __init__(self, path: str | Path = ":memory:", *, merge_gap: timedelta = timedelta(minutes=10)) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._merge_gap = merge_gap
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT, subject_id TEXT, label TEXT,"
            " started_at TEXT, ended_at TEXT, place_id TEXT, place_label TEXT, score REAL)"
        )
        self._db.commit()

    def record(
        self,
        kind: str,
        subject_id: str,
        label: str,
        moment: datetime,
        *,
        place_id: str | None = None,
        place_label: str | None = None,
        score: float = 0.0,
    ) -> tuple[ObservationEvent, bool]:
        """Record an observation. Returns the event and whether it is a new one."""

        row = self._db.execute(
            "SELECT id, started_at, ended_at, place_id, place_label, score FROM events WHERE kind=? AND subject_id=? ORDER BY id DESC LIMIT 1",
            (kind, subject_id),
        ).fetchone()
        if row and moment - datetime.fromisoformat(row[2]) <= self._merge_gap and (kind != OBJECT_SEEN or row[3] == place_id):
            self._db.execute(
                "UPDATE events SET ended_at=?, score=MAX(score, ?), place_id=COALESCE(place_id, ?), place_label=COALESCE(place_label, ?) WHERE id=?",
                (moment.isoformat(), score, place_id, place_label, row[0]),
            )
            self._db.commit()
            return self._get(row[0]), False
        cursor = self._db.execute(
            "INSERT INTO events (kind, subject_id, label, started_at, ended_at, place_id, place_label, score) VALUES (?,?,?,?,?,?,?,?)",
            (kind, subject_id, label, moment.isoformat(), moment.isoformat(), place_id, place_label, score),
        )
        self._db.commit()
        return self._get(cursor.lastrowid), True

    def events(self, *, kind: str | None = None, subject_id: str | None = None, since: datetime | None = None) -> list[ObservationEvent]:
        query, parameters = "SELECT * FROM events WHERE 1=1", []
        if kind:
            query += " AND kind=?"
            parameters.append(kind)
        if subject_id:
            query += " AND subject_id=?"
            parameters.append(subject_id)
        if since:
            query += " AND ended_at>=?"
            parameters.append(since.isoformat())
        return [self._row(r) for r in self._db.execute(query + " ORDER BY started_at, id", parameters)]

    def last_seen(self, kind: str, subject_id: str) -> ObservationEvent | None:
        found = self.events(kind=kind, subject_id=subject_id)
        return max(found, key=lambda e: e.ended_at) if found else None

    def delete_subject(self, subject_id: str) -> int:
        """Erase every event about one person or object. Returns the number of rows removed."""

        cursor = self._db.execute("DELETE FROM events WHERE subject_id=?", (subject_id,))
        self._db.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._db.close()

    def _get(self, event_id: int) -> ObservationEvent:
        return self._row(self._db.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone())

    @staticmethod
    def _row(row) -> ObservationEvent:
        return ObservationEvent(
            event_id=row[0],
            kind=row[1],
            subject_id=row[2],
            label=row[3],
            started_at=datetime.fromisoformat(row[4]),
            ended_at=datetime.fromisoformat(row[5]),
            place_id=row[6],
            place_label=row[7],
            score=row[8] or 0.0,
        )


def narrative(event: ObservationEvent, *, relationship: str = "") -> tuple[str, str]:
    """French title and sentence stored in the memory graph for one event."""

    when = f"Le {french_date(event.started_at)} à {french_time(event.started_at)} ({time_of_day(event.started_at)})"
    where = f" dans {event.place_label}" if event.place_label else ""
    if event.kind == PERSON_SEEN:
        relationship = bare_relationship(relationship)
        who = f"{event.label}, votre {relationship}" if relationship else event.label
        minutes = int((event.ended_at - event.started_at).total_seconds() // 60)
        duration = f" La visite a duré environ {minutes} minutes." if minutes >= 2 else ""
        return f"Vous avez vu {event.label}", f"{when}, vous avez vu {who}{where}.{duration}"
    if event.kind == OBJECT_SEEN:
        place = event.place_label or "lieu non reconnu"
        last = f"le {french_date(event.ended_at)} à {french_time(event.ended_at)} ({time_of_day(event.ended_at)})"
        return f"Objet repéré : {event.label}", f"Objet repéré : {event.label}. Dernière position connue : {place}, {last}."
    if event.kind == PLACE_ENTERED:
        return f"Passage: {event.label}", f"{when}, vous étiez dans {event.label}."
    raise ValueError(f"no narrative for {event.kind}")


def events_to_episodes(events: list[ObservationEvent], relationships: dict[str, str] | None = None, *, known_people: set[str] | None = None, known_places: set[str] | None = None):
    """Turn observation events into `MemoryEpisode`s ready for `MemorySyncEngine.sync_snapshot`.

    Unknown-person events are never exported: the graph holds no trace of people who are not enrolled.
    """

    from memento.memory import MemoryEpisode

    relationships = relationships or {}
    episodes = []
    for event in events:
        if event.kind == UNKNOWN_SEEN:
            continue
        title, text = narrative(event, relationship=relationships.get(event.subject_id, ""))
        people = (event.subject_id,) if event.kind == PERSON_SEEN and (known_people is None or event.subject_id in known_people) else ()
        place = event.place_id if event.place_id and (known_places is None or event.place_id in known_places) else None
        if event.kind == PLACE_ENTERED and (known_places is None or event.subject_id in known_places):
            place = event.subject_id
        episodes.append(
            MemoryEpisode(
                episode_id=f"obs-{event.kind}-{event.subject_id}-{event.started_at.strftime('%Y%m%dT%H%M%S')}",
                title=title,
                narrative=text,
                happened_on=event.started_at.strftime("%Y-%m-%d"),
                people_ids=people,
                place_id=place,
                tags=("observation", event.kind, time_of_day(event.started_at)),
            )
        )
    return episodes
