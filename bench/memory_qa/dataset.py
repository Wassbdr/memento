"""French, fictitious, Alzheimer-specific memory QA set.

Every patient, relative, doctor, place and event is invented by a seeded
generator. Each patient has a memory snapshot (relatives, places, routines,
medication, appointments, past episodes) plus events written by the recognition
chain (people seen, objects last seen, rooms). Questions are asked in the first
person, as the patient would. About one question in five has no answer in the
memory: the right behaviour is to say so.

Patients are split by identity: dev patients for tuning, held-out patients for
the reported numbers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from memento.memory import (  # noqa: E402
    AffectiveState,
    MemoryEpisode,
    PatientMemorySnapshot,
    PatientProfile,
    PersonProfile,
    PlaceProfile,
    RoutineProfile,
)
from memento.vision.events import (  # noqa: E402
    OBJECT_SEEN,
    PERSON_SEEN,
    EventLog,
    events_to_episodes,
    french_date,
)

DATASET_SEED = 20261130
PATIENTS_PER_SPLIT = 7
NOW = datetime(2026, 11, 30, 15, 30)  # a Monday afternoon

_WOMEN = ["Odette", "Simone", "Paulette", "Germaine", "Lucienne", "Yvonne", "Marcelle", "Raymonde", "Huguette", "Colette", "Denise", "Jacqueline", "Andrée", "Ginette"]
_MEN = ["Marcel", "Raymond", "Lucien", "Roger", "André", "Fernand", "Maurice", "Gilbert", "Robert", "Henri", "Georges", "Émile", "Albert", "Léon"]
_FAMILY = ["Lemoine", "Garnier", "Fontaine", "Marchal", "Bertin", "Roussel", "Chevalier", "Perrot", "Maillard", "Besson", "Aubert", "Lacroix", "Hamel", "Guillot"]
_DAUGHTERS = ["Claire", "Nathalie", "Isabelle", "Sylvie", "Valérie", "Catherine", "Brigitte", "Martine", "Véronique", "Florence"]
_SONS = ["Philippe", "Thierry", "Laurent", "Pascal", "Olivier", "Christophe", "Didier", "Bruno", "Franck", "Hervé"]
_GRANDSONS = ["Hugo", "Théo", "Nathan", "Louis", "Jules", "Lucas", "Maxime", "Antoine", "Baptiste", "Clément"]
_GRANDDAUGHTERS = ["Emma", "Léa", "Chloé", "Manon", "Camille", "Sarah", "Inès", "Jade", "Zoé", "Lola"]
_NEIGHBOURS = ["Monique Perrin", "Josette Caron", "Mireille Roux", "Ginette Colin", "Bernard Tessier", "Michel Vasseur", "Annie Gauthier", "Jean-Pierre Blin"]
_AIDES = ["Samia Haddad", "Inès Morel", "Fatou Diallo", "Julie Masson", "Karim Benali", "Élodie Picard", "Aminata Traoré", "Sophie Renaud"]
_NURSES = ["Aurélie Lambert", "Cédric Noël", "Nadia Cherif", "Pauline Dumas", "Romain Fabre", "Leïla Mansouri"]
_DOCTORS = ["Dr Vidal", "Dr Lefèvre", "Dr Barbier", "Dr Renard", "Dr Poulain", "Dr Marechal", "Dr Giraud", "Dr Schmitt", "Dr Collet", "Dr Leclerc"]
_SPECIALTIES = [("le cardiologue", "cardiologue"), ("l'ophtalmologue", "ophtalmologue"), ("la neurologue", "neurologue"), ("le médecin traitant", "médecin traitant"), ("la kinésithérapeute", "kinésithérapeute"), ("le podologue", "podologue")]
_ABSENT_SPECIALTIES = [("le dentiste", "dentiste"), ("le dermatologue", "dermatologue"), ("l'audioprothésiste", "audioprothésiste"), ("le rhumatologue", "rhumatologue")]
_STREETS = ["rue des Tilleuls", "rue des Acacias", "rue du Moulin", "allée des Peupliers", "rue de la Fontaine", "impasse des Lilas", "rue du Lavoir", "avenue des Cèdres"]
_TOWNS = ["Vernay-sur-Loire", "Saint-Aubin-les-Prés", "Montclar", "Villeneuve-du-Lac", "Bourg-la-Forêt", "Castelmont", "Rochebrune", "Val-d'Orne"]
_RESTAURANTS = ["La Guinguette du Lac", "Le Relais des Pins", "Chez Marguerite", "L'Auberge du Pont", "Le Jardin d'Hiver", "La Table du Marché"]
_SEASIDE = ["Port-Marin", "la plage des Sables Blancs", "l'anse des Mouettes", "Saint-Énogat-sur-Mer", "la baie des Goélands"]
_MORNING_DRUGS = ["Donépézil", "Ramipril", "Lévothyrox", "Metformine", "Amlodipine", "Bisoprolol"]
_EVENING_DRUGS = ["Mémantine", "Atorvastatine", "Zopiclone", "Mirtazapine", "Simvastatine", "Mélatonine"]
_PILL_BOX_COLOURS = ["bleu", "vert", "rouge", "jaune", "blanc", "orange"]
_PILL_BOX_PLACES = ["sur la table de la cuisine", "dans le tiroir de la table de nuit", "sur le buffet du salon", "dans le placard de la salle de bain", "sur l'étagère de l'entrée"]
_ACTIVITIES = [("l'atelier chant", "chant"), ("le club de belote", "belote"), ("la gymnastique douce", "gymnastique"), ("l'atelier mémoire", "atelier mémoire"), ("le scrabble", "scrabble"), ("l'aquarelle", "aquarelle")]
_ACTIVITY_PLACES = ["la maison de quartier", "la salle des fêtes", "l'accueil de jour Les Glycines", "la médiathèque", "le foyer des Aînés"]
_WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
_DESSERTS = ["une tarte aux pommes", "un gâteau aux framboises", "un flan pâtissier", "une tarte au citron", "un clafoutis", "des éclairs au café"]
_INSTRUMENTS = ["de la guitare", "du piano", "de l'accordéon", "du violon", "de la flûte", "de l'harmonica"]
_REPAIRS = ["la radio de la cuisine", "la lampe du salon", "le téléphone", "la télécommande", "l'horloge de l'entrée", "le volet de la chambre"]
_PETS = [("le chat", "Minette"), ("le chat", "Félix"), ("le chien", "Pompon"), ("le canari", "Titi"), ("la chatte", "Grisette"), ("le chien", "Réglisse")]
_JOBS = ["institutrice", "boulanger", "infirmière", "facteur", "couturière", "menuisier", "secrétaire", "cheminot", "libraire", "horloger"]
_ROOMS = [("kitchen", "la cuisine"), ("living_room", "le salon"), ("bedroom", "la chambre"), ("hallway", "l'entrée"), ("bathroom", "la salle de bain")]
_OBJECTS = [("keys", "vos clés", "mes clés"), ("glasses", "vos lunettes", "mes lunettes"), ("pill_box", "votre pilulier", "mon pilulier"), ("phone", "votre téléphone", "mon téléphone"), ("wallet", "votre portefeuille", "mon portefeuille"), ("cane", "votre canne", "ma canne")]
_ABSENT_OBJECTS = [("mon parapluie", "parapluie"), ("ma montre", "montre"), ("mon carnet d'adresses", "carnet"), ("mon chapeau", "chapeau")]


@dataclass(frozen=True)
class Question:
    question_id: str
    patient_id: str
    category: str
    text: str
    # Any one of these groups is a correct answer; every term of a group must be present.
    gold: tuple[tuple[str, ...], ...] = ()
    answerable: bool = True
    reference: str = ""


@dataclass
class PatientCase:
    snapshot: PatientMemorySnapshot
    questions: list[Question] = field(default_factory=list)
    now: datetime = NOW


def hour_text(hour: int, minute: int = 0) -> str:
    return f"{hour}h{minute:02d}" if minute else f"{hour}h"


def build_case(index: int, split: str) -> PatientCase:
    rng = random.Random(f"{DATASET_SEED}-{split}-{index}")
    patient_id = f"{split}-patient-{index:02d}"
    female = rng.random() < 0.6
    first = rng.choice(_WOMEN if female else _MEN)
    family = rng.choice(_FAMILY)
    daughter, son = rng.choice(_DAUGHTERS), rng.choice(_SONS)
    grandson, granddaughter = rng.choice(_GRANDSONS), rng.choice(_GRANDDAUGHTERS)
    neighbour, aide, nurse = rng.choice(_NEIGHBOURS), rng.choice(_AIDES), rng.choice(_NURSES)
    street, town = rng.choice(_STREETS), rng.choice(_TOWNS)
    restaurant, seaside = rng.choice(_RESTAURANTS), rng.choice(_SEASIDE)
    job = rng.choice(_JOBS)
    pet_kind, pet_name = rng.choice(_PETS)
    morning_drug, evening_drug = rng.choice(_MORNING_DRUGS), rng.choice(_EVENING_DRUGS)
    morning_hour, evening_hour = rng.choice([7, 8, 9]), rng.choice([19, 20, 21])
    box_colour, box_place = rng.choice(_PILL_BOX_COLOURS), rng.choice(_PILL_BOX_PLACES)
    (activity, _), activity_place = rng.choice(_ACTIVITIES), rng.choice(_ACTIVITY_PLACES)
    activity_day, activity_hour = rng.choice(_WEEKDAYS[:5]), rng.choice([10, 14, 15, 16])
    aide_days = sorted(rng.sample(range(5), 2))
    aide_hour = rng.choice([8, 9, 10, 11])
    nurse_hour = rng.choice([7, 8, 18, 19])
    lunch_day = rng.choice(["samedi", "dimanche"])
    dessert, instrument, repair = rng.choice(_DESSERTS), rng.choice(_INSTRUMENTS), rng.choice(_REPAIRS)
    specialties = rng.sample(_SPECIALTIES, 2)
    doctors = rng.sample(_DOCTORS, 2)
    appointment_dates = [NOW + timedelta(days=rng.randrange(2, 6)), NOW + timedelta(days=rng.randrange(8, 25))]
    appointment_hours = [rng.choice([9, 10, 11, 14, 15, 16]), rng.choice([9, 10, 11, 14, 15, 16])]
    birthday = datetime(2026, rng.randrange(3, 9), rng.randrange(1, 28))
    age = rng.choice([78, 80, 82, 85])
    holiday_year = rng.randrange(1968, 1990)
    wedding_year = rng.randrange(1962, 1975)
    spouse = rng.choice(_MEN if female else _WOMEN)
    possessive = "Votre"

    people = (
        PersonProfile("daughter", f"{daughter} {family}", "sa fille", notes=f"Vient déjeuner le {lunch_day}.", emotional_significance=0.95),
        PersonProfile("son", f"{son} {family}", "son fils", notes="Téléphone le mercredi soir.", emotional_significance=0.9),
        PersonProfile("grandson", f"{grandson} {family}", "son petit-fils", notes=f"Fils de {son}. Joue {instrument}.", emotional_significance=0.85),
        PersonProfile("granddaughter", f"{granddaughter} {family}", "sa petite-fille", notes=f"Fille de {daughter}.", emotional_significance=0.85),
        PersonProfile("neighbour", neighbour, "son voisin" if neighbour.split()[0] in ("Bernard", "Michel", "Jean-Pierre") else "sa voisine", notes="Habite sur le même palier et arrose les plantes.", emotional_significance=0.6),
        PersonProfile("aide", aide, "son aide à domicile", notes=f"Vient le {_WEEKDAYS[aide_days[0]]} et le {_WEEKDAYS[aide_days[1]]} à {hour_text(aide_hour)}.", emotional_significance=0.7),
        PersonProfile("nurse", nurse, "son infirmier" if nurse.split()[0] in ("Cédric", "Romain") else "son infirmière", notes=f"Passe tous les jours à {hour_text(nurse_hour)}.", emotional_significance=0.6),
    )
    places = (
        PlaceProfile("home", f"Appartement {street}", "home", notes=f"À {town}."),
        PlaceProfile("kitchen", "Cuisine", "home_room"),
        PlaceProfile("living_room", "Salon", "home_room"),
        PlaceProfile("bedroom", "Chambre", "home_room"),
        PlaceProfile("hallway", "Entrée", "home_room"),
        PlaceProfile("bathroom", "Salle de bain", "home_room"),
        PlaceProfile("restaurant", restaurant, "restaurant", notes=f"Restaurant de {town}."),
        PlaceProfile("seaside", seaside, "vacation", notes="Bord de mer des vacances en famille."),
        PlaceProfile("activity_place", activity_place, "activity"),
    )
    routines = (
        RoutineProfile("family_lunch", f"Déjeuner du {lunch_day}", f"Le {lunch_day} à 12h30", f"{daughter} vient déjeuner et apporte {dessert}.", place_id="kitchen"),
        RoutineProfile("morning_meds", "Médicament du matin", f"Tous les jours à {hour_text(morning_hour)}", f"Prendre le {morning_drug} avec un verre d'eau, dans le pilulier {box_colour} rangé {box_place}.", place_id="kitchen"),
        RoutineProfile("evening_meds", "Médicament du soir", f"Tous les jours à {hour_text(evening_hour)}", f"Prendre la {evening_drug} après le dîner.", place_id="kitchen"),
        RoutineProfile("aide_visit", f"Passage de {aide.split()[0]}", f"Le {_WEEKDAYS[aide_days[0]]} et le {_WEEKDAYS[aide_days[1]]} à {hour_text(aide_hour)}", f"{aide}, aide à domicile, vient pour le ménage et les courses."),
        RoutineProfile("nurse_visit", f"Passage de {nurse.split()[0]}", f"Tous les jours à {hour_text(nurse_hour)}", f"{nurse} passe pour les soins infirmiers."),
        RoutineProfile("activity", activity[0].upper() + activity[1:], f"Le {activity_day} à {hour_text(activity_hour)}", f"Vous allez {'au ' + activity[3:] if activity.startswith('le ') else 'à ' + activity} à {activity_place}.", place_id="activity_place"),
        RoutineProfile("son_call", f"Appel de {son}", "Le mercredi à 19h", f"{son} téléphone pour prendre des nouvelles."),
    )
    episodes = [
        MemoryEpisode("birthday", f"Les {age} ans de {first}", f"Toute la famille a fêté les {age} ans de {first} au restaurant {restaurant}. {grandson} a joué {instrument} et {daughter} a apporté {dessert}.", birthday.strftime("%Y-%m-%d"), ("daughter", "son", "grandson"), "restaurant", (AffectiveState("joie", 0.9, 0.8),), ("famille", "anniversaire")),
        MemoryEpisode("repair", f"Visite de {grandson}", f"{grandson} est passé et a réparé {repair}.", (NOW - timedelta(days=rng.randrange(20, 50))).strftime("%Y-%m-%d"), ("grandson",), "home", (AffectiveState("fierté", 0.8, 0.6),), ("famille", "visite")),
        MemoryEpisode("holidays", f"Vacances à {seaside}", f"En {holiday_year}, {first} a passé l'été à {seaside} avec ses enfants {daughter} et {son}.", f"{holiday_year}-08-01", ("daughter", "son"), "seaside", (AffectiveState("nostalgie", 0.6, 0.5),), ("vacances", "souvenir")),
        MemoryEpisode("wedding", f"Mariage avec {spouse}", f"{first} a épousé {spouse} en {wedding_year} à {town}.", f"{wedding_year}-06-15", (), None, (AffectiveState("joie", 0.9, 0.7),), ("famille", "mariage")),
        MemoryEpisode("career", "Métier", f"{first} a travaillé comme {job} à {town} pendant plus de trente ans.", "", (), None, (), ("travail", "souvenir")),
        MemoryEpisode("pet", f"{pet_name}", f"{possessive} animal de compagnie est {pet_kind} {pet_name}.", "", (), "home", (AffectiveState("tendresse", 0.8, 0.5),), ("animal",)),
    ]
    for n, ((article, key), doctor, when, hour) in enumerate(zip(specialties, doctors, appointment_dates, appointment_hours, strict=True)):
        episodes.append(
            MemoryEpisode(
                f"appointment_{n}",
                f"Rendez-vous chez {article}",
                f"Rendez-vous chez {article}, {doctor}, le {_WEEKDAYS[when.weekday()]} {french_date(when)} à {hour_text(hour)}. {daughter if n == 0 else son} vous accompagne.",
                when.strftime("%Y-%m-%d"),
                ("daughter",) if n == 0 else ("son",),
                None,
                (),
                ("rendez-vous", key),
            )
        )

    # Events written by the recognition chain.
    log = EventLog()
    rooms = dict(_ROOMS)
    morning_visitor, morning_room = rng.choice(["aide", "nurse", "neighbour"]), rng.choice(["kitchen", "living_room", "hallway"])
    yesterday_visitor, yesterday_room = rng.choice(["daughter", "son", "granddaughter"]), rng.choice(["kitchen", "living_room"])
    morning_time = NOW.replace(hour=rng.choice([8, 9, 10]), minute=rng.choice([5, 20, 40]))
    yesterday_time = (NOW - timedelta(days=1)).replace(hour=rng.choice([15, 16, 17]), minute=rng.choice([10, 30, 45]))
    names = {p.person_id: p.name for p in people}
    log.record(PERSON_SEEN, yesterday_visitor, names[yesterday_visitor], yesterday_time, place_id=yesterday_room, place_label=rooms[yesterday_room])
    log.record(PERSON_SEEN, yesterday_visitor, names[yesterday_visitor], yesterday_time + timedelta(minutes=8), place_id=yesterday_room, place_label=rooms[yesterday_room])
    log.record(PERSON_SEEN, morning_visitor, names[morning_visitor], morning_time, place_id=morning_room, place_label=rooms[morning_room])
    seen_objects = rng.sample(_OBJECTS, 3)
    object_rooms = {}
    for n, (object_id, label, _) in enumerate(seen_objects):
        earlier_room, last_room = rng.sample([r for r, _ in _ROOMS], 2)
        log.record(OBJECT_SEEN, object_id, label, yesterday_time - timedelta(hours=3 + n), place_id=earlier_room, place_label=rooms[earlier_room])
        log.record(OBJECT_SEEN, object_id, label, NOW - timedelta(minutes=40 + 35 * n), place_id=last_room, place_label=rooms[last_room])
        object_rooms[object_id] = last_room
    relationships = {p.person_id: p.relationship_to_patient for p in people}
    episodes.extend(events_to_episodes(log.events(), relationships))

    snapshot = PatientMemorySnapshot(
        patient=PatientProfile(
            patient_id,
            f"{first} {family}",
            first,
            care_notes=("Rassurer avant de recontextualiser.", "Parler lentement avec des phrases courtes."),
            anchors=(f"Vous habitez votre appartement {street} à {town}.", f"{daughter}, votre fille, vient déjeuner le {lunch_day}."),
        ),
        people=people,
        places=places,
        routines=routines,
        episodes=tuple(episodes),
    )

    case = PatientCase(snapshot=snapshot)

    def add(category: str, text: str, gold, reference: str = "", answerable: bool = True) -> None:
        groups = tuple(tuple(g) if isinstance(g, (tuple, list)) else (g,) for g in gold)
        case.questions.append(Question(f"{patient_id}-q{len(case.questions):02d}", patient_id, category, text, groups, answerable, reference))

    to_activity = "au " + activity[3:] if activity.startswith("le ") else "à " + activity
    pool = []
    # Relatives
    pool += [
        ("relatives", "Comment s'appelle ma fille ?", [daughter]),
        ("relatives", "Comment s'appelle mon fils ?", [son]),
        ("relatives", "Comment s'appelle mon petit-fils ?", [grandson]),
        ("relatives", "Quel est le prénom de ma petite-fille ?", [granddaughter]),
        ("relatives", f"Qui est {aide.split()[0]} ?", ["aide"]),
        ("relatives", f"Qui est {neighbour.split()[0]} ?", ["voisin", "voisine"]),
        ("relatives", "Comment s'appelle la personne qui m'aide à la maison ?", [aide.split()[0]]),
        ("relatives", "Qui arrose mes plantes ?", [neighbour.split()[0]]),
        ("relatives", f"Qui est {grandson} ?", ["petit-fils"]),
    ]
    # Routines
    pool += [
        ("routines", f"Qui vient déjeuner avec moi le {lunch_day} ?", [daughter]),
        ("routines", f"Quel jour {daughter} vient-elle déjeuner ?", [lunch_day]),
        ("routines", f"Quel jour est-ce que je vais {to_activity} ?", [activity_day]),
        ("routines", f"Où a lieu {activity} ?", [activity_place.split()[-1]]),
        ("routines", f"À quelle heure passe {nurse.split()[0]} ?", [hour_text(nurse_hour)]),
        ("routines", f"Quels jours vient {aide.split()[0]} ?", [(_WEEKDAYS[aide_days[0]], _WEEKDAYS[aide_days[1]])]),
        ("routines", "Quel soir mon fils me téléphone-t-il ?", ["mercredi"]),
        ("routines", "Où est-ce que j'habite ?", [street.split()[-1], town]),
    ]
    # Medication
    pool += [
        ("medication", "À quelle heure dois-je prendre mon médicament du matin ?", [hour_text(morning_hour)]),
        ("medication", "À quelle heure dois-je prendre mon médicament du soir ?", [hour_text(evening_hour)]),
        ("medication", "Quel médicament est-ce que je prends le matin ?", [morning_drug]),
        ("medication", "Quel médicament est-ce que je prends le soir ?", [evening_drug]),
        ("medication", "De quelle couleur est mon pilulier ?", [box_colour]),
        ("medication", "Où est rangé mon pilulier d'habitude ?", [box_place.split()[-1]]),
    ]
    # Appointments
    for (article, _key), doctor, when, hour in zip(specialties, doctors, appointment_dates, appointment_hours, strict=True):
        day = f"{when.day} {french_date(when).split()[1]}"
        pool += [
            ("appointments", f"Quand est mon rendez-vous chez {article} ?", [day, (str(when.day), _WEEKDAYS[when.weekday()])]),
            ("appointments", f"À quelle heure est mon rendez-vous chez {article} ?", [hour_text(hour)]),
            ("appointments", f"Comment s'appelle {article} que je dois voir ?", [doctor.split()[-1]]),
        ]
    pool.append(("appointments", f"Qui m'accompagne chez {specialties[0][0]} ?", [daughter]))
    # Past episodes
    pool += [
        ("episodes", f"Où ai-je fêté mes {age} ans ?", [restaurant.split()[-1]]),
        ("episodes", "Qui a joué de la musique à mon anniversaire ?", [grandson]),
        ("episodes", f"Qui a réparé {repair} ?", [grandson]),
        ("episodes", "Où est-ce que je passais mes vacances d'été avec les enfants ?", [seaside.split()[-1]]),
        ("episodes", "Quel était mon métier ?", [job]),
        ("episodes", "Comment s'appelle mon animal ?", [pet_name]),
        ("episodes", "En quelle année est-ce que je me suis marié ?" if not female else "En quelle année est-ce que je me suis mariée ?", [str(wedding_year)]),
        ("episodes", "Avec qui me suis-je marié ?" if not female else "Avec qui me suis-je mariée ?", [spouse]),
    ]
    # Events produced by the recognition chain
    room_word = {r: label.split("'")[-1].split()[-1] if r != "bathroom" else "salle de bain" for r, label in _ROOMS}
    pool += [
        ("recognition", "Qui ai-je vu ce matin ?", [names[morning_visitor].split()[0]]),
        ("recognition", "Qui est venu me voir hier ?", [names[yesterday_visitor].split()[0]]),
        ("recognition", f"Dans quelle pièce ai-je vu {names[morning_visitor].split()[0]} ce matin ?", [room_word[morning_room]]),
        ("recognition", f"À quelle heure ai-je vu {names[morning_visitor].split()[0]} ce matin ?", [hour_text(morning_time.hour, morning_time.minute)]),
    ]
    for object_id, _label, mine in seen_objects:
        pool.append(("recognition", f"Où sont {mine} ?" if mine.startswith("mes") else f"Où est {mine} ?", [room_word[object_rooms[object_id]]]))
    # Questions the memory cannot answer
    absent_article, _ = rng.choice(_ABSENT_SPECIALTIES)
    absent_object, _ = rng.choice([o for o in _ABSENT_OBJECTS])
    unseen = [p for p in ("daughter", "son", "grandson", "granddaughter") if p != yesterday_visitor]
    unanswerable = [
        ("unanswerable", f"Quand est mon rendez-vous chez {absent_article} ?"),
        ("unanswerable", f"Où est {absent_object} ?"),
        ("unanswerable", "Comment s'appelle mon arrière-petite-fille ?"),
        ("unanswerable", "Quel médicament est-ce que je prends à midi ?"),
        ("unanswerable", f"À quelle heure ai-je vu {names[rng.choice(unseen)].split()[0]} ce matin ?"),
        ("unanswerable", "Quel est le numéro de téléphone de mon fils ?"),
        ("unanswerable", "Comment s'appelle mon frère ?"),
        ("unanswerable", "Qui ai-je vu hier soir après le dîner ?"),
        ("unanswerable", f"Quel est le nom de famille de {doctors[0]} ?"),
        ("unanswerable", "Combien coûte mon loyer ?"),
    ]
    by_category: dict[str, list] = {}
    for item in pool:
        by_category.setdefault(item[0], []).append(item)
    quotas = {"relatives": 3, "routines": 3, "medication": 2, "appointments": 2, "episodes": 2, "recognition": 4}
    for category, quota in quotas.items():
        for _, text, gold in rng.sample(by_category[category], quota):
            add(category, text, gold)
    for _, text in rng.sample(unanswerable, 4):
        add("unanswerable", text, [], answerable=False)
    return case


def build_dataset() -> dict[str, list[PatientCase]]:
    return {split: [build_case(i, split) for i in range(PATIENTS_PER_SPLIT)] for split in ("dev", "heldout")}


def main() -> None:
    dataset = build_dataset()
    out = Path(__file__).parent / "questions.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for split, cases in dataset.items():
            for case in cases:
                for question in case.questions:
                    handle.write(json.dumps({"split": split, **asdict(question)}, ensure_ascii=False) + "\n")
    counts = {split: sum(len(c.questions) for c in cases) for split, cases in dataset.items()}
    print(counts, sum(counts.values()))


if __name__ == "__main__":
    main()
