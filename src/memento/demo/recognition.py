"""Enrol the fictitious family and home of the demo into the recognition chain."""

from __future__ import annotations

from memento.memory import PatientMemorySnapshot

from . import scenes


def enrol_demo_family(engine, snapshot: PatientMemorySnapshot, *, photos: int = 4):
    """Gallery with every relative of the fictitious patient, from synthetic portraits."""

    from memento.vision import FaceGallery

    gallery = FaceGallery()
    for person in snapshot.people:
        observations = [engine.observe(view) for view in scenes.face_views(person.person_id, photos)]
        gallery.enrol(
            person.person_id,
            person.name,
            person.relationship_to_patient,
            [o.embedding for o in observations if o is not None],
            consent_given_by=f"{person.name} (personnage fictif)",
        )
    return gallery


def enrol_demo_scene(embedder, *, photos: int = 3):
    """Rooms and personal objects of the fictitious home."""

    from memento.vision import OBJECT, PLACE, SceneGallery

    gallery = SceneGallery()
    for room, label in scenes.ROOMS.items():
        gallery.enrol(room, label, PLACE, embedder.embed_many([scenes.room_image(room, seed=100 + i) for i in range(photos)]))
    for name, label in scenes.OBJECTS.items():
        gallery.enrol(name, label, OBJECT, embedder.embed_many([scenes.object_image(name, seed=100 + i) for i in range(photos)]))
    return gallery
