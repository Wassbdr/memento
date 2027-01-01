"""`memento`: enrol people and places, run on a device, ask a question."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from memento.app import DEFAULT_HOME, DEFAULT_LLM_MODEL


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memento", description="Assistant de mémoire local : voix, graphe personnel, reconnaissance.")
    parser.add_argument("--home", default=os.getenv("MEMENTO_HOME", DEFAULT_HOME), help="dossier des données locales")
    parser.add_argument("--llm-model", default=os.getenv("MEMENTO_LLM_MODEL", DEFAULT_LLM_MODEL))
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="créer le dossier de données")
    init.add_argument("--demo", action="store_true", help="famille fictive, portraits de synthèse et pièces de démonstration")
    init.add_argument("--snapshot", type=Path, help="graphe personnel au format JSON")

    enrol = sub.add_parser("enrol", help="enrôler une personne consentante, une pièce ou un objet")
    enrol.add_argument("kind", choices=("person", "place", "object"))
    enrol.add_argument("--id", required=True)
    enrol.add_argument("--name", required=True, help="nom de la personne ou libellé (« la cuisine », « vos clés »)")
    enrol.add_argument("--relationship", default="", help="lien avec le patient, par exemple « son petit-fils »")
    enrol.add_argument("--consent-by", default="", help="personne qui a donné son consentement (obligatoire pour person)")
    enrol.add_argument("photos", nargs="+", type=Path, help="3 à 5 photos")

    photos = sub.add_parser("demo-photos", help="écrire les portraits de synthèse et les images de démonstration dans un dossier")
    photos.add_argument("directory", type=Path)

    sub.add_parser("people", help="lister les personnes enrôlées")
    delete = sub.add_parser("delete-person", help="effacer une personne : gabarits, journal et graphe")
    delete.add_argument("person_id")
    log = sub.add_parser("log", help="journal local des reconnaissances")
    log.add_argument("--since", help="date ISO, par exemple 2026-11-30")

    ask = sub.add_parser("ask", help="poser une question en texte")
    ask.add_argument("question")
    ask.add_argument("--now", help="date et heure ISO de référence")
    ask.add_argument("--speak", metavar="WAV", type=Path, help="écrire la réponse parlée dans ce fichier")
    ask.add_argument("--tts", choices=("kokoro", "piper"), default="kokoro")

    run = sub.add_parser("run", help="lancer l'assistant sur un appareil")
    run.add_argument("--device", choices=("webcam", "replay", "bridge"), default="webcam")
    run.add_argument("--video", help="replay : fichier vidéo, dossier d'images ou « demo »")
    run.add_argument("--audio", type=Path, help="replay : fichier WAV avec les questions")
    run.add_argument("--output-dir", type=Path, help="replay : dossier des réponses audio")
    run.add_argument("--fps", type=float, default=2.0)
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8765)
    run.add_argument("--token", default=os.getenv("MEMENTO_BRIDGE_TOKEN"))
    run.add_argument("--stt-model", default="small")
    run.add_argument("--tts", choices=("kokoro", "piper", "none"), default="kokoro")
    run.add_argument("--no-voice", action="store_true", help="vision seule, sans micro ni synthèse")
    run.add_argument("--max-frames", type=int)
    return parser


def _images(paths: list[Path]):
    import cv2

    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"image illisible : {path}")
        images.append(image)
    return images


def _open(args):
    from memento.app import Memento, ollama_generate

    return Memento.open(args.home, generate=ollama_generate(args.llm_model))


def _init(args) -> int:
    from memento.app import Memento

    snapshot = None
    if args.demo:
        from memento.demo.fictional import build_fictional_snapshot

        snapshot = build_fictional_snapshot()
    elif args.snapshot:
        from memento.runtime.bootstrap import load_snapshot_from_json_file

        snapshot = load_snapshot_from_json_file(args.snapshot)
    memento = Memento(args.home, snapshot=snapshot)
    if args.demo:
        from memento.demo import scenes

        for person in memento.snapshot.people:
            memento.enrol_person(
                person.person_id,
                person.name,
                person.relationship_to_patient,
                scenes.face_views(person.person_id, 4),
                consent_given_by=f"{person.name} (personnage fictif)",
            )
        for room, label in scenes.ROOMS.items():
            memento.enrol_place(room, label, [scenes.room_image(room, seed=100 + i) for i in range(3)])
        for name, label in scenes.OBJECTS.items():
            memento.enrol_object(name, label, [scenes.object_image(name, seed=100 + i) for i in range(3)])
    print(f"{memento.home} : {len(memento.snapshot.people)} personnes dans le graphe")
    memento.close()
    return 0


def _demo_photos(directory: Path) -> int:
    import cv2

    from memento.demo import scenes

    directory.mkdir(parents=True, exist_ok=True)
    groups = {name: scenes.face_views(name, 4) for name in ("daughter", "son", "grandson", "neighbour", "aide", "stranger_1")}
    groups |= {room: [scenes.room_image(room, seed=100 + i) for i in range(3)] for room in scenes.ROOMS}
    groups |= {name: [scenes.object_image(name, seed=100 + i) for i in range(3)] for name in scenes.OBJECTS}
    for name, images in groups.items():
        for index, image in enumerate(images, start=1):
            cv2.imwrite(str(directory / f"{name}_{index}.jpg"), image)
    print(f"{sum(len(v) for v in groups.values())} images de synthèse dans {directory}")
    return 0


def _run(args) -> int:
    from memento.device import open_device
    from memento.runner import Runner

    memento = _open(args)
    options: dict = {}
    if args.device == "replay":
        video = args.video
        if video == "demo":
            from memento.demo import scenes

            video = [frame for frame, _ in scenes.demo_frames()]
        start = datetime.now().replace(hour=9, minute=0, second=0, microsecond=0).timestamp()
        options = {"video": video, "audio": args.audio, "fps": args.fps, "output_dir": args.output_dir, "start_time": start}
    elif args.device == "webcam":
        options = {"fps": args.fps, "audio": not args.no_voice}
    else:
        options = {"host": args.host, "port": args.port, "token": args.token, "fps": args.fps}
        print(f"en attente d'un appareil sur ws://{args.host}:{args.port}", file=sys.stderr)
    device = open_device(args.device, **options)
    transcribe = speech = None
    if not args.no_voice:
        from memento.audio.fast import FastTranscriber, open_speech

        if device.audio_in is not None:
            transcribe = FastTranscriber(args.stt_model).transcribe
        if args.tts != "none":
            speech = open_speech(args.tts)
    runner = Runner(memento, device, transcribe=transcribe, speech=speech, on_event=lambda kind, text: print(f"[{kind}] {text}", flush=True))
    try:
        report = runner.run(max_frames=args.max_frames, sequential=args.device == "replay")
    finally:
        device.close()
        memento.close()
    print(json.dumps({"frames": report.frames, "whispers": report.whispers, "questions": len(report.utterances)}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    from memento.app import OllamaUnavailable

    try:
        return _main(argv)
    except OllamaUnavailable as error:
        raise SystemExit(str(error)) from None


def _main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    args = _parser().parse_args(argv)
    if args.command == "init":
        return _init(args)
    if args.command == "run":
        return _run(args)
    if args.command == "demo-photos":
        return _demo_photos(args.directory)
    memento = _open(args)
    try:
        if args.command == "enrol":
            images = _images(args.photos)
            if args.kind == "person":
                if not args.consent_by.strip():
                    raise SystemExit("--consent-by est obligatoire : seules les personnes consentantes sont enrôlées")
                if not 3 <= len(images) <= 5:
                    raise SystemExit("il faut 3 à 5 photos par personne")
                used = memento.enrol_person(args.id, args.name, args.relationship, images, consent_given_by=args.consent_by)
                print(f"{args.name} : {used} photos utilisables sur {len(images)}")
            elif args.kind == "place":
                memento.enrol_place(args.id, args.name, images)
            else:
                memento.enrol_object(args.id, args.name, images)
        elif args.command == "people":
            for person in memento.people():
                print(f"{person['person_id']}\t{person['name']}\t{person['relationship']}\t{person['photos']} gabarits")
        elif args.command == "delete-person":
            removed = memento.delete_person(args.person_id)
            print("effacé" if removed else "personne inconnue du registre")
            return 0 if removed else 1
        elif args.command == "log":
            since = datetime.fromisoformat(args.since) if args.since else None
            for event in memento.recognition_log(since=since):
                print(json.dumps(event, ensure_ascii=False, default=str))
        elif args.command == "ask":
            answer = memento.ask(args.question, now=datetime.fromisoformat(args.now) if args.now else None)
            print(answer.text)
            if args.speak:
                import numpy as np

                from memento.audio.fast import open_speech, split_sentences
                from memento.device import write_wav

                speech = open_speech(args.tts)
                parts = [speech.synthesize(sentence) for sentence in split_sentences(answer.text)]
                write_wav(args.speak, np.concatenate([samples for samples, _ in parts]), parts[0][1])
    finally:
        memento.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
