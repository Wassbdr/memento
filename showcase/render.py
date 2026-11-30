"""Render demo.mp4, demo.gif, poster.png and showcase.json from the recorded run and the benchmark results.

Inputs: showcase/run/run.json (showcase/record.py) and bench/results/*.json. Camera frames are regenerated
from the seeded synthetic scenes of `memento.demo.scenes`; portraits are synthetic (see
src/memento/demo/assets/faces/SOURCE.md).

    uv run python showcase/render.py
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "showcase"
RESULTS = ROOT / "bench" / "results"
SIZE = (1280, 720)
BG, PANEL, FG, MUTED, ACCENT, GOOD, BAD = "#0f172a", "#1e293b", "#e2e8f0", "#94a3b8", "#f59e0b", "#34d399", "#f87171"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FPS = 4


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size)


def _load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.text((40, 24), "Memento", font=font(30, True), fill=ACCENT)
    draw.text((225, 32), title, font=font(22), fill=FG)
    if subtitle:
        draw.text((40, 684), subtitle, font=font(15), fill=MUTED)
    return image, draw


def _panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], heading: str) -> None:
    draw.rounded_rectangle(box, 14, fill=PANEL)
    draw.text((box[0] + 18, box[1] + 12), heading, font=font(16, True), fill=MUTED)


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, *, width: int, size: int = 20, fill: str = FG, bold: bool = False) -> int:
    x, y = xy
    for line in textwrap.wrap(text, width) or [""]:
        draw.text((x, y), line, font=font(size, bold), fill=fill)
        y += int(size * 1.4)
    return y


def camera_frame(frame: np.ndarray, state: dict, events: list[str], whisper: str | None) -> Image.Image:
    image, draw = _canvas("chaîne de reconnaissance, relecture à 2 images/s", "Visages de synthèse, proches fictifs. Aucune image n'est enregistrée : seuls les événements le sont.")
    scale = 1.2
    view = Image.fromarray(cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2RGB))
    origin = (40, 84)
    image.paste(view, origin)
    for face in state["faces"]:
        x, y, w, h = (v * scale for v in face["box"])
        known = face["name"] is not None
        colour = GOOD if known else MUTED
        box = (origin[0] + x, origin[1] + y, origin[0] + x + w, origin[1] + y + h)
        draw.rectangle(box, outline=colour, width=4)
        label = face["name"] if known else "personne inconnue"
        draw.rectangle((box[0], box[1] - 30, box[0] + 13 * len(label) + 16, box[1]), fill=colour)
        draw.text((box[0] + 8, box[1] - 27), label, font=font(19, True), fill=BG)
    _panel(draw, (840, 84, 1240, 250), "CONTEXTE")
    _text(draw, (858, 120), f"Lieu : {state['place'] or 'non reconnu'}", width=34)
    _text(draw, (858, 152), "Objets : " + (", ".join(state["objects"]) or "aucun"), width=34)
    _text(draw, (858, 204), f"{state['ms']:.0f} ms pour cette image (CPU)", width=40, size=16, fill=MUTED)
    _panel(draw, (840, 266, 1240, 470), "ÉVÉNEMENTS ÉCRITS DANS LA MÉMOIRE")
    y = 302
    for line in events[-5:]:
        y = _text(draw, (858, y), line, width=40, size=16)
    _panel(draw, (840, 486, 1240, 660), "CHUCHOTEMENT")
    if whisper:
        _text(draw, (858, 526), f"« {whisper} »", width=26, size=24, fill=ACCENT, bold=True)
    elif any(f["name"] is None for f in state["faces"]):
        _text(draw, (858, 526), "Personne non enrôlée : aucun nom, aucun chuchotement.", width=30, size=19, fill=MUTED)
    return image


def turn_frame(turn: dict, phase: int) -> Image.Image:
    image, draw = _canvas("question parlée, réponse parlée", f"STT {turn['stt']:.2f} s, réponse {turn['answer_stage']:.2f} s, synthèse {turn['tts']:.2f} s. Mesures CPU de ce run.")
    _panel(draw, (40, 84, 1240, 220), "QUESTION ENTENDUE (faster-whisper)")
    _text(draw, (60, 126), f"« {turn['heard']} »", width=70, size=30, bold=True)
    if phase >= 1:
        _panel(draw, (40, 240, 1240, 420), "FAITS RETENUS DANS LA MÉMOIRE")
        y = 278
        for fact in turn["facts"] or ["Aucun fait ne répond à la question."]:
            y = _text(draw, (60, y), "• " + fact, width=110, size=18, fill=FG if turn["facts"] else MUTED)
            if y > 390:
                break
    if phase >= 2:
        _panel(draw, (40, 440, 1240, 660), "RÉPONSE PARLÉE" + (" (ABSTENTION)" if turn["abstained"] else ""))
        _text(draw, (60, 482), f"« {turn['answer']} »", width=70, size=28, fill=ACCENT, bold=True)
        draw.text((60, 618), f"Premier son après {turn['first_audio']:.2f} s, fin de la réponse après {turn['round_trip']:.2f} s", font=font(18), fill=MUTED)
    return image


def _pct(value: float) -> str:
    return f"{100 * value:.1f} %".replace(".", ",")


def _bars(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], heading: str, rows: list[tuple[str, float, str]], *, lower_is_better: bool, top: float, best: int = 0) -> None:
    _panel(draw, box, heading)
    x0, y = box[0] + 18, box[1] + 50
    width = box[2] - box[0] - 36
    for index, (label, value, shown) in enumerate(rows):
        draw.text((x0, y), label, font=font(15, index == 0), fill=FG)
        draw.text((box[2] - 18 - draw.textlength(shown, font=font(15, True)), y), shown, font=font(15, True), fill=FG)
        colour = (GOOD if index == best else MUTED) if not lower_is_better else (GOOD if index == best else BAD)
        draw.rounded_rectangle((x0, y + 22, x0 + width, y + 34), 5, fill=BG)
        draw.rounded_rectangle((x0, y + 22, x0 + max(int(width * min(value / top, 1.0)), 4), y + 34), 5, fill=colour)
        y += 50


def poster(path: Path, run: dict) -> None:
    qa, face, voice, face_latency = _load("memory_qa_heldout.json"), _load("face_openset.json"), _load("latency_voice.json"), _load("latency_face.json")
    image, draw = _canvas("mémoire parlée et reconnaissance des proches, en local sur CPU", "Mesures sur jeux tenus à l'écart, 8 vCPU sans GPU. Commandes et intervalles de confiance dans le README.")
    names = {"memento": "Memento", "vector_rag": "RAG vectoriel", "full_context": "Contexte complet", "mem0": "Mem0", "memento_v1": "Memento v1"}
    if qa:
        systems = [s for s in names if s in qa["systems"]]
        _bars(draw, (40, 84, 430, 84 + 60 + 50 * len(systems)), "QA MÉMOIRE : RÉPONSES JUSTES", [(names[s], qa["systems"][s]["accuracy"]["value"], _pct(qa["systems"][s]["accuracy"]["value"])) for s in systems], lower_is_better=False, top=1.0)
        _bars(draw, (445, 84, 835, 84 + 60 + 50 * len(systems)), "QA MÉMOIRE : RÉPONSES NON FONDÉES", [(names[s], qa["systems"][s]["unsupported_rate"]["value"], _pct(qa["systems"][s]["unsupported_rate"]["value"])) for s in systems], lower_is_better=True, top=0.4)
    if face:
        labels = {"memento": "Memento (YuNet + SFace)", "sface_plain": "SFace simple", "facenet": "facenet-pytorch", "dlib": "dlib", "insightface": "InsightFace (référence)"}
        rows = []
        for name in labels:
            entry = face["pipelines"].get(name, {}).get("heldout", {}).get("clean")
            if entry and "false_identification_at_memento_tar" in entry:
                value = entry["false_identification_at_memento_tar"]
                reached = value == value
                rows.append((labels[name], value if reached else 1.0, f"{100 * value:.2f} %".replace(".", ",") if reached else "TAR non atteint"))
        top = 0.006
        _bars(draw, (850, 84, 1240, 84 + 60 + 50 * len(rows)), "INCONNU NOMMÉ PROCHE, À TAR ÉGAL", rows, lower_is_better=True, top=top, best=min(range(len(rows)), key=lambda i: rows[i][1]))
    _panel(draw, (40, 420, 1240, 660), "LATENCE SUR CPU")
    lines = []
    if voice:
        for name, entry in voice["voices"].items():
            mos = voice.get("utmos22_strong", {}).get(name, {}).get("median")
            lines.append(f"Voix {name} : premier son {entry['first_audio_seconds']['median']:.2f} s, aller-retour {entry['round_trip_seconds']['median']:.2f} s (médianes)" + (f", UTMOS {mos:.2f}" if mos else ""))
        lines.append(f"dont transcription {voice['stt_seconds']['median']:.2f} s ({voice['stt']}) et réponse {voice['answer_seconds']['median']:.2f} s ({voice['llm']})")
    if face_latency:
        lines.append(f"Chaîne de reconnaissance : {face_latency['ms_per_frame']['median']:.0f} ms par image (médiane), {face_latency['ms_per_frame']['p90']:.0f} ms au 90e centile, {100 * face_latency['cpu_share_at_2_fps']:.0f} % d'un cœur à 2 images/s")
    lines.append("Tour 1 : Qwen3-TTS seul prenait 10,9 s sur un aller-retour de 15,4 s.")
    y = 462
    for line in lines:
        y = _text(draw, (60, y), line, width=105, size=20) + 6
    image.save(path)


def _existing_role(path: Path) -> str:
    """Keep the role already written in showcase.json across regenerations."""
    try:
        role = json.loads(path.read_text(encoding="utf-8")).get("role")
    except (OSError, ValueError):
        role = None
    return role if role and role != "TODO" else "Sole developer."


def video(run: dict) -> None:
    from memento.demo import scenes

    with tempfile.TemporaryDirectory() as tmp:
        index = 0

        def emit(image: Image.Image, repeat: int) -> None:
            nonlocal index
            for _ in range(repeat):
                image.save(Path(tmp) / f"f{index:04d}.png")
                index += 1

        events, whisper, whisper_left = [], None, 0
        for (frame, _), state in zip(scenes.demo_frames(), run["frames"], strict=True):
            events += [f"{e['kind']} : {e['label']}" for e in state["events"]]
            if state["whispers"]:
                whisper, whisper_left = state["whispers"][0], 5
            emit(camera_frame(frame, state, events, whisper if whisper_left > 0 else None), 2)
            whisper_left -= 1
        for turn in run["turns"]:
            emit(turn_frame(turn, 0), 5)
            emit(turn_frame(turn, 1), 5)
            emit(turn_frame(turn, 2), 14)
        poster(Path(tmp) / "poster.png", run)
        emit(Image.open(Path(tmp) / "poster.png"), 20)
        pattern = str(Path(tmp) / "f%04d.png")
        quiet = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern]
        subprocess.run([*quiet, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "24", str(OUT / "demo.mp4")], check=True)
        subprocess.run(
            [*quiet, "-vf", "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(OUT / "demo.gif")],
            check=True,
        )


def main() -> None:
    run = json.loads((OUT / "run" / "run.json").read_text(encoding="utf-8"))
    poster(OUT / "poster.png", run)
    video(run)
    from showcase_json import write_showcase_json

    write_showcase_json(OUT / "showcase.json", run, role=_existing_role(OUT / "showcase.json"))
    print(f"gif {(OUT / 'demo.gif').stat().st_size / 1e6:.2f} MB, poster {Image.open(OUT / 'poster.png').size}")


if __name__ == "__main__":
    main()
