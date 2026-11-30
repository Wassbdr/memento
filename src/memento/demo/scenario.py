"""The replay scenario behind the bridge, with a clock on every stage.

A relative walks in and Memento whispers the name once; the patient asks who that was, a person who is
not enrolled comes in, the patient asks who it is, where the keys are, and something memory does not
hold; the relative comes back and no second whisper is spoken.

The device side (`forward_device`, the reference adapter) plays the frames and the microphone in real
time and stamps them with the wall clock, as glasses would. The server side is the usual `Runner` on a
`BridgeServer`. Every duration below is wall-clock time across both sides of the WebSocket.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
import statistics
import threading
import time

import numpy as np

from memento.device.base import AudioChunk, Device, Frame

FPS = 2.0
CHUNK_SECONDS = 0.03
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Shot:
    """`seconds` of the same view: a room, who stands in it, what lies on the table."""

    seconds: float
    room: str
    face: str | None
    obj: str | None
    caption: str


@dataclass(frozen=True)
class Question:
    at: float  # seconds after the start of the scenario
    text: str


SHOTS: tuple[Shot, ...] = (
    Shot(3.0, "living_room", None, "keys", "Salon, les clés sont sur la table"),
    Shot(5.0, "living_room", "grandson", "keys", "Hugo, le petit-fils, entre"),
    Shot(8.0, "living_room", None, "keys", "Hugo est reparti"),
    Shot(9.0, "living_room", "stranger_1", "keys", "Une personne non enrôlée entre"),
    Shot(15.0, "living_room", None, "keys", "Le salon est vide"),
    Shot(5.0, "living_room", "grandson", "keys", "Hugo revient, dans le délai de silence"),
    Shot(2.0, "living_room", None, "keys", "Fin"),
)
QUESTIONS: tuple[Question, ...] = (
    Question(9.0, "Qui c'était ?"),
    Question(19.0, "Qui est-ce ?"),
    Question(27.0, "Où sont mes clés ?"),
    Question(34.0, "Où est mon passeport ?"),
)


def scenario_frames(shots: Sequence[Shot] = SHOTS, fps: float = FPS) -> list[tuple[np.ndarray, Shot]]:
    from memento.demo import scenes

    frames = []
    for shot in shots:
        for _ in range(round(shot.seconds * fps)):
            frames.append((scenes.compose_frame(shot.room, face=shot.face, obj=shot.obj, seed=len(frames)), shot))
    return frames


def scenario_audio(clips: Sequence[tuple[np.ndarray, int]], questions: Sequence[Question], seconds: float) -> tuple[np.ndarray, list[float]]:
    """One 16 kHz microphone track with each spoken question at its time. Returns it and where each question ends."""

    from memento.device.bridge import _resample

    track = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
    ends = []
    for (samples, rate), question in zip(clips, questions, strict=True):
        samples = _resample(np.asarray(samples, dtype=np.float32), rate, SAMPLE_RATE)
        voiced = np.flatnonzero(np.abs(samples) > 0.02)
        start = int(question.at * SAMPLE_RATE)
        track[start : start + len(samples)] = samples[: len(track) - start]
        ends.append(question.at + (voiced[-1] + 1 if len(voiced) else len(samples)) / SAMPLE_RATE)
    return track, ends


class _PacedFrames:
    def __init__(self, images: Sequence[np.ndarray], fps: float, origin: list[float], sent: list[float]) -> None:
        self._images, self._fps, self._origin, self._sent = images, fps, origin, sent

    def frames(self) -> Iterator[Frame]:
        for index, image in enumerate(self._images):
            time.sleep(max(self._origin[0] + index / self._fps - time.time(), 0.0))
            self._sent.append(time.time())
            yield Frame(image, self._sent[-1], index)

    def close(self) -> None:
        pass


class _PacedMicrophone:
    def __init__(self, track: np.ndarray, origin: list[float]) -> None:
        self._track, self._origin = track, origin

    def chunks(self) -> Iterator[AudioChunk]:
        size = int(CHUNK_SECONDS * SAMPLE_RATE)
        for offset in range(0, len(self._track), size):
            # A microphone delivers a chunk once its last sample is captured.
            time.sleep(max(self._origin[0] + (offset + size) / SAMPLE_RATE - time.time(), 0.0))
            yield AudioChunk(self._track[offset : offset + size], SAMPLE_RATE, self._origin[0] + offset / SAMPLE_RATE)

    def close(self) -> None:
        pass


class _Speaker:
    def __init__(self) -> None:
        self.packets: list[tuple[float, int, int]] = []  # arrival time, samples, sample rate

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        self.packets.append((time.time(), len(samples), sample_rate))

    def close(self) -> None:
        pass


class _Display:
    def __init__(self) -> None:
        self.shown: list[tuple[float, str]] = []

    def show_text(self, text: str, *, seconds: float = 4.0) -> None:
        self.shown.append((time.time(), text))


@dataclass
class Spoken:
    """One thing Memento said, with the wall-clock time of each step."""

    kind: str  # "whisper" or "answer"
    text: str
    trigger: float  # first frame with the person captured, or last voiced microphone sample
    question: str = ""
    heard: str = ""
    abstained: bool = False
    stages: dict[str, float] = field(default_factory=dict)  # seconds per stage, in order
    total: float = 0.0  # trigger to the first speaker samples on the device


@dataclass
class ScenarioRun:
    spoken: list[Spoken]
    whispers: list[str]
    frames_sent: int
    frames_processed: int
    frame_bridge_ms: list[float]
    frame_chain_ms: list[float]
    frame_bytes: int
    audio_bytes: int
    speaker_packets: list[tuple[float, int, int]]
    timeline: list[tuple[float, str, str]]  # seconds from the start, kind, text
    seconds: float

    def summary(self) -> dict:
        def med(values):
            return round(statistics.median(values), 3) if values else None

        answers = [s for s in self.spoken if s.kind == "answer"]
        whispers = [s for s in self.spoken if s.kind == "whisper"]
        return {
            "seconds": round(self.seconds, 1),
            "frames_sent": self.frames_sent,
            "frames_processed": self.frames_processed,
            "whispers": self.whispers,
            "frame_bridge_ms_median": med(self.frame_bridge_ms),
            "frame_chain_ms_median": med(self.frame_chain_ms),
            "uplink_kbit_s": round((self.frame_bytes + self.audio_bytes) * 8 / 1000 / self.seconds, 1),
            "whisper_total_seconds": [round(s.total, 3) for s in whispers],
            "answer_first_audio_seconds": [round(s.total, 3) for s in answers],
            "answer_first_audio_seconds_median": med([s.total for s in answers]),
            "spoken": [
                {
                    "kind": s.kind,
                    "question": s.question,
                    "heard": s.heard,
                    "text": s.text,
                    "abstained": s.abstained,
                    "stages_seconds": {k: round(v, 3) for k, v in s.stages.items()},
                    "total_seconds": round(s.total, 3),
                }
                for s in self.spoken
            ],
        }


def run_scenario(
    memento,
    *,
    transcribe: Callable[[np.ndarray, int], str],
    speech,
    question_clips: Sequence[tuple[np.ndarray, int]],
    shots: Sequence[Shot] = SHOTS,
    questions: Sequence[Question] = QUESTIONS,
    fps: float = FPS,
    linger_seconds: float = 6.0,
    on_event: Callable[[float, str, str], None] | None = None,
) -> ScenarioRun:
    """Play the scenario through a local bridge and time it. `transcribe` and `speech` are the models under test."""

    from memento.device.bridge import BridgeServer, forward_device
    from memento.runner import Runner

    frames = scenario_frames(shots, fps)
    seconds = len(frames) / fps
    track, question_ends = scenario_audio(question_clips, questions, seconds)
    origin, sent = [0.0], []
    speaker, display = _Speaker(), _Display()
    remote = Device(name="scenario", frames=_PacedFrames([f for f, _ in frames], fps, origin, sent), audio_in=_PacedMicrophone(track, origin), audio_out=speaker, display=display)

    marks: list[tuple[float, str, str]] = []  # server side: time, kind, text
    lock = threading.Lock()

    def mark(kind: str, text: str = "") -> None:
        with lock:
            marks.append((time.time(), kind, text))
        if on_event is not None:
            on_event(time.time() - origin[0], kind, text)

    def timed_transcribe(samples: np.ndarray, rate: int) -> str:
        mark("stt_begin")
        text = transcribe(samples, rate)
        mark("stt_end", text)
        return text

    class TimedSpeech:
        def synthesize(self, text: str):
            mark("tts_begin", text)
            result = speech.synthesize(text)
            mark("tts_end", text)
            return result

    server = BridgeServer(port=0, fps=fps).start()
    try:
        client_error: list[BaseException] = []

        def client() -> None:
            try:
                asyncio.run(forward_device(remote, f"ws://127.0.0.1:{server.port}/v1/device", realtime=False, linger_seconds=linger_seconds))
            except BaseException as error:  # noqa: BLE001 - reported by the caller
                client_error.append(error)
            finally:  # the server keeps listening after a device leaves; the scenario ends here
                source.close()
                microphone.close()

        device = server.device()
        bridge_ms: list[float] = []
        source, microphone = device.frames, device.audio_in

        class TimedFrames:
            def frames(self) -> Iterator[Frame]:
                for frame in source.frames():
                    bridge_ms.append((time.time() - frame.timestamp) * 1000.0)
                    mark("frame", str(frame.index))
                    yield frame

            def close(self) -> None:
                source.close()

        device.frames = TimedFrames()
        runner = Runner(memento, device, transcribe=timed_transcribe, speech=TimedSpeech(), on_event=mark)
        origin[0] = time.time() + 0.5
        thread = threading.Thread(target=client, name="scenario-device", daemon=True)
        thread.start()
        if not server.wait_for_device(10):
            raise RuntimeError("the scenario device did not connect")
        report = runner.run()
        thread.join(timeout=30)
        if client_error:
            raise client_error[0]
    finally:
        server.close()

    def first_packet_after(moment: float) -> float:
        return next((arrival for arrival, _, _ in speaker.packets if arrival >= moment), float("nan"))

    def after(moment: float, kind: str, text: str | None = None) -> float:
        return next((t for t, k, x in marks if t >= moment and k == kind and (text is None or x == text)), float("nan"))

    spoken: list[Spoken] = []
    entrances = {}
    for index, (_, shot) in enumerate(frames):
        if shot.face is not None and (index == 0 or frames[index - 1][1] is not shot):
            entrances.setdefault(shot.face, []).append(index)
    for text in report.whispers:
        said = after(0.0, "say", text)
        index = max((i for starts in entrances.values() for i in starts if sent[i] <= said), default=0)
        trigger = sent[index]
        decided_frame = max((t for t, k, _ in marks if k == "frame" and t <= said), default=trigger)
        tts_begin, tts_end = after(said, "tts_begin", text), after(said, "tts_end", text)
        arrival = first_packet_after(tts_end)
        spoken.append(Spoken("whisper", text, trigger, stages={
            "frames in view until the gate is stable": decided_frame - trigger,
            "face chain on the deciding frame": said - decided_frame,
            "speech synthesis": tts_end - tts_begin,
            "bridge to the speaker": arrival - tts_end,
        }, total=arrival - trigger))
    cursor = 0.0
    for utterance in report.utterances:
        stt_begin = after(cursor, "stt_begin")
        stt_end = after(stt_begin, "stt_end")
        tts_begin = after(stt_end, "tts_begin")
        tts_end = after(tts_begin, "tts_end")
        arrival = first_packet_after(tts_end)
        cursor = stt_end
        ends = [origin[0] + end for end in question_ends if origin[0] + end <= stt_begin]
        trigger = ends[-1] if ends else stt_begin
        asked = questions[len(ends) - 1].text if ends else ""
        spoken.append(Spoken("answer", utterance.answer, trigger, asked, utterance.question, utterance.abstained, stages={
            "end of speech wait and bridge": stt_begin - trigger,
            "speech to text": stt_end - stt_begin,
            "memory answer, first clause": tts_begin - stt_end,
            "speech synthesis, first clause": tts_end - tts_begin,
            "bridge to the speaker": arrival - tts_end,
        }, total=arrival - trigger))
    spoken.sort(key=lambda s: s.trigger)
    timeline = [(t - origin[0], kind, text) for t, kind, text in marks if kind in ("heard", "say")]
    return ScenarioRun(
        spoken=spoken,
        whispers=list(report.whispers),
        frames_sent=len(sent),
        frames_processed=report.frames,
        frame_bridge_ms=bridge_ms,
        frame_chain_ms=list(report.frame_ms),
        frame_bytes=server.stats["frame_bytes"],
        audio_bytes=server.stats["audio_bytes"],
        speaker_packets=[(arrival - origin[0], count, rate) for arrival, count, rate in speaker.packets],
        timeline=timeline,
        seconds=seconds,
    )
