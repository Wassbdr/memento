"""Event loop between a device and the assistant: frames in, whispers out, questions in, answers out."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
import threading
from time import perf_counter

import numpy as np

from memento.app import Memento
from memento.device import AudioChunk, Device


@dataclass
class Utterance:
    """One spoken question and how long each stage took, in seconds."""

    question: str
    answer: str
    abstained: bool
    stt_seconds: float
    answer_seconds: float
    first_audio_seconds: float
    total_seconds: float


@dataclass
class RunReport:
    frames: int = 0
    whispers: list[str] = field(default_factory=list)
    utterances: list[Utterance] = field(default_factory=list)
    frame_ms: list[float] = field(default_factory=list)


class EndOfSpeech:
    """Energy gate: yields one array per utterance, closed after `silence_seconds` without speech."""

    def __init__(self, *, threshold: float = 0.02, silence_seconds: float = 0.45, min_seconds: float = 0.4) -> None:
        self.threshold = threshold
        self.silence_seconds = silence_seconds
        self.min_seconds = min_seconds

    def utterances(self, chunks: Iterable[AudioChunk]) -> Iterable[tuple[np.ndarray, int]]:
        voiced: list[np.ndarray] = []
        silence = 0.0
        rate = 16_000
        for chunk in chunks:
            rate = chunk.sample_rate
            level = float(np.sqrt(np.mean(np.square(chunk.samples)))) if len(chunk.samples) else 0.0
            if level >= self.threshold:
                voiced.append(chunk.samples)
                silence = 0.0
            elif voiced:
                voiced.append(chunk.samples)
                silence += len(chunk.samples) / rate
                if silence >= self.silence_seconds:
                    samples = np.concatenate(voiced)
                    voiced, silence = [], 0.0
                    if len(samples) / rate - self.silence_seconds >= self.min_seconds:
                        yield samples, rate
        if voiced:
            samples = np.concatenate(voiced)
            if len(samples) / rate >= self.min_seconds:
                yield samples, rate


class Runner:
    """Runs vision and voice on one device. `transcribe` and `speech` are injected, so tests need no model."""

    def __init__(
        self,
        memento: Memento,
        device: Device,
        *,
        transcribe: Callable[[np.ndarray, int], str] | None = None,
        speech=None,
        gate: EndOfSpeech | None = None,
        clock: Callable[[float], datetime] = datetime.fromtimestamp,
        on_event: Callable[[str, str], None] | None = None,
    ) -> None:
        self.memento = memento
        self.device = device
        self._transcribe = transcribe
        self._speech = speech
        self._gate = gate or EndOfSpeech()
        self._clock = clock
        self._on_event = on_event or (lambda kind, text: None)
        self._speak_lock = threading.Lock()
        self.report = RunReport()

    def say(self, text: str) -> float:
        """Speak one sentence on the device. Returns the synthesis time in seconds."""

        self._on_event("say", text)
        if self.device.display is not None:
            self.device.display.show_text(text)
        if self._speech is None or self.device.audio_out is None:
            return 0.0
        started = perf_counter()
        samples, rate = self._speech.synthesize(text)
        elapsed = perf_counter() - started
        with self._speak_lock:
            self.device.audio_out.play(samples, rate)
        return elapsed

    def run_frames(self, max_frames: int | None = None) -> None:
        if self.device.frames is None:
            return
        for frame in self.device.frames.frames():
            started = perf_counter()
            result = self.memento.see(frame.image, frame.timestamp)
            self.report.frame_ms.append((perf_counter() - started) * 1000.0)
            self.report.frames += 1
            for text in result.whispers:
                self.report.whispers.append(text)
                if self.device.haptics is not None:
                    self.device.haptics.pulse("short")
                self.say(text)
            if max_frames is not None and self.report.frames >= max_frames:
                return

    def run_audio(self) -> None:
        if self.device.audio_in is None or self._transcribe is None:
            return
        last_timestamp = 0.0

        def chunks():
            nonlocal last_timestamp
            for chunk in self.device.audio_in.chunks():
                last_timestamp = chunk.timestamp
                yield chunk

        for samples, rate in self._gate.utterances(chunks()):
            self.answer_audio(samples, rate, now=self._clock(last_timestamp) if last_timestamp > 1e6 else None)

    def answer_audio(self, samples: np.ndarray, rate: int, *, now: datetime | None = None) -> Utterance | None:
        started = perf_counter()
        question = self._transcribe(samples, rate).strip()
        stt = perf_counter() - started
        if len(question) < 3:
            return None
        self._on_event("heard", question)
        marks: list[float] = []

        def speak(clause: str) -> None:
            before = perf_counter() - started
            marks.append(before + self.say(clause))  # when the samples of this clause reach the sink

        answer = self.memento.ask_stream(question, speak, now=now)
        answered = perf_counter() - started
        first_audio = marks[0] if marks else None
        utterance = Utterance(question, answer.text, answer.abstained, stt, answered - stt, first_audio or answered, perf_counter() - started)
        self.report.utterances.append(utterance)
        return utterance

    def run(self, *, max_frames: int | None = None, sequential: bool = False) -> RunReport:
        """Process frames and audio until both sources end. `sequential` gives a deterministic replay."""

        if sequential:
            self.run_frames(max_frames)
            self.run_audio()
            return self.report
        threads = [
            threading.Thread(target=self.run_frames, args=(max_frames,), name="memento-frames", daemon=True),
            threading.Thread(target=self.run_audio, name="memento-audio", daemon=True),
        ]
        for thread in threads:
            thread.start()
        try:
            for thread in threads:
                while thread.is_alive():
                    thread.join(0.2)
        except KeyboardInterrupt:
            self.device.close()
        return self.report
