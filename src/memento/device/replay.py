"""File replay device: deterministic frames and audio for tests and benchmarks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
import wave

import numpy as np

from .base import DEFAULT_FRAME_RATE, AudioChunk, Device, Frame, to_float32_mono, to_pcm16

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


class ReplayFrameSource:
    """Frames from a video file, a directory of images or an in-memory sequence.

    Timestamps are synthetic (`start_time + index / fps`), so two replays of the
    same input produce the same events.
    """

    def __init__(
        self,
        source: str | Path | Sequence[np.ndarray],
        *,
        fps: float = DEFAULT_FRAME_RATE,
        start_time: float = 0.0,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self._source = source
        self._fps = fps
        self._start_time = start_time
        self._closed = False

    def frames(self) -> Iterator[Frame]:
        for index, image in enumerate(self._images()):
            if self._closed:
                return
            yield Frame(image=image, timestamp=self._start_time + index / self._fps, index=index)

    def close(self) -> None:
        self._closed = True

    def _images(self) -> Iterator[np.ndarray]:
        if not isinstance(self._source, (str, Path)):
            yield from self._source
            return
        import cv2

        path = Path(self._source)
        if path.is_dir():
            for image_path in sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                image = cv2.imread(str(image_path))
                if image is not None:
                    yield image
            return
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        native_fps = capture.get(cv2.CAP_PROP_FPS) or self._fps
        step = max(int(round(native_fps / self._fps)), 1)
        index = 0
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    return
                if index % step == 0:
                    yield image
                index += 1
        finally:
            capture.release()


class ReplayAudioSource:
    """Audio from a WAV file or an array, cut into fixed-size chunks."""

    def __init__(
        self,
        source: str | Path | np.ndarray,
        *,
        sample_rate: int | None = None,
        chunk_seconds: float = 0.03,
        start_time: float = 0.0,
    ) -> None:
        if isinstance(source, (str, Path)):
            samples, file_rate = read_wav(source)
            self.sample_rate = file_rate
        else:
            if sample_rate is None:
                raise ValueError("sample_rate is required for in-memory audio")
            samples = to_float32_mono(source)
            self.sample_rate = sample_rate
        self._samples = samples
        self._chunk = max(int(self.sample_rate * chunk_seconds), 1)
        self._start_time = start_time
        self._closed = False

    def chunks(self) -> Iterator[AudioChunk]:
        for offset in range(0, len(self._samples), self._chunk):
            if self._closed:
                return
            yield AudioChunk(
                samples=self._samples[offset : offset + self._chunk],
                sample_rate=self.sample_rate,
                timestamp=self._start_time + offset / self.sample_rate,
            )

    def close(self) -> None:
        self._closed = True


class RecordingAudioSink:
    """Keeps what would have been played; optionally writes one WAV per utterance."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self.played: list[tuple[np.ndarray, int]] = []
        self._output_dir = Path(output_dir) if output_dir else None

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        self.played.append((np.asarray(samples, dtype=np.float32), sample_rate))
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            write_wav(self._output_dir / f"utterance_{len(self.played):03d}.wav", samples, sample_rate)

    def close(self) -> None:
        return None


class RecordingDisplay:
    def __init__(self) -> None:
        self.shown: list[str] = []

    def show_text(self, text: str, *, seconds: float = 4.0) -> None:
        self.shown.append(text)


class RecordingHaptics:
    def __init__(self) -> None:
        self.pulses: list[str] = []

    def pulse(self, pattern: str = "short") -> None:
        self.pulses.append(pattern)


def replay_device(
    *,
    video: str | Path | Sequence[np.ndarray] | None = None,
    audio: str | Path | None = None,
    fps: float = DEFAULT_FRAME_RATE,
    start_time: float = 0.0,
    output_dir: str | Path | None = None,
) -> Device:
    """Build a replay device from a video (or image directory) and/or a WAV file."""

    return Device(
        name="replay",
        frames=ReplayFrameSource(video, fps=fps, start_time=start_time) if video is not None else None,
        audio_in=ReplayAudioSource(audio, start_time=start_time) if audio is not None else None,
        audio_out=RecordingAudioSink(output_dir),
        display=RecordingDisplay(),
        haptics=RecordingHaptics(),
        capabilities={"camera": video is not None, "microphone": audio is not None, "speaker": True, "fps": fps},
    )


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file as mono float32."""

    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV files are supported")
        rate = handle.getframerate()
        channels = handle.getnchannels()
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    if channels > 1:
        raw = raw.reshape(-1, channels)
    return to_float32_mono(raw), rate


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(to_pcm16(samples))
