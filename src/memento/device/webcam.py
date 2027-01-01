"""Laptop device: webcam through OpenCV, microphone and speaker through sounddevice."""

from __future__ import annotations

from collections.abc import Iterator
import queue
import time

import numpy as np

from .base import DEFAULT_AUDIO_SAMPLE_RATE, DEFAULT_FRAME_RATE, AudioChunk, Device, Frame


class WebcamFrameSource:
    """Reads the webcam and yields at most `fps` frames per second."""

    def __init__(self, camera_index: int = 0, *, fps: float = DEFAULT_FRAME_RATE, width: int = 640, height: int = 480) -> None:
        import cv2

        self._capture = cv2.VideoCapture(camera_index)
        if not self._capture.isOpened():
            raise RuntimeError(f"cannot open camera {camera_index}")
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._period = 1.0 / fps
        self._closed = False

    def frames(self) -> Iterator[Frame]:
        index = 0
        next_due = time.monotonic()
        while not self._closed:
            ok, image = self._capture.read()
            if not ok:
                return
            now = time.monotonic()
            if now < next_due:
                continue
            next_due = now + self._period
            yield Frame(image=image, timestamp=time.time(), index=index)
            index += 1

    def close(self) -> None:
        self._closed = True
        self._capture.release()


class MicrophoneAudioSource:
    """Default input device, mono, 16 kHz, 30 ms blocks."""

    def __init__(self, *, sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE, block_seconds: float = 0.03) -> None:
        import sounddevice

        self.sample_rate = sample_rate
        self._queue: queue.Queue[AudioChunk | None] = queue.Queue()
        self._stream = sounddevice.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(sample_rate * block_seconds),
            callback=self._on_audio,
        )
        self._stream.start()

    def _on_audio(self, indata, frames, time_info, status) -> None:
        self._queue.put(AudioChunk(samples=indata[:, 0].copy(), sample_rate=self.sample_rate, timestamp=time.time()))

    def chunks(self) -> Iterator[AudioChunk]:
        while True:
            chunk = self._queue.get()
            if chunk is None:
                return
            yield chunk

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()
        self._queue.put(None)


class SpeakerAudioSink:
    """Default output device; `play` blocks until the chunk has been played."""

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        import sounddevice

        sounddevice.play(np.asarray(samples, dtype=np.float32), samplerate=sample_rate, blocking=True)

    def close(self) -> None:
        return None


def webcam_device(*, camera_index: int = 0, fps: float = DEFAULT_FRAME_RATE, audio: bool = True) -> Device:
    """Laptop webcam, microphone and speaker."""

    return Device(
        name="webcam",
        frames=WebcamFrameSource(camera_index, fps=fps),
        audio_in=MicrophoneAudioSource() if audio else None,
        audio_out=SpeakerAudioSink() if audio else None,
        capabilities={"camera": True, "microphone": audio, "speaker": audio, "fps": fps},
    )
