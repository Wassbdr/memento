"""Device abstraction: what the assistant needs from glasses, a phone or a laptop.

A device only forwards camera frames and microphone audio and plays audio back.
Everything else (recognition, memory, speech) runs behind this interface, so a
glasses SDK adapter stays a thin forwarding layer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

DEFAULT_AUDIO_SAMPLE_RATE = 16_000
DEFAULT_FRAME_RATE = 2.0


@dataclass(frozen=True)
class Frame:
    """One camera frame: BGR uint8 image and its capture time in seconds (Unix epoch)."""

    image: np.ndarray
    timestamp: float
    index: int = 0


@dataclass(frozen=True)
class AudioChunk:
    """Mono float32 samples in [-1, 1] and the capture time of the first sample."""

    samples: np.ndarray
    sample_rate: int
    timestamp: float


@runtime_checkable
class FrameSource(Protocol):
    """Low-rate camera stream. `frames()` ends when the source is closed or exhausted."""

    def frames(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


@runtime_checkable
class AudioSource(Protocol):
    """Microphone stream at a fixed sample rate."""

    sample_rate: int

    def chunks(self) -> Iterator[AudioChunk]: ...

    def close(self) -> None: ...


@runtime_checkable
class AudioSink(Protocol):
    """Speaker. `play` may be called with successive chunks of one utterance."""

    def play(self, samples: np.ndarray, sample_rate: int) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class Display(Protocol):
    """Optional text display (monocular HUD, phone screen)."""

    def show_text(self, text: str, *, seconds: float = 4.0) -> None: ...


@runtime_checkable
class Haptics(Protocol):
    """Optional vibration cue."""

    def pulse(self, pattern: str = "short") -> None: ...


@dataclass
class Device:
    """The set of capabilities one adapter exposes. Display and haptics are optional."""

    name: str
    frames: FrameSource | None = None
    audio_in: AudioSource | None = None
    audio_out: AudioSink | None = None
    display: Display | None = None
    haptics: Haptics | None = None
    capabilities: dict[str, object] = field(default_factory=dict)

    def close(self) -> None:
        for part in (self.frames, self.audio_in, self.audio_out):
            if part is not None:
                part.close()

    def __enter__(self) -> Device:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def to_float32_mono(samples: np.ndarray) -> np.ndarray:
    """Convert int16/float samples of any channel layout to mono float32 in [-1, 1]."""

    array = np.asarray(samples)
    if array.dtype == np.int16:
        array = array.astype(np.float32) / 32768.0
    else:
        array = array.astype(np.float32)
    if array.ndim == 2:
        array = array.mean(axis=1)
    return array


def to_pcm16(samples: np.ndarray) -> bytes:
    """Encode float32 samples in [-1, 1] as little-endian 16-bit PCM."""

    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()
