"""Device layer: camera, microphone, speaker and optional display and haptics."""

from .base import (
    DEFAULT_AUDIO_SAMPLE_RATE,
    DEFAULT_FRAME_RATE,
    AudioChunk,
    AudioSink,
    AudioSource,
    Device,
    Display,
    Frame,
    FrameSource,
    Haptics,
    to_float32_mono,
    to_pcm16,
)
from .replay import (
    RecordingAudioSink,
    RecordingDisplay,
    RecordingHaptics,
    ReplayAudioSource,
    ReplayFrameSource,
    read_wav,
    replay_device,
    write_wav,
)

__all__ = [
    "DEFAULT_AUDIO_SAMPLE_RATE",
    "DEFAULT_FRAME_RATE",
    "AudioChunk",
    "AudioSink",
    "AudioSource",
    "Device",
    "Display",
    "Frame",
    "FrameSource",
    "Haptics",
    "RecordingAudioSink",
    "RecordingDisplay",
    "RecordingHaptics",
    "ReplayAudioSource",
    "ReplayFrameSource",
    "open_device",
    "read_wav",
    "replay_device",
    "to_float32_mono",
    "to_pcm16",
    "write_wav",
]


def open_device(kind: str, **options) -> Device:
    """Open a device by name: `webcam`, `replay` or `bridge`.

    `bridge` starts a WebSocket server and blocks until a device connects.
    """

    if kind == "replay":
        return replay_device(**options)
    if kind == "webcam":
        from .webcam import webcam_device

        return webcam_device(**options)
    if kind == "bridge":
        from .bridge import BridgeServer

        wait_seconds = options.pop("wait_seconds", None)
        server = BridgeServer(**options).start()
        if not server.wait_for_device(wait_seconds):
            server.close()
            raise TimeoutError("no device connected to the bridge")
        device = server.device()
        device.capabilities["bridge_server"] = server
        return device
    raise ValueError(f"unknown device kind: {kind}")
