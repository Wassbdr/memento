"""Network bridge: a phone app or a glasses SDK adapter forwards camera and audio.

Protocol version 1, one WebSocket connection per device (see docs/glasses.md).

Text messages are JSON objects with a `type` field. Binary messages start with
a 16-byte header followed by the payload:

    byte 0      kind: 1 = JPEG frame, 2 = microphone PCM16LE mono, 3 = speaker PCM16LE mono
    byte 1      flags (0)
    bytes 2-3   reserved (0)
    bytes 4-7   sequence number, unsigned 32-bit big-endian
    bytes 8-15  capture time, float64 big-endian, Unix seconds

Device to server: `hello`, `event`, `bye`, binary kinds 1 and 2.
Server to device: `welcome`, `set_frame_rate`, `speak_begin`, `speak_end`,
`display`, `haptic`, `error`, binary kind 3.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import contextlib
import hmac
import json
import queue
import struct
import threading
import time

import numpy as np

from .base import (
    DEFAULT_AUDIO_SAMPLE_RATE,
    DEFAULT_FRAME_RATE,
    AudioChunk,
    Device,
    Frame,
    to_float32_mono,
    to_pcm16,
)

PROTOCOL_VERSION = 1
KIND_FRAME = 1
KIND_MIC_AUDIO = 2
KIND_SPEAKER_AUDIO = 3
HEADER = struct.Struct(">BBHId")
DEFAULT_PORT = 8765
DEFAULT_PATH = "/v1/device"
SPEAKER_CHUNK_SECONDS = 0.1


def pack_binary(kind: int, sequence: int, timestamp: float, payload: bytes) -> bytes:
    return HEADER.pack(kind, 0, 0, sequence & 0xFFFFFFFF, timestamp) + payload


def unpack_binary(message: bytes) -> tuple[int, int, float, bytes]:
    if len(message) < HEADER.size:
        raise ValueError("binary message shorter than the 16-byte header")
    kind, _flags, _reserved, sequence, timestamp = HEADER.unpack_from(message)
    return kind, sequence, timestamp, message[HEADER.size :]


class _QueueFrameSource:
    def __init__(self) -> None:
        # Only the newest frame matters: a slow consumer must not build a backlog.
        self._queue: queue.Queue[Frame | None] = queue.Queue(maxsize=2)

    def push(self, frame: Frame | None) -> None:
        while True:
            try:
                self._queue.put_nowait(frame)
                return
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self._queue.get_nowait()

    def frames(self) -> Iterator[Frame]:
        while True:
            frame = self._queue.get()
            if frame is None:
                return
            yield frame

    def close(self) -> None:
        self.push(None)


class _QueueAudioSource:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self._queue: queue.Queue[AudioChunk | None] = queue.Queue()

    def push(self, chunk: AudioChunk | None) -> None:
        self._queue.put(chunk)

    def chunks(self) -> Iterator[AudioChunk]:
        while True:
            chunk = self._queue.get()
            if chunk is None:
                return
            yield chunk

    def close(self) -> None:
        self._queue.put(None)


class BridgeServer:
    """WebSocket endpoint that turns one remote device into a local `Device`."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        token: str | None = None,
        fps: float = DEFAULT_FRAME_RATE,
        sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
        max_width: int = 640,
        jpeg_quality: int = 70,
    ) -> None:
        self.host = host
        self.port = port
        self._token = token
        self._fps = fps
        self._sample_rate = sample_rate
        self._max_width = max_width
        self._jpeg_quality = jpeg_quality
        self._frames = _QueueFrameSource()
        self._audio = _QueueAudioSource(sample_rate)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._server = None
        self._client = None
        self._ready = threading.Event()
        self._connected = threading.Event()
        self._speak_id = 0
        self.remote_capabilities: dict[str, object] = {}
        self.events: queue.Queue[dict[str, object]] = queue.Queue()
        self.stats = {"frames": 0, "frame_bytes": 0, "audio_bytes": 0}

    # --- lifecycle -----------------------------------------------------
    def start(self) -> BridgeServer:
        self._thread = threading.Thread(target=self._run, name="memento-bridge", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10):
            raise RuntimeError("bridge server did not start")
        return self

    def wait_for_device(self, timeout: float | None = None) -> bool:
        return self._connected.wait(timeout)

    def close(self) -> None:
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop).result(timeout=5)
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._frames.close()
        self._audio.close()

    def device(self) -> Device:
        return Device(
            name="bridge",
            frames=self._frames,
            audio_in=self._audio,
            audio_out=_BridgeAudioSink(self),
            display=_BridgeDisplay(self),
            haptics=_BridgeHaptics(self),
            capabilities=self.remote_capabilities,
        )

    # --- server to device ------------------------------------------------
    def send_json(self, message: dict[str, object]) -> None:
        self._send(json.dumps(message))

    def set_frame_rate(self, fps: float) -> None:
        """Ask the device to change its capture rate (0 pauses the camera)."""

        self._fps = fps
        self.send_json({"type": "set_frame_rate", "fps": fps})

    def speak(self, samples: np.ndarray, sample_rate: int) -> None:
        self._speak_id += 1
        self.send_json({"type": "speak_begin", "id": self._speak_id, "sample_rate": sample_rate})
        chunk = max(int(sample_rate * SPEAKER_CHUNK_SECONDS), 1)
        for sequence, offset in enumerate(range(0, len(samples), chunk)):
            payload = to_pcm16(samples[offset : offset + chunk])
            self._send(pack_binary(KIND_SPEAKER_AUDIO, sequence, time.time(), payload))
        self.send_json({"type": "speak_end", "id": self._speak_id})

    def _send(self, message: str | bytes) -> None:
        client, loop = self._client, self._loop
        if client is None or loop is None:
            return
        future = asyncio.run_coroutine_threadsafe(client.send(message), loop)
        with contextlib.suppress(Exception):
            future.result(timeout=5)

    # --- asyncio side ------------------------------------------------------
    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())
        self._ready.set()
        self._loop.run_forever()
        self._loop.close()

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        self._server = await serve(self._handle, self.host, self.port, max_size=4 * 1024 * 1024)
        if self.port == 0:
            self.port = self._server.sockets[0].getsockname()[1]

    async def _shutdown(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, websocket) -> None:
        path = getattr(getattr(websocket, "request", None), "path", DEFAULT_PATH)
        if path.split("?")[0] != DEFAULT_PATH:
            await websocket.close(code=1008, reason="unknown path")
            return
        try:
            hello = json.loads(await asyncio.wait_for(websocket.recv(), timeout=10))
        except Exception:
            await websocket.close(code=1002, reason="expected hello")
            return
        error = self._check_hello(hello)
        if error or self._client is not None:
            await websocket.send(json.dumps({"type": "error", "reason": error or "device already connected"}))
            await websocket.close(code=1008, reason=error or "busy")
            return
        self.remote_capabilities.clear()
        self.remote_capabilities.update(hello.get("capabilities") or {})
        self.remote_capabilities["device"] = hello.get("device", "unknown")
        await websocket.send(json.dumps(self._welcome()))
        self._client = websocket
        self._connected.set()
        try:
            async for message in websocket:
                self._on_message(message)
        except Exception:
            pass
        finally:
            self._client = None
            self._connected.clear()

    def _check_hello(self, hello: object) -> str | None:
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            return "first message must be hello"
        if hello.get("protocol") != PROTOCOL_VERSION:
            return f"unsupported protocol, expected {PROTOCOL_VERSION}"
        if self._token is not None and not hmac.compare_digest(str(hello.get("token", "")), self._token):
            return "invalid token"
        return None

    def _welcome(self) -> dict[str, object]:
        return {
            "type": "welcome",
            "protocol": PROTOCOL_VERSION,
            "frame": {"fps": self._fps, "max_width": self._max_width, "jpeg_quality": self._jpeg_quality},
            "audio": {"sample_rate": self._sample_rate, "format": "pcm_s16le", "channels": 1},
        }

    def _on_message(self, message: str | bytes) -> None:
        if isinstance(message, str):
            with contextlib.suppress(ValueError):
                payload = json.loads(message)
                if isinstance(payload, dict):
                    self.events.put(payload)
            return
        try:
            kind, sequence, timestamp, payload = unpack_binary(message)
        except ValueError:
            return
        if kind == KIND_FRAME:
            import cv2

            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self.stats["frames"] += 1
                self.stats["frame_bytes"] += len(payload)
                self._frames.push(Frame(image=image, timestamp=timestamp, index=sequence))
        elif kind == KIND_MIC_AUDIO:
            self.stats["audio_bytes"] += len(payload)
            samples = to_float32_mono(np.frombuffer(payload, dtype="<i2"))
            self._audio.push(AudioChunk(samples=samples, sample_rate=self._sample_rate, timestamp=timestamp))


class _BridgeAudioSink:
    def __init__(self, server: BridgeServer) -> None:
        self._server = server

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        self._server.speak(np.asarray(samples, dtype=np.float32), sample_rate)

    def close(self) -> None:
        return None


class _BridgeDisplay:
    def __init__(self, server: BridgeServer) -> None:
        self._server = server

    def show_text(self, text: str, *, seconds: float = 4.0) -> None:
        if self._server.remote_capabilities.get("display"):
            self._server.send_json({"type": "display", "text": text, "seconds": seconds})


class _BridgeHaptics:
    def __init__(self, server: BridgeServer) -> None:
        self._server = server

    def pulse(self, pattern: str = "short") -> None:
        if self._server.remote_capabilities.get("haptics"):
            self._server.send_json({"type": "haptic", "pattern": pattern})


async def forward_device(
    device: Device,
    url: str,
    *,
    token: str | None = None,
    realtime: bool = True,
    linger_seconds: float = 0.0,
) -> dict[str, object]:
    """Reference adapter: forward a local `Device` (webcam, replay) to a bridge server.

    A glasses or phone adapter does the same thing with its own SDK calls:
    send `hello`, apply `welcome`, push JPEG frames and PCM16 audio, play back
    binary kind 3, show `display` text, fire `haptic` pulses.
    """

    import cv2
    from websockets.asyncio.client import connect

    received: dict[str, object] = {"speaker_bytes": 0, "messages": []}
    async with connect(url, max_size=4 * 1024 * 1024) as websocket:
        hello = {
            "type": "hello",
            "protocol": PROTOCOL_VERSION,
            "device": device.name,
            "capabilities": {
                "camera": device.frames is not None,
                "microphone": device.audio_in is not None,
                "speaker": device.audio_out is not None,
                "display": device.display is not None,
                "haptics": device.haptics is not None,
            },
        }
        if token is not None:
            hello["token"] = token
        await websocket.send(json.dumps(hello))
        welcome = json.loads(await websocket.recv())
        if welcome.get("type") != "welcome":
            raise ConnectionError(f"bridge refused the device: {welcome}")
        settings = {"fps": float(welcome["frame"]["fps"])}
        max_width = int(welcome["frame"]["max_width"])
        quality = int(welcome["frame"]["jpeg_quality"])
        target_rate = int(welcome["audio"]["sample_rate"])
        speaker_rate = {"value": target_rate}

        async def send_frames() -> None:
            if device.frames is None:
                return
            iterator = device.frames.frames()
            previous = None
            while True:
                frame = await asyncio.to_thread(next, iterator, None)
                if frame is None:
                    return
                if settings["fps"] <= 0:
                    continue
                if realtime and previous is not None:
                    await asyncio.sleep(max(frame.timestamp - previous, 0.0))
                previous = frame.timestamp
                image = frame.image
                if image.shape[1] > max_width:
                    scale = max_width / image.shape[1]
                    image = cv2.resize(image, (max_width, int(image.shape[0] * scale)))
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    await websocket.send(pack_binary(KIND_FRAME, frame.index, frame.timestamp, encoded.tobytes()))

        async def send_audio() -> None:
            if device.audio_in is None:
                return
            iterator = device.audio_in.chunks()
            sequence = 0
            while True:
                chunk = await asyncio.to_thread(next, iterator, None)
                if chunk is None:
                    return
                samples = _resample(chunk.samples, chunk.sample_rate, target_rate)
                await websocket.send(pack_binary(KIND_MIC_AUDIO, sequence, chunk.timestamp, to_pcm16(samples)))
                sequence += 1
                if realtime:
                    await asyncio.sleep(len(chunk.samples) / chunk.sample_rate)

        async def receive() -> None:
            async for message in websocket:
                if isinstance(message, bytes):
                    kind, _seq, _ts, payload = unpack_binary(message)
                    if kind == KIND_SPEAKER_AUDIO:
                        received["speaker_bytes"] += len(payload)
                        if device.audio_out is not None:
                            samples = to_float32_mono(np.frombuffer(payload, dtype="<i2"))
                            await asyncio.to_thread(device.audio_out.play, samples, speaker_rate["value"])
                    continue
                payload = json.loads(message)
                received["messages"].append(payload)
                kind = payload.get("type")
                if kind == "set_frame_rate":
                    settings["fps"] = float(payload["fps"])
                elif kind == "speak_begin":
                    speaker_rate["value"] = int(payload["sample_rate"])
                elif kind == "display" and device.display is not None:
                    device.display.show_text(str(payload.get("text", "")), seconds=float(payload.get("seconds", 4.0)))
                elif kind == "haptic" and device.haptics is not None:
                    device.haptics.pulse(str(payload.get("pattern", "short")))

        receiver = asyncio.create_task(receive())
        await asyncio.gather(send_frames(), send_audio())
        if linger_seconds > 0:
            await asyncio.sleep(linger_seconds)
        await websocket.send(json.dumps({"type": "bye"}))
        await websocket.close()
        with contextlib.suppress(Exception):
            await receiver
    return received


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or len(samples) == 0:
        return samples
    target_length = max(int(round(len(samples) * target_rate / source_rate)), 1)
    positions = np.linspace(0, len(samples) - 1, target_length)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
