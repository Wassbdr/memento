import asyncio
import threading

import numpy as np
import pytest

from memento.device import (
    AudioSink,
    AudioSource,
    FrameSource,
    ReplayAudioSource,
    ReplayFrameSource,
    read_wav,
    replay_device,
    write_wav,
)

cv2 = pytest.importorskip("cv2")


def _images(count: int) -> list[np.ndarray]:
    return [np.full((48, 64, 3), 10 * index, dtype=np.uint8) for index in range(count)]


def test_replay_frames_are_deterministic() -> None:
    first = [(f.index, f.timestamp) for f in ReplayFrameSource(_images(4), fps=2.0, start_time=100.0).frames()]
    second = [(f.index, f.timestamp) for f in ReplayFrameSource(_images(4), fps=2.0, start_time=100.0).frames()]
    assert first == second == [(0, 100.0), (1, 100.5), (2, 101.0), (3, 101.5)]


def test_replay_reads_image_directory_and_video(tmp_path) -> None:
    for index, image in enumerate(_images(3)):
        cv2.imwrite(str(tmp_path / f"{index:03d}.png"), image)
    assert len(list(ReplayFrameSource(tmp_path).frames())) == 3

    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for image in _images(20):
        writer.write(image)
    writer.release()
    assert len(list(ReplayFrameSource(video, fps=2.0).frames())) == 4


def test_replay_audio_round_trip(tmp_path) -> None:
    tone = (0.5 * np.sin(np.linspace(0, 200, 16_000))).astype(np.float32)
    write_wav(tmp_path / "tone.wav", tone, 16_000)
    samples, rate = read_wav(tmp_path / "tone.wav")
    assert rate == 16_000 and np.allclose(samples, tone, atol=1e-3)
    chunks = list(ReplayAudioSource(tmp_path / "tone.wav", chunk_seconds=0.1).chunks())
    assert len(chunks) == 10 and chunks[3].timestamp == pytest.approx(0.3)


def test_replay_device_implements_protocols(tmp_path) -> None:
    write_wav(tmp_path / "a.wav", np.zeros(1600, dtype=np.float32), 16_000)
    device = replay_device(video=_images(2), audio=tmp_path / "a.wav", output_dir=tmp_path / "out")
    assert isinstance(device.frames, FrameSource)
    assert isinstance(device.audio_in, AudioSource)
    assert isinstance(device.audio_out, AudioSink)
    device.audio_out.play(np.zeros(160, dtype=np.float32), 16_000)
    device.display.show_text("Bonjour")
    device.haptics.pulse()
    assert (tmp_path / "out" / "utterance_001.wav").exists()
    assert device.display.shown == ["Bonjour"] and device.haptics.pulses == ["short"]


def test_bridge_forwards_frames_audio_and_playback() -> None:
    pytest.importorskip("websockets")
    from memento.device.bridge import BridgeServer, forward_device, pack_binary, unpack_binary

    assert unpack_binary(pack_binary(1, 7, 12.5, b"abc")) == (1, 7, 12.5, b"abc")

    server = BridgeServer(port=0, token="secret", fps=2.0).start()
    try:
        remote = replay_device(video=_images(3), fps=50.0)
        remote.audio_in = ReplayAudioSource(np.full(1600, 0.25, dtype=np.float32), sample_rate=16_000, chunk_seconds=0.05)
        url = f"ws://127.0.0.1:{server.port}/v1/device"
        result: dict[str, object] = {}

        def run_client() -> None:
            result.update(asyncio.run(forward_device(remote, url, token="secret", realtime=False, linger_seconds=1.0)))

        client = threading.Thread(target=run_client)
        client.start()
        assert server.wait_for_device(5)
        local = server.device()
        frame = next(local.frames.frames())
        assert frame.image.shape == (48, 64, 3)
        chunk = next(local.audio_in.chunks())
        assert chunk.sample_rate == 16_000 and abs(float(chunk.samples.mean()) - 0.25) < 1e-3
        local.audio_out.play(np.zeros(3200, dtype=np.float32), 16_000)
        local.display.show_text("C'est Lucas")
        local.haptics.pulse("double")
        client.join(timeout=10)
        assert result["speaker_bytes"] == 6400
        assert remote.display.shown == ["C'est Lucas"] and remote.haptics.pulses == ["double"]
        assert len(remote.audio_out.played) == 2
    finally:
        server.close()


def test_bridge_rejects_wrong_token() -> None:
    pytest.importorskip("websockets")
    from memento.device.bridge import BridgeServer, forward_device

    server = BridgeServer(port=0, token="secret").start()
    try:
        with pytest.raises(ConnectionError):
            asyncio.run(forward_device(replay_device(video=_images(1)), f"ws://127.0.0.1:{server.port}/v1/device", token="bad"))
    finally:
        server.close()
