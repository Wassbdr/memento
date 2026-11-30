"""CPU voice path: faster-whisper for speech to text, Kokoro or Piper for text to speech.

Speech is produced sentence by sentence, so the first audio leaves before the answer is complete.
Model files are downloaded on first use and verified, never committed.

Licences, checked at source:
- faster-whisper (MIT) with OpenAI Whisper weights (MIT);
- Kokoro-82M weights (Apache-2.0), kokoro-onnx runtime (MIT); voice `ff_siwis` derives from the SIWIS corpus (CC BY 4.0);
  French phonemes come from espeak-ng (GPL-3.0), loaded as a separate library;
- Piper voice `fr_FR-siwis-medium` (SIWIS, CC BY 4.0); the `piper-tts` runtime is GPL-3.0, so it is an optional
  backend that Memento never installs by itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import re
from time import perf_counter

import numpy as np

from memento.vision.models import ModelFile, ensure_model, model_dir

KOKORO_MODEL = ModelFile(
    name="tts/kokoro-v1.0.int8.onnx",
    url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    sha256="6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    licence="Apache-2.0",
    licence_url="https://huggingface.co/hexgrad/Kokoro-82M",
)
KOKORO_VOICES = ModelFile(
    name="tts/voices-v1.0.bin",
    url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    sha256="bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    licence="Apache-2.0 (ff_siwis: SIWIS corpus, CC BY 4.0)",
    licence_url="https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md",
)
PIPER_VOICE = ModelFile(
    name="tts/fr_FR-siwis-medium.onnx",
    url="https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx",
    sha256="b1d946fd68d0347155fa59bce0a018924abbef3c1561181db45ca463d83963ef",
    licence="CC BY 4.0 (SIWIS corpus)",
    licence_url="https://huggingface.co/rhasspy/piper-voices/blob/main/fr/fr_FR/siwis/medium/MODEL_CARD",
)
PIPER_VOICE_CONFIG = ModelFile(
    name="tts/fr_FR-siwis-medium.onnx.json",
    url="https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx.json",
    sha256="3b3efdbcdcae930c40d8255527170ec5c87bf05e510b67f53d75fd028df40f43",
    licence="CC BY 4.0 (SIWIS corpus)",
    licence_url="https://huggingface.co/rhasspy/piper-voices/blob/main/fr/fr_FR/siwis/medium/MODEL_CARD",
)

SHORT_WINDOW_MAX_SECONDS = 20.0
SHORT_WINDOW_PADDING_SECONDS = 5.0
SHORT_WINDOW_MIN_SCORE = -0.5  # mean token log-probability under which the 30 s window is used instead

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str) -> list[str]:
    """Sentences of a short spoken answer, in order."""

    return [part.strip() for part in _SENTENCE_END.split(text.strip()) if part.strip()]


class SentenceStream:
    """Cuts a token stream into sentences as soon as each one is complete."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, piece: str) -> list[str]:
        self._buffer += piece
        parts = _SENTENCE_END.split(self._buffer)
        self._buffer = parts.pop()
        return [part.strip() for part in parts if part.strip()]

    def flush(self) -> list[str]:
        rest, self._buffer = self._buffer.strip(), ""
        return [rest] if rest else []


@dataclass(frozen=True)
class SpeechChunk:
    samples: np.ndarray  # float32 mono in [-1, 1]
    sample_rate: int
    text: str
    seconds_to_synthesize: float


class KokoroSpeech:
    """Kokoro-82M through onnxruntime."""

    name = "kokoro"

    def __init__(self, *, voice: str = "ff_siwis", speed: float = 1.0, lang: str = "fr-fr") -> None:
        from kokoro_onnx import Kokoro

        self._engine = Kokoro(str(ensure_model(KOKORO_MODEL)), str(ensure_model(KOKORO_VOICES)))
        self._voice, self._speed, self._lang = voice, speed, lang

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        samples, rate = self._engine.create(text, voice=self._voice, speed=self._speed, lang=self._lang)
        return np.asarray(samples, dtype=np.float32), int(rate)


class PiperSpeech:
    """Piper VITS voice. Needs the optional GPL-3.0 `piper-tts` package."""

    name = "piper"

    def __init__(self) -> None:
        from piper import PiperVoice

        ensure_model(PIPER_VOICE_CONFIG)
        self._voice = PiperVoice.load(str(ensure_model(PIPER_VOICE)))

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        chunks = list(self._voice.synthesize(text))
        samples = np.concatenate([chunk.audio_float_array for chunk in chunks]) if chunks else np.zeros(0, np.float32)
        return samples.astype(np.float32), int(chunks[0].sample_rate if chunks else self._voice.config.sample_rate)


def open_speech(name: str = "kokoro"):
    if name == "kokoro":
        return KokoroSpeech()
    if name == "piper":
        return PiperSpeech()
    raise ValueError(f"unknown speech backend: {name}")


def speak_stream(speech, sentences) -> Iterator[SpeechChunk]:
    """Synthesize each sentence as it arrives."""

    for sentence in sentences:
        started = perf_counter()
        samples, rate = speech.synthesize(sentence)
        yield SpeechChunk(samples, rate, sentence, perf_counter() - started)


class FastTranscriber:
    """faster-whisper (CTranslate2, int8) with partial hypotheses while the person is still speaking."""

    def __init__(self, model: str = "small", *, language: str = "fr", threads: int = 0) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            model, device="cpu", compute_type="int8", cpu_threads=threads, download_root=str(model_dir() / "whisper")
        )
        self._language = language
        self._tokenizer = None
        self.last_score = 0.0

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16_000) -> str:
        samples = _to_16k(samples, sample_rate)
        if 0 < samples.size <= SHORT_WINDOW_MAX_SECONDS * 16_000:
            text = self._transcribe_short(samples)
            if self.last_score >= SHORT_WINDOW_MIN_SCORE:
                return text
        segments, _ = self._model.transcribe(
            samples, language=self._language, beam_size=1, condition_on_previous_text=False, without_timestamps=True
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def _transcribe_short(self, samples: np.ndarray) -> str:
        """Encode the utterance plus 5 s of silence instead of Whisper's fixed 30 s window.

        The encoder cost is linear in the window. Without the 30 s padding the decoder sometimes repeats
        the sentence instead of stopping, so the length is capped and a looped output is cut to one period.
        """

        if self._tokenizer is None:
            from faster_whisper.tokenizer import Tokenizer

            model = self._model
            self._tokenizer = Tokenizer(
                model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=self._language
            )
        tok = self._tokenizer
        prompt = [tok.sot, tok.language, tok.transcribe, tok.no_timestamps]
        padding = np.zeros(int((SHORT_WINDOW_PADDING_SECONDS + 1) * 16_000), np.float32)
        frames = samples.size // 160 + int(SHORT_WINDOW_PADDING_SECONDS * 100)
        features = self._model.feature_extractor(np.concatenate([samples, padding]))[:, :frames]
        result = self._model.model.generate(
            self._model.encode(features),
            [prompt],
            beam_size=1,
            max_length=len(prompt) + int(8 * samples.size / 16_000) + 16,
            suppress_blank=True,
            return_scores=True,
        )[0]
        self.last_score = float(result.scores[0])
        ids = list(result.sequences_ids[0])
        for period in range(3, len(ids) - 2):
            if all(ids[i] == ids[i % period] for i in range(period, len(ids))):
                ids = ids[:period]
                break
        return tok.decode(ids).strip()

    def stream(self, chunks, sample_rate: int = 16_000, *, every_seconds: float = 1.0) -> Iterator[tuple[str, bool]]:
        """Yield `(text, final)`: a partial hypothesis every `every_seconds` of audio, then the final text."""

        buffer = np.zeros(0, np.float32)
        decoded = 0.0
        for chunk in chunks:
            buffer = np.concatenate([buffer, _to_16k(chunk, sample_rate)])
            if len(buffer) / 16_000 - decoded >= every_seconds:
                decoded = len(buffer) / 16_000
                yield self.transcribe(buffer), False
        yield self.transcribe(buffer), True


def _to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate == 16_000 or samples.size == 0:
        return samples
    positions = np.linspace(0, samples.size - 1, int(round(samples.size * 16_000 / sample_rate)))
    return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)
