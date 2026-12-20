"""Speech-to-text backends: Groq Whisper primary + local Silero VAD + faster-whisper fallback."""

from __future__ import annotations

import io
import threading
import wave
from typing import Any, Protocol

import httpx
import numpy as np


class STTBackend(Protocol):
    """Protocol for speech-to-text backends (allows mocking in tests)."""

    def warmup(self) -> None:
        """Optional model preload in a background thread."""
        ...

    def transcribe(
        self,
        audio: np.ndarray,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> str:
        """Transcribe 16 kHz float32 mono audio into text."""
        ...


def _trim_silence_vad(
    audio: np.ndarray,
    sample_rate: int = 16000,
    vad_pause_ms: int = 400,
    pad_ms: int = 300,
) -> np.ndarray:
    """Trim silence using Silero VAD with `pad_ms` (default 300ms) padding on both ends."""
    if audio.size == 0:
        return audio
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        opts = VadOptions(
            min_silence_duration_ms=vad_pause_ms,
            speech_pad_ms=pad_ms,
        )
        timestamps = get_speech_timestamps(audio, vad_options=opts, sampling_rate=sample_rate)
        if not timestamps:
            return np.zeros(0, dtype=np.float32)

        pad_samples = int(sample_rate * (pad_ms / 1000.0))
        start = max(0, int(timestamps[0]["start"]) - pad_samples)
        end = min(audio.size, int(timestamps[-1]["end"]) + pad_samples)
        return audio[start:end].astype(np.float32, copy=False)
    except Exception:
        return audio


def _encode_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode 16 kHz float32 mono audio into in-memory 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class FasterWhisperSTT:
    """Local Silero VAD + faster-whisper STT (`small.en`, int8, beam_size=5, temp=0)."""

    def __init__(
        self,
        model_size: str = "small.en",
        compute_type: str = "int8",
        language: str = "en",
        beam_size: int = 5,
        vad_pause_ms: int = 400,
        vad_pad_ms: int = 300,
        sample_rate: int = 16000,
    ) -> None:
        self._model_size = model_size
        self._compute_type = compute_type
        self._language = language
        self._beam_size = beam_size
        self._vad_pause_ms = vad_pause_ms
        self._vad_pad_ms = vad_pad_ms
        self._sample_rate = sample_rate
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self._model_size,
                    device="cpu",
                    compute_type=self._compute_type,
                    cpu_threads=4,
                )
            return self._model

    def warmup(self) -> None:
        """Preload Whisper and Silero VAD models."""
        self._ensure_model()
        try:
            from faster_whisper.vad import get_vad_model

            get_vad_model()
        except Exception:
            pass

    def transcribe(
        self,
        audio: np.ndarray,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> str:
        """Trim silence with Silero VAD (+300ms padding), then transcribe locally."""
        if audio.size < int(self._sample_rate * 0.1):
            return ""
        speech = _trim_silence_vad(
            audio,
            sample_rate=self._sample_rate,
            vad_pause_ms=self._vad_pause_ms,
            pad_ms=self._vad_pad_ms,
        )
        if speech.size == 0:
            return ""

        model = self._ensure_model()
        lang = None if self._language.strip().lower() == "auto" else self._language.strip()
        kwargs: dict[str, Any] = {
            "language": lang,
            "initial_prompt": initial_prompt or None,
            "beam_size": self._beam_size,
            "temperature": 0.0,
            "vad_filter": False,
            "without_timestamps": True,
            "condition_on_previous_text": False,
        }
        if hotwords:
            kwargs["hotwords"] = hotwords
        segments, _ = model.transcribe(speech, **kwargs)
        text = " ".join(seg.text.strip() for seg in segments if seg.text)
        return text.strip()


class GroqWhisperSTT:
    """Hosted Groq Whisper STT using pooled httpx.Client."""

    def __init__(
        self,
        api_key: str,
        endpoint: str = "https://api.groq.com/openai/v1/audio/transcriptions",
        model: str = "whisper-large-v3-turbo",
        language: str = "en",
        timeout_seconds: float = 3.5,
        vad_pause_ms: int = 400,
        vad_pad_ms: int = 300,
        sample_rate: int = 16000,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._model = model
        self._language = language
        self._timeout = timeout_seconds
        self._vad_pause_ms = vad_pause_ms
        self._vad_pad_ms = vad_pad_ms
        self._sample_rate = sample_rate
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def warmup(self) -> None:
        try:
            from faster_whisper.vad import get_vad_model

            get_vad_model()
        except Exception:
            pass

    def transcribe(
        self,
        audio: np.ndarray,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> str:
        if audio.size < int(self._sample_rate * 0.1):
            return ""
        speech = _trim_silence_vad(
            audio,
            sample_rate=self._sample_rate,
            vad_pause_ms=self._vad_pause_ms,
            pad_ms=self._vad_pad_ms,
        )
        if speech.size == 0:
            return ""

        wav_bytes = _encode_wav_bytes(speech, sample_rate=self._sample_rate)
        data: dict[str, str] = {
            "model": self._model,
            "temperature": "0",
            "response_format": "json",
        }
        if self._language.strip().lower() != "auto":
            data["language"] = self._language.strip()
        if initial_prompt:
            data["prompt"] = initial_prompt[:800]

        resp = self._client.post(
            self._endpoint,
            headers={"Authorization": f"Bearer {self._api_key}"},
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("text", "")).strip()


class FallbackSTT:
    """Routes STT to Groq Whisper when configured + key present, falling back to local."""

    def __init__(
        self,
        local_stt: STTBackend,
        groq_stt: STTBackend | None = None,
        force_local: bool = False,
    ) -> None:
        self._local = local_stt
        self._groq = groq_stt
        self._force_local = force_local
        self.last_provider_used = "local"

    def warmup(self) -> None:
        self._local.warmup()
        if self._groq is not None and not self._force_local:
            self._groq.warmup()

    def transcribe(
        self,
        audio: np.ndarray,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> str:
        if self._groq is not None and not self._force_local:
            try:
                self.last_provider_used = "groq_whisper"
                return self._groq.transcribe(
                    audio, initial_prompt=initial_prompt, hotwords=hotwords
                )
            except Exception:
                pass
        self.last_provider_used = "local"
        return self._local.transcribe(
            audio, initial_prompt=initial_prompt, hotwords=hotwords
        )
