"""16 kHz mono microphone capture with pre-roll ring buffer, resampling, and debug WAV."""

from __future__ import annotations

import math
import os
import tempfile
import threading
import wave
from collections import deque
from typing import Any, Callable

import numpy as np


def normalize_audio_samples(
    data: np.ndarray, source_rate: int = 16000, target_rate: int = 16000
) -> np.ndarray:
    """Convert int16/float32, downmix stereo->mono, clamp, and resample to target_rate."""
    arr = np.asarray(data)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if arr.dtype == np.int16 or np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        if arr.shape[1] > 1:
            arr = arr.mean(axis=1)
        else:
            arr = arr[:, 0]

    arr = np.clip(arr, -1.0, 1.0)

    if source_rate > 0 and target_rate > 0 and source_rate != target_rate:
        new_len = max(1, int(round(arr.size * (target_rate / float(source_rate)))))
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return arr


def list_input_devices() -> list[tuple[int, str]]:
    """Return available audio input devices as (index, name) pairs."""
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        out: list[tuple[int, str]] = []
        for idx, d in enumerate(devs):
            if int(d.get("max_input_channels", 0)) > 0:
                out.append((idx, str(d.get("name", f"Device {idx}"))))
        return out
    except Exception:
        return []


class MicCapture:
    """Streams 16 kHz mono audio with a ring buffer so the first syllable is never clipped."""

    def __init__(
        self,
        sample_rate: int = 16000,
        ring_buffer_ms: int = 300,
        block_size: int = 512,
        level_callback: Callable[[float], None] | None = None,
        debug_audio: bool = False,
        device: int | str | None = None,
    ) -> None:
        self._target_rate = sample_rate
        self._stream_rate = sample_rate
        self._block_size = block_size
        self._level_callback = level_callback
        self._debug_audio = debug_audio
        self._device: int | str | None = device if device not in ("", None) else None

        blocks_for_ring = max(1, int((sample_rate * (ring_buffer_ms / 1000.0)) / block_size))
        self._ring: deque[np.ndarray] = deque(maxlen=blocks_for_ring)
        self._recorded: list[np.ndarray] = []
        self._recording = False
        self._lock = threading.Lock()
        self._stream: Any = None
        self._last_debug_wav: str | None = None

    def set_device(self, device: int | str | None) -> None:
        """Switch input device live (restarts stream if currently active)."""
        normalized = device if device not in ("", None) else None
        if normalized == self._device:
            return
        was_running = self._stream is not None
        if was_running:
            self.stop_stream()
        self._device = normalized
        if was_running:
            self.start_stream()

    def start_stream(self) -> None:
        """Open the background sounddevice InputStream at 16 kHz mono (or device rate + resample)."""
        if self._stream is not None:
            return
        import sounddevice as sd

        try:
            self._stream_rate = self._target_rate
            self._stream = sd.InputStream(
                samplerate=self._target_rate,
                channels=1,
                dtype="float32",
                blocksize=self._block_size,
                device=self._device,
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception:
            dev = sd.query_devices(self._device, kind="input") if self._device is not None else sd.query_devices(kind="input")
            self._stream_rate = int(dev.get("default_samplerate", 44100))
            self._stream = sd.InputStream(
                samplerate=self._stream_rate,
                channels=1,
                dtype="float32",
                blocksize=self._block_size,
                device=self._device,
                callback=self._audio_callback,
            )
            self._stream.start()

    def stop_stream(self) -> None:
        """Close the sounddevice InputStream and clean up any debug WAV."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._cleanup_debug_wav()

    def _cleanup_debug_wav(self) -> None:
        if self._last_debug_wav and os.path.isfile(self._last_debug_wav):
            try:
                os.remove(self._last_debug_wav)
            except OSError:
                pass
        self._last_debug_wav = None

    def start_recording(self) -> None:
        """Begin capturing audio, prepending the pre-roll ring buffer."""
        with self._lock:
            self._recorded = list(self._ring)
            self._recording = True

    def stop_recording(self) -> np.ndarray:
        """Stop capturing and return concatenated 16 kHz float32 mono audio."""
        with self._lock:
            self._recording = False
            chunks = self._recorded
            self._recorded = []
        if not chunks:
            return np.zeros(0, dtype=np.float32)

        raw = np.concatenate(chunks, axis=0)
        audio = normalize_audio_samples(
            raw, source_rate=self._stream_rate, target_rate=self._target_rate
        )

        if self._debug_audio and audio.size > 0:
            rms = float(math.sqrt(float(np.mean(audio * audio)) + 1e-12))
            dur_s = audio.size / float(self._target_rate)
            self._cleanup_debug_wav()
            fd, path = tempfile.mkstemp(prefix="paraglide_utt_", suffix=".wav")
            os.close(fd)
            pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self._target_rate)
                wf.writeframes(pcm16.tobytes())
            self._last_debug_wav = path
            print(f"[debug-audio] duration={dur_s:.2f}s rms={rms:.4f} wav={path}")

        return audio

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        mono = normalize_audio_samples(indata, source_rate=16000, target_rate=16000)
        with self._lock:
            if self._recording:
                self._recorded.append(mono)
            else:
                self._ring.append(mono)

        if self._level_callback is not None and self._recording and mono.size > 0:
            rms = float(math.sqrt(float(np.mean(mono * mono)) + 1e-12))
            level = min(1.0, rms * 8.0)
            try:
                self._level_callback(level)
            except Exception:
                pass
