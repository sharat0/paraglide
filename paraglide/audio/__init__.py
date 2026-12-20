"""Audio capture, Silero VAD, Groq/local STT, and push-to-talk listener."""

from paraglide.audio.capture import MicCapture, normalize_audio_samples
from paraglide.audio.normalizer import normalize_transcript, parse_confirmation_speech
from paraglide.audio.ptt import PushToTalkListener
from paraglide.audio.stt import FallbackSTT, FasterWhisperSTT, GroqWhisperSTT, STTBackend

__all__ = [
    "FallbackSTT",
    "FasterWhisperSTT",
    "GroqWhisperSTT",
    "MicCapture",
    "PushToTalkListener",
    "STTBackend",
    "normalize_audio_samples",
    "normalize_transcript",
    "parse_confirmation_speech",
]
