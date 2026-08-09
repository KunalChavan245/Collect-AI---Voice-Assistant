"""TTS provider interface. Prosody is passed as a resolved ProsodyProfile so
swapping providers (edge-tts <-> Azure <-> Polly <-> ElevenLabs) never touches
dialogue code — only the adapter's internal SSML/param mapping changes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config import ProsodyProfile


@dataclass
class SynthesisResult:
    audio_path: str
    duration_ms: int


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(self, text: str, prosody: ProsodyProfile, out_path: str) -> SynthesisResult:
        raise NotImplementedError
