"""Mock TTS: writes a short silent wav so pipeline/integration tests don't
need network access, while still exercising the prosody-selection logic."""
from __future__ import annotations

import wave

from app.config import ProsodyProfile
from app.tts.base import SynthesisResult, TTSProvider


class MockTTS(TTSProvider):
    def synthesize(self, text: str, prosody: ProsodyProfile, out_path: str) -> SynthesisResult:
        n_frames = max(len(text), 1) * 80  # pretend ~80 samples per character at 8k
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(b"\x00\x00" * n_frames)
        duration_ms = int(n_frames / 8000 * 1000) + prosody.pause_after_ms
        return SynthesisResult(audio_path=out_path, duration_ms=duration_ms)
