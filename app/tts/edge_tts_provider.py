"""Microsoft Edge neural TTS backend (via the edge-tts library). Free, no API
key, and accepts rate/pitch/volume prosody params directly — the same knobs
a production SSML <prosody> tag exposes on Azure/Polly, which is why the
config schema mirrors them 1:1."""
from __future__ import annotations

import asyncio
import time
import wave
import contextlib

from app.config import ProsodyProfile, TTSConfig
from app.tts.base import SynthesisResult, TTSProvider


class EdgeTTSProvider(TTSProvider):
    def __init__(self, cfg: TTSConfig):
        self.cfg = cfg

    def synthesize(self, text: str, prosody: ProsodyProfile, out_path: str) -> SynthesisResult:
        start = time.monotonic()
        asyncio.run(self._synth(text, prosody, out_path))
        duration_ms = int((time.monotonic() - start) * 1000)
        return SynthesisResult(audio_path=out_path, duration_ms=duration_ms)

    async def _synth(self, text: str, prosody: ProsodyProfile, out_path: str) -> None:
        import edge_tts

        communicate = edge_tts.Communicate(
            text,
            self.cfg.voice,
            rate=prosody.rate,
            pitch=prosody.pitch,
            volume=prosody.volume,
        )
        await communicate.save(out_path)
