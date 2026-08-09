"""Local Whisper ASR backend (faster-whisper). Runs fully offline once the
model is downloaded on first use — no API key, good for demos and for
keeping caller audio on-prem, which matters for a banking use case."""
from __future__ import annotations

import time

from app.asr.base import ASRProvider, TranscriptResult
from app.config import ASRConfig


class WhisperASR(ASRProvider):
    def __init__(self, cfg: ASRConfig):
        self.cfg = cfg
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.cfg.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio_path: str) -> TranscriptResult:
        model = self._load()
        start = time.monotonic()
        segments, info = model.transcribe(audio_path, language=self.cfg.language, vad_filter=False)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        duration_ms = int((time.monotonic() - start) * 1000)
        return TranscriptResult(
            text=text,
            confidence=float(getattr(info, "language_probability", 0.0) or 0.0),
            language=info.language,
            duration_ms=duration_ms,
        )
