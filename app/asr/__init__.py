from app.asr.base import ASRProvider, TranscriptResult
from app.config import ASRConfig


def get_asr_provider(cfg: ASRConfig) -> ASRProvider:
    if cfg.provider == "whisper":
        from app.asr.whisper_asr import WhisperASR

        return WhisperASR(cfg)
    if cfg.provider == "mock":
        from app.asr.mock_asr import MockASR

        return MockASR()
    raise ValueError(f"Unknown ASR provider: {cfg.provider}")


__all__ = ["ASRProvider", "TranscriptResult", "get_asr_provider"]
