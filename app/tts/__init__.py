from app.config import TTSConfig
from app.tts.base import SynthesisResult, TTSProvider


def get_tts_provider(cfg: TTSConfig) -> TTSProvider:
    if cfg.provider == "edge_tts":
        from app.tts.edge_tts_provider import EdgeTTSProvider

        return EdgeTTSProvider(cfg)
    if cfg.provider == "mock":
        from app.tts.mock_tts import MockTTS

        return MockTTS()
    raise ValueError(f"Unknown TTS provider: {cfg.provider}")


__all__ = ["TTSProvider", "SynthesisResult", "get_tts_provider"]
