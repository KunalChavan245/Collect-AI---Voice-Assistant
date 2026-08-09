"""
Central configuration schema and loader.

Every tunable knob mentioned in the job spec (ASR endpointing, VAD thresholds,
TTS prosody) is modeled explicitly here instead of being buried in code, so a
non-engineer (or an interviewer) can see exactly what's adjustable and why.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


# --------------------------------------------------------------------------- #
# ASR: endpointing + VAD
# --------------------------------------------------------------------------- #
class EndpointingProfile(BaseModel):
    """
    How long the bot waits in silence before deciding the caller is done
    speaking. This is context-dependent in a real collections bot:
    a yes/no answer ends fast; a spoken-out-loud account number needs
    more patience because callers pause between digit groups.
    """
    silence_timeout_ms: int = Field(..., description="Silence duration that ends an utterance")
    min_speech_ms: int = Field(200, description="Minimum speech duration to count as an utterance (filters coughs/noise)")
    max_utterance_ms: int = Field(15000, description="Hard cap so a stuck-open mic can't hang the turn forever")


class VADConfig(BaseModel):
    engine: Literal["webrtcvad", "energy"] = "webrtcvad"
    aggressiveness: int = Field(2, ge=0, le=3, description="webrtcvad aggressiveness 0=lenient..3=strict")
    energy_threshold: float = Field(0.02, description="RMS energy floor for the 'energy' engine, tuned per noise floor")
    frame_ms: int = Field(30, description="VAD analysis frame size in ms (10/20/30 supported by webrtcvad)")


class ASRConfig(BaseModel):
    provider: Literal["whisper", "mock"] = "whisper"
    model_size: str = "base"
    language: str = "en"
    sample_rate: int = 16000
    vad: VADConfig = VADConfig()
    endpointing: dict[str, EndpointingProfile] = Field(
        default_factory=lambda: {
            "default": EndpointingProfile(silence_timeout_ms=700),
            "yes_no": EndpointingProfile(silence_timeout_ms=450, min_speech_ms=100),
            "numeric": EndpointingProfile(silence_timeout_ms=1200, max_utterance_ms=20000),
            "open_ended": EndpointingProfile(silence_timeout_ms=900, max_utterance_ms=20000),
        }
    )

    def endpointing_for(self, context: str) -> EndpointingProfile:
        return self.endpointing.get(context, self.endpointing["default"])


# --------------------------------------------------------------------------- #
# TTS: prosody
# --------------------------------------------------------------------------- #
class ProsodyProfile(BaseModel):
    """
    SSML-mappable prosody knobs. edge-tts accepts rate/volume/pitch as
    percentage or Hz offsets; other providers (Azure/Polly) take near-identical
    SSML <prosody> attributes, which is exactly why this is modeled as data
    rather than provider-specific code.
    """
    rate: str = "+0%"      # e.g. "-15%" to slow down for sensitive disclosures
    pitch: str = "+0Hz"    # e.g. "-10Hz" for a calmer, lower register
    volume: str = "+0%"
    pause_after_ms: int = 250  # extra pause inserted after this turn, for emphasis


class TTSConfig(BaseModel):
    provider: Literal["edge_tts", "mock"] = "edge_tts"
    voice: str = "en-US-AriaNeural"
    barge_in_enabled: bool = True
    prosody: dict[str, ProsodyProfile] = Field(
        default_factory=lambda: {
            "neutral": ProsodyProfile(),
            "empathetic_disclosure": ProsodyProfile(rate="-12%", pitch="-8Hz", pause_after_ms=500),
            "numeric_readout": ProsodyProfile(rate="-20%", pause_after_ms=400),
            "urgent_reminder": ProsodyProfile(rate="+5%", pitch="+3Hz", pause_after_ms=200),
        }
    )

    def prosody_for(self, context: str) -> ProsodyProfile:
        return self.prosody.get(context, self.prosody["neutral"])


# --------------------------------------------------------------------------- #
# LLM + RAG
# --------------------------------------------------------------------------- #
class LLMConfig(BaseModel):
    provider: Literal["claude", "mock"] = "claude"
    model: str = "claude-sonnet-5"
    temperature: float = 0.3
    max_tokens: int = 400


class RAGConfig(BaseModel):
    engine: Literal["tfidf", "chroma"] = "tfidf"
    corpus_dir: str = "app/rag/corpus"
    persist_dir: str = ".chroma"
    collection_name: str = "collections_policy"
    top_k: int = 3


class AppConfig(BaseModel):
    profile_name: str = "default"
    asr: ASRConfig = ASRConfig()
    tts: TTSConfig = TTSConfig()
    llm: LLMConfig = LLMConfig()
    rag: RAGConfig = RAGConfig()


def load_config(profile: str = "default") -> AppConfig:
    """Load a named YAML profile from configs/, falling back to code defaults for anything unset."""
    path = CONFIG_DIR / f"{profile}.yaml"
    data = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    data["profile_name"] = profile
    return AppConfig(**data)


def active_profile() -> str:
    return os.environ.get("COLLECTAI_PROFILE", "default")
