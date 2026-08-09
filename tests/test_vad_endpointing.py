"""Tests the endpointing decision logic against synthetic audio: a burst of
a loud tone (standing in for speech) followed by silence. Verifies that
tightening/loosening the configured silence_timeout_ms changes exactly when
the utterance is considered 'ended' -- the behavior a resume bullet like
'tune ASR endpointing settings' should actually be able to demonstrate."""
from __future__ import annotations

import math
import wave
from pathlib import Path

import pytest

from app.asr.vad import detect_endpoint
from app.config import EndpointingProfile, VADConfig


def _write_tone_then_silence(path: str, sample_rate: int, speech_ms: int, silence_ms: int, amplitude: int = 12000):
    n_speech = int(sample_rate * speech_ms / 1000)
    n_silence = int(sample_rate * silence_ms / 1000)
    freq = 220.0

    frames = bytearray()
    for i in range(n_speech):
        sample = int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
        frames += sample.to_bytes(2, "little", signed=True)
    for _ in range(n_silence):
        frames += (0).to_bytes(2, "little", signed=True)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


@pytest.fixture
def sample_wav(tmp_path: Path) -> str:
    path = str(tmp_path / "utterance.wav")
    # 800ms of "speech", then 2000ms of silence
    _write_tone_then_silence(path, sample_rate=16000, speech_ms=800, silence_ms=2000)
    return path


def _energy_vad(aggressiveness_irrelevant=None) -> VADConfig:
    return VADConfig(engine="energy", energy_threshold=0.05, frame_ms=30)


def test_short_silence_timeout_ends_utterance_early(sample_wav):
    profile = EndpointingProfile(silence_timeout_ms=300, min_speech_ms=100, max_utterance_ms=15000)
    result = detect_endpoint(sample_wav, _energy_vad(), profile)
    assert result.speech_detected
    assert result.reason == "silence_timeout"
    # should end shortly after the 800ms speech burst + 300ms silence timeout
    assert result.utterance_end_ms < 800 + 350


def test_long_silence_timeout_delays_the_end_of_turn_decision(sample_wav):
    """A longer silence_timeout doesn't move where speech actually ended
    (utterance_end_ms), it delays how long the endpointer waits before
    declaring the turn over (decision_ms) -- exactly the latency/patience
    tradeoff this setting exists to tune."""
    short_profile = EndpointingProfile(silence_timeout_ms=300, min_speech_ms=100, max_utterance_ms=15000)
    long_profile = EndpointingProfile(silence_timeout_ms=1800, min_speech_ms=100, max_utterance_ms=15000)

    short_result = detect_endpoint(sample_wav, _energy_vad(), short_profile)
    long_result = detect_endpoint(sample_wav, _energy_vad(), long_profile)

    assert long_result.utterance_end_ms == short_result.utterance_end_ms
    assert long_result.decision_ms > short_result.decision_ms
    assert long_result.decision_ms - long_result.utterance_end_ms >= 1800


def test_min_speech_ms_filters_out_noise_blip(tmp_path: Path):
    path = str(tmp_path / "blip.wav")
    _write_tone_then_silence(path, sample_rate=16000, speech_ms=50, silence_ms=1000)  # too short to count
    profile = EndpointingProfile(silence_timeout_ms=300, min_speech_ms=200, max_utterance_ms=15000)
    result = detect_endpoint(path, _energy_vad(), profile)
    assert not result.speech_detected
    assert result.reason == "no_speech"


def test_max_utterance_ms_hard_caps_long_speech(tmp_path: Path):
    path = str(tmp_path / "long.wav")
    _write_tone_then_silence(path, sample_rate=16000, speech_ms=5000, silence_ms=0)
    profile = EndpointingProfile(silence_timeout_ms=99999, min_speech_ms=100, max_utterance_ms=2000)
    result = detect_endpoint(path, _energy_vad(), profile)
    assert result.reason == "max_duration"
    # frame-quantized: capped at the first frame boundary at/after max_utterance_ms
    assert profile.max_utterance_ms <= result.utterance_end_ms < profile.max_utterance_ms + 30
