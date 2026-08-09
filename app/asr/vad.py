"""
Voice Activity Detection + endpointing.

This is the piece most "prompt engineer" style candidates never touch: it
decides *when a turn is over*. Get it wrong and the bot either cuts callers
off mid-sentence (too aggressive) or leaves dead air after every answer
(too lenient). Both directly hurt call containment and caller trust.

Two VAD engines are supported:
  - webrtcvad: frame-level speech/silence classification (real, used in
    production telephony stacks)
  - energy: simple RMS-threshold fallback, useful when webrtcvad's C
    extension isn't available on a given platform, and good for demoing
    what a "cheap" VAD gets wrong compared to a real one.
"""
from __future__ import annotations

import audioop
import contextlib
import wave
from dataclasses import dataclass

from app.config import EndpointingProfile, VADConfig


@dataclass
class EndpointResult:
    speech_detected: bool
    utterance_end_ms: int | None  # where speech actually stopped in the audio
    reason: str  # "silence_timeout" | "max_duration" | "no_speech"
    decision_ms: int | None = None  # elapsed time when the endpointer *declared* the turn over
    # (decision_ms - utterance_end_ms) is the added latency the configured
    # silence_timeout_ms buys you: longer timeout = later decision = same
    # utterance_end_ms but more room for trailing words before cutting in.


def _read_wav_frames(path: str, frame_ms: int):
    with contextlib.closing(wave.open(path, "rb")) as wf:
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        n_channels = wf.getnchannels()
        frame_bytes = int(sample_rate * (frame_ms / 1000.0)) * sample_width * n_channels
        pcm = wf.readframes(wf.getnframes())
        for i in range(0, len(pcm) - frame_bytes, frame_bytes):
            yield pcm[i : i + frame_bytes]
        return sample_rate, sample_width, n_channels


def _frame_is_speech_energy(frame: bytes, sample_width: int, threshold: float) -> bool:
    if not frame:
        return False
    rms = audioop.rms(frame, sample_width)
    # normalize to 0..1 assuming 16-bit PCM
    max_val = float(2 ** (8 * sample_width - 1))
    return (rms / max_val) > threshold


def _frame_is_speech_webrtc(frame: bytes, sample_rate: int, aggressiveness: int) -> bool:
    try:
        import webrtcvad
    except ImportError:
        # graceful degrade to energy-based if the optional dep isn't installed
        return _frame_is_speech_energy(frame, 2, 0.02)
    vad = webrtcvad.Vad(aggressiveness)
    try:
        return vad.is_speech(frame, sample_rate)
    except Exception:
        return False


def detect_endpoint(audio_path: str, vad_cfg: VADConfig, endpointing: EndpointingProfile) -> EndpointResult:
    """
    Walk the recorded audio frame-by-frame simulating streaming VAD, and
    apply the configured endpointing profile: track cumulative speech time
    and trailing silence time, and decide where the utterance actually ends.
    """
    frame_ms = vad_cfg.frame_ms
    speech_ms = 0
    trailing_silence_ms = 0
    utterance_end_ms = 0
    elapsed_ms = 0
    any_speech = False

    with contextlib.closing(wave.open(audio_path, "rb")) as wf:
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        n_channels = wf.getnchannels()
        frame_bytes = int(sample_rate * (frame_ms / 1000.0)) * sample_width * n_channels
        pcm = wf.readframes(wf.getnframes())

    for i in range(0, max(len(pcm) - frame_bytes, 0), frame_bytes):
        frame = pcm[i : i + frame_bytes]
        if vad_cfg.engine == "webrtcvad" and sample_width == 2 and n_channels == 1:
            is_speech = _frame_is_speech_webrtc(frame, sample_rate, vad_cfg.aggressiveness)
        else:
            is_speech = _frame_is_speech_energy(frame, sample_width, vad_cfg.energy_threshold)

        elapsed_ms += frame_ms
        if is_speech:
            any_speech = True
            speech_ms += frame_ms
            trailing_silence_ms = 0
            utterance_end_ms = elapsed_ms
        else:
            trailing_silence_ms += frame_ms

        if any_speech and speech_ms >= endpointing.min_speech_ms and trailing_silence_ms >= endpointing.silence_timeout_ms:
            return EndpointResult(True, utterance_end_ms, "silence_timeout", decision_ms=elapsed_ms)

        if elapsed_ms >= endpointing.max_utterance_ms:
            return EndpointResult(any_speech, elapsed_ms, "max_duration", decision_ms=elapsed_ms)

    if not any_speech or speech_ms < endpointing.min_speech_ms:
        return EndpointResult(False, None, "no_speech", decision_ms=None)

    return EndpointResult(True, utterance_end_ms or elapsed_ms, "max_duration", decision_ms=elapsed_ms)
