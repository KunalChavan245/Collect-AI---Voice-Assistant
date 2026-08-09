"""
CallSession: one live call's worth of state. This is the integration seam —
both the FastAPI websocket handler and the CLI demo script drive a call
through this exact same class, so 'the bot' behaves identically whether it's
reached over a real audio stream or a text-only simulation. In a real
deployment this is also where the bank's telephony/CRM webhook would attach.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from app.asr import get_asr_provider
from app.asr.vad import detect_endpoint
from app.config import AppConfig
from app.dialogue.account import Account
from app.dialogue.state_machine import DialogueManager, TurnOutcome
from app.metrics.logger import CallLogger, CallSummary, TurnMetric
from app.tts import get_tts_provider


@dataclass
class CallSession:
    config: AppConfig
    account: Account
    audio_out_dir: str = "logs/audio"

    def __post_init__(self):
        self.dialogue = DialogueManager(config=self.config, account=self.account)
        self.asr = get_asr_provider(self.config.asr)
        self.tts = get_tts_provider(self.config.tts)
        self.logger = CallLogger()
        self.turn_index = 0
        self._guardrail_trips = 0
        os.makedirs(self.audio_out_dir, exist_ok=True)

    # -- lifecycle -------------------------------------------------------- #
    def start(self) -> tuple[TurnOutcome, str]:
        outcome = self.dialogue.opening_turn()
        audio_path = self._speak(outcome)
        self._log_turn(outcome, asr_latency_ms=None, tts_latency_ms=0, barge_in=False)
        return outcome, audio_path

    def handle_audio_turn(self, audio_path: str, context_hint: str = "default") -> tuple[TurnOutcome, str]:
        """Full path: run VAD/endpointing over the recorded audio, transcribe,
        advance dialogue, synthesize the reply."""
        endpointing = self.config.asr.endpointing_for(context_hint)
        endpoint = detect_endpoint(audio_path, self.config.asr.vad, endpointing)

        transcript = self.asr.transcribe(audio_path)
        outcome = self.dialogue.handle_customer_turn(transcript.text)
        out_audio = self._speak(outcome)

        self._log_turn(
            outcome,
            asr_latency_ms=transcript.duration_ms,
            tts_latency_ms=None,
            barge_in=False,
            endpoint_reason=endpoint.reason,
        )
        return outcome, out_audio

    def handle_text_turn(self, user_text: str) -> tuple[TurnOutcome, str]:
        """Text-mode path for the CLI demo / tests — skips ASR entirely but
        exercises dialogue -> RAG -> LLM -> guardrails -> TTS identically."""
        outcome = self.dialogue.handle_customer_turn(user_text)
        out_audio = self._speak(outcome)
        self._log_turn(outcome, asr_latency_ms=None, tts_latency_ms=None, barge_in=False)
        return outcome, out_audio

    def end(self, outcome_label: str) -> CallSummary:
        summary = CallSummary(
            call_id=self.logger.call_id,
            profile=self.config.profile_name,
            total_turns=self.turn_index,
            escalated=(outcome_label == "escalated"),
            outcome=outcome_label,
            total_duration_ms=self.logger.elapsed_ms(),
            guardrail_trips=self._guardrail_trips,
        )
        self.logger.log_call_summary(summary)
        return summary

    # -- internals --------------------------------------------------------- #
    def _speak(self, outcome: TurnOutcome) -> str:
        prosody = self.config.tts.prosody_for(outcome.prosody_context)
        out_path = os.path.join(self.audio_out_dir, f"{self.logger.call_id}_{self.turn_index}.mp3")
        result = self.tts.synthesize(outcome.bot_text, prosody, out_path)
        return result.audio_path

    def _log_turn(self, outcome: TurnOutcome, asr_latency_ms, tts_latency_ms, barge_in, endpoint_reason: str = "n/a") -> None:
        if not outcome.guardrail.guardrail_passed:
            self._guardrail_trips += 1
        self.logger.log_turn(
            TurnMetric(
                call_id=self.logger.call_id,
                turn_index=self.turn_index,
                state=outcome.state.value,
                asr_latency_ms=asr_latency_ms,
                llm_latency_ms=None,
                tts_latency_ms=tts_latency_ms,
                endpointing_context=outcome.endpointing_context,
                prosody_context=outcome.prosody_context,
                guardrail_passed=outcome.guardrail.guardrail_passed,
                unverified_numbers=outcome.guardrail.unverified_numbers,
                barge_in=barge_in,
            )
        )
        self.turn_index += 1
