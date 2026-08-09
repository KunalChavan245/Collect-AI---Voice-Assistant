"""
End-to-end simulated call, text-mode (no mic/speakers needed).

Usage:
    python scripts/demo_call.py --account ACC-10293 --profile default
    python scripts/demo_call.py --account ACC-55010 --profile empathetic_hardship --script hardship

Drives the full pipeline: dialogue state machine -> RAG retrieval -> LLM
generation -> guardrail check -> TTS synthesis (real edge-tts audio files
written to logs/audio/), and prints which ASR endpointing profile and TTS
prosody profile would be active for each turn — the part a transcript alone
wouldn't show.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_config
from app.dialogue.account import lookup_account
from app.integration.session import CallSession

SCRIPTS = {
    "pay_in_full": ["yes, this is me", "{ssn}", "Yes, I can pay that today."],
    "negotiate": ["yes, this is me", "{ssn}", "No, I can't pay all of that right now.", "Okay, the split payment works for me."],
    "hardship": ["yes, this is me", "{ssn}", "I actually lost my job last month and can't pay anything right now.", "Okay, sign me up for that."],
    "escalate": ["yes, this is me", "{ssn}", "I want to speak to a human representative."],
    "faq": ["yes, this is me", "{ssn}", "Will this affect my credit score?"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--account", default="ACC-10293")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--script", default="negotiate", choices=SCRIPTS.keys())
    args = parser.parse_args()

    account = lookup_account(args.account)
    if account is None:
        print(f"Unknown account {args.account}")
        return

    config = load_config(args.profile)
    # Use mock LLM automatically if no API key so this always runs offline.
    import os

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[no ANTHROPIC_API_KEY found -- using mock LLM for this run]\n")
        config.llm.provider = "mock"

    session = CallSession(config=config, account=account)

    print(f"=== Call start | account={account.account_id} profile={args.profile} ===\n")

    outcome, audio_path = session.start()
    _print_turn("ASSISTANT", outcome, audio_path)

    for user_line in SCRIPTS[args.script]:
        user_line = user_line.format(ssn=account.last4_ssn)
        print(f"CUSTOMER: {user_line}")
        outcome, audio_path = session.handle_text_turn(user_line)
        _print_turn("ASSISTANT", outcome, audio_path)
        if outcome.escalated:
            break

    final_outcome = "escalated" if outcome.escalated else "resolved"
    summary = session.end(final_outcome)
    print(f"=== Call end | outcome={summary.outcome} turns={summary.total_turns} "
          f"guardrail_trips={summary.guardrail_trips} duration={summary.total_duration_ms}ms ===")


def _print_turn(speaker: str, outcome, audio_path: str) -> None:
    flag = "" if outcome.guardrail.guardrail_passed else f"  [GUARDRAIL BLOCKED: {outcome.guardrail.unverified_numbers}]"
    print(
        f"{speaker} [{outcome.state.value}] "
        f"(endpointing={outcome.endpointing_context}, prosody={outcome.prosody_context}): "
        f"{outcome.bot_text}{flag}"
    )
    print(f"  -> audio: {audio_path}\n")


if __name__ == "__main__":
    main()
