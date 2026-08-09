"""
Ties together: per-state prompt template -> LLM call -> guardrail check ->
safe fallback on guardrail failure. This is the 'architecture, not just
prompting' piece — the LLM call is one step in a pipeline with a mechanical
safety net around it, not the whole system.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.dialogue.states import DialogueState
from app.llm.base import LLMProvider
from app.llm.guardrails import check_response
from app.llm.prompts.templates import TEMPLATES

STATE_MARKER_RE = re.compile(r"^STATE:\s*(\S+)\s*$", re.MULTILINE)
FACTS_MARKER_RE = re.compile(r"^ACCOUNT FACTS \(JSON\):\s*(\{.*\})\s*$", re.MULTILINE)


@dataclass
class TurnResult:
    text: str
    guardrail_passed: bool
    unverified_numbers: list[str]
    used_fallback: bool


def _build_system(state: DialogueState) -> str:
    template = TEMPLATES[state]
    lines = [template.system_instruction, "", "Few-shot examples of the expected style:"]
    for ex in template.examples:
        lines.append(f"- Situation: {ex.situation}\n  Response: {ex.ideal_response}")
    lines.append(
        "\nRespond only with the assistant's next spoken line, 1-3 sentences, no markdown, no labels."
    )
    return "\n".join(lines)


def _build_user(state: DialogueState, account_facts: dict, retrieved_texts: list[str], history: list[str], user_utterance: str) -> str:
    lines = [
        f"STATE: {state.value}",
        f"ACCOUNT FACTS (JSON): {json.dumps(account_facts)}",
        "RETRIEVED POLICY CONTEXT:",
    ]
    if retrieved_texts:
        lines.extend(f"- {t}" for t in retrieved_texts)
    else:
        lines.append("- (none)")
    lines.append("\nCONVERSATION SO FAR:")
    lines.extend(history[-6:])
    lines.append(f"\nCUSTOMER: {user_utterance}")
    return "\n".join(lines)


def _fallback_response(state: DialogueState) -> str:
    fallbacks = {
        DialogueState.GREETING: "Hi, this is the automated assistant calling on behalf of your servicer. This call is recorded. Am I speaking with the account holder?",
        DialogueState.IDENTITY_VERIFICATION: "For security, can you confirm the last 4 digits of the social security number on this account?",
        DialogueState.DISCLOSURE: "I have some account details to review with you, but I'm having trouble pulling them up precisely right now — let me connect you with a live agent to make sure you get accurate information.",
        DialogueState.NEGOTIATION: "I want to make sure I quote you the correct numbers — let me connect you with a live agent to go over payment options.",
        DialogueState.HARDSHIP: "I'm sorry to hear that. Let me connect you with a live agent who can go over the hardship assistance options accurately.",
        DialogueState.FAQ: "That's a good question — let me have a human agent follow up with an accurate answer.",
        DialogueState.CLOSING: "Thank you for your time today. Have a good day.",
        DialogueState.ESCALATION: "Of course — I'll connect you with a live agent now, one moment please.",
    }
    return fallbacks[state]


def generate_turn(
    llm: LLMProvider,
    state: DialogueState,
    account_facts: dict,
    retrieved_texts: list[str],
    history: list[str],
    user_utterance: str,
    temperature: float,
    max_tokens: int,
) -> TurnResult:
    system = _build_system(state)
    user = _build_user(state, account_facts, retrieved_texts, history, user_utterance)

    raw = llm.complete(system=system, user=user, temperature=temperature, max_tokens=max_tokens)
    guardrail = check_response(raw, account_facts, retrieved_texts)

    if guardrail.passed:
        return TurnResult(text=raw, guardrail_passed=True, unverified_numbers=[], used_fallback=False)

    return TurnResult(
        text=_fallback_response(state),
        guardrail_passed=False,
        unverified_numbers=guardrail.unverified_numbers,
        used_fallback=True,
    )
