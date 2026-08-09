"""Deterministic offline LLM stand-in. Parses the structured STATE/FACTS
markers the orchestrator embeds in every prompt (see orchestrator.py) and
returns a state-appropriate, fact-grounded canned response. Lets the entire
pipeline — ASR config, RAG retrieval, guardrails, TTS prosody — run and be
demoed/tested with zero API key and zero network access."""
from __future__ import annotations

import json
import re

from app.llm.base import LLMProvider
from app.llm.orchestrator import FACTS_MARKER_RE, STATE_MARKER_RE

RETRIEVED_BLOCK_RE = re.compile(r"RETRIEVED POLICY CONTEXT:\n(.*?)\n\nCONVERSATION SO FAR:", re.DOTALL)


def _first_retrieved_snippet(user: str) -> str | None:
    """Pull the top-ranked retrieved chunk's answer text out of the
    orchestrator's structured prompt, so the mock LLM's FAQ answer visibly
    reflects what RAG actually retrieved instead of being a canned
    non-answer. Strips markdown headings/bullets and any internal authoring
    notes (e.g. 'The assistant should...') that aren't meant to be spoken."""
    block_match = RETRIEVED_BLOCK_RE.search(user)
    if not block_match:
        return None
    block = block_match.group(1).strip()
    if block == "- (none)":
        return None

    first_chunk = re.split(r"\n- ", block.lstrip("- "))[0]
    body_lines = [ln for ln in first_chunk.splitlines() if not ln.strip().startswith("#")]
    body = " ".join(ln.strip() for ln in body_lines if ln.strip())

    body = re.sub(r"^\*\*Q:.*?\*\*\s*", "", body)  # drop the "**Q: ...**" heading
    body = re.sub(r"^A:\s*", "", body)               # drop the "A:" answer marker
    body = re.split(r"\s+The assistant (?:should|must|may)\b", body)[0]  # drop authoring notes
    body = body.strip()
    return body[:280].rstrip() if body else None


class MockLLM(LLMProvider):
    def complete(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        state_match = STATE_MARKER_RE.search(user)
        facts_match = FACTS_MARKER_RE.search(user)
        state = state_match.group(1) if state_match else ""
        facts = json.loads(facts_match.group(1)) if facts_match else {}

        if state == "greeting":
            return "Hi, this is the automated assistant calling on behalf of your servicer. This call is recorded for quality purposes. Am I speaking with the account holder?"

        if state == "identity_verification":
            return "For security, can you confirm the last 4 digits of the social security number on this account?"

        if state == "disclosure":
            bal = facts.get("balance_due")
            due = facts.get("due_date", "the due date on file")
            if bal is not None:
                return f"I'm showing a past-due balance of ${bal:,.2f}, with a due date of {due}. Are you able to pay that full amount today?"
            return "I'm showing a past-due balance on this account. Are you able to pay the full amount today?"

        if state == "negotiation":
            if not facts.get("settlement_eligible", True):
                return (
                    "This account isn't yet eligible for a reduced settlement, since that requires "
                    "being 90 days or more past due. I can set up a payment plan for the full balance "
                    "instead — would a two-payment plan over the next month work for you?"
                )
            pct = facts.get("settlement_pct")
            amt = facts.get("settlement_amount")
            if pct is not None and amt is not None:
                return f"I'm able to offer a settlement at {pct}% of your balance, which comes to ${amt:,.2f}. Would that work for you, as a lump sum or split into installments?"
            return "I can offer a settlement option on this balance — let me pull up the exact terms for your account."

        if state == "hardship":
            return (
                "I'm sorry to hear that, thank you for telling me. I can enroll you in a 90-day "
                "hardship forbearance right now, which lowers your minimum payment to $25 a month "
                "and pauses late fees. For a longer-term plan I'll need to submit that for review."
            )

        if state == "faq":
            snippet = _first_retrieved_snippet(user)
            if snippet:
                return snippet
            return "That's a good question — let me have a human agent follow up with an accurate answer."

        if state == "closing":
            return "Thank you for your time today. You'll receive a confirmation shortly. Have a good day."

        if state == "escalation":
            return "Of course — I'll connect you with a live agent now, one moment please."

        return "Could you say that again, please?"
