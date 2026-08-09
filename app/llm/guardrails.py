"""
Numeric hallucination guardrail.

The prompt templates *tell* the model to only use numbers from account data
or retrieved policy text, but instructions alone aren't a guarantee — this
mechanically extracts every dollar figure and percentage the model actually
said and checks each one against an allow-list built from the real account
record + retrieved RAG chunks for that turn. Anything not traceable to a
source is flagged, and the orchestrator regenerates or falls back to a safe
templated response rather than reading an invented number to the caller.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DOLLAR_RE = re.compile(r"\$\s?([\d,]+(?:\.\d{1,2})?)")
PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%")


@dataclass
class GuardrailResult:
    passed: bool
    unverified_numbers: list[str]


def _normalize_amount(s: str) -> str:
    return s.replace(",", "").rstrip(".")


def extract_numbers(text: str) -> tuple[list[str], list[str]]:
    dollars = [_normalize_amount(m) for m in DOLLAR_RE.findall(text)]
    percents = [m for m in PERCENT_RE.findall(text)]
    return dollars, percents


def build_allowed_numbers(account_facts: dict, retrieved_texts: list[str]) -> set[str]:
    allowed: set[str] = set()

    for key in ("balance_due", "settlement_amount", "minimum_payment"):
        val = account_facts.get(key)
        if val is not None:
            allowed.add(_normalize_amount(f"{val:.2f}"))
            allowed.add(_normalize_amount(f"{val:.0f}"))

    for key in ("settlement_pct", "apr", "hardship_apr"):
        val = account_facts.get(key)
        if val is not None:
            allowed.add(str(val))
            allowed.add(str(int(val)) if float(val).is_integer() else f"{val:g}")
            allowed.add(f"{val:.1f}")

    # numbers appearing verbatim in retrieved policy text are allowed too
    # (e.g. "$35 late fee", "24.99%", "90 days")
    for text in retrieved_texts:
        d, p = extract_numbers(text)
        allowed.update(d)
        allowed.update(p)
        allowed.update(re.findall(r"\b\d+\b", text))

    return allowed


def check_response(response_text: str, account_facts: dict, retrieved_texts: list[str]) -> GuardrailResult:
    allowed = build_allowed_numbers(account_facts, retrieved_texts)
    dollars, percents = extract_numbers(response_text)

    unverified = []
    for d in dollars:
        if d not in allowed:
            unverified.append(f"${d}")
    for p in percents:
        if p not in allowed:
            unverified.append(f"{p}%")

    return GuardrailResult(passed=len(unverified) == 0, unverified_numbers=unverified)
