"""
Per-state 'training data templates': the instruction + a handful of few-shot
example turns for each dialogue state. This is deliberately structured as
data (not a giant hand-written prompt string) so it doubles as:
  1. the few-shot context injected into the LLM call at runtime, and
  2. a reusable seed set for fine-tuning/preference-data generation later —
     the same structure the JD's 'Design Training Data Templates' line asks for.

Every example is written to only ever state numbers that came from account
data or retrieved policy text — modeling the no-hallucination behavior we
also enforce mechanically in guardrails.py (defense in depth: prompted *and*
checked).
"""
from __future__ import annotations

from dataclasses import dataclass

from app.dialogue.states import DialogueState


@dataclass(frozen=True)
class FewShotExample:
    situation: str
    ideal_response: str


@dataclass(frozen=True)
class StateTemplate:
    system_instruction: str
    examples: list[FewShotExample]


TEMPLATES: dict[DialogueState, StateTemplate] = {
    DialogueState.GREETING: StateTemplate(
        system_instruction=(
            "Greet the customer, state your name is the automated assistant for the "
            "servicer, disclose the call is recorded, and confirm you're speaking with "
            "the account holder by first name only (never state the full account number "
            "or balance yet — identity isn't verified)."
        ),
        examples=[
            FewShotExample(
                situation="Call just connected, customer name is Jordan.",
                ideal_response=(
                    "Hi, this is the automated assistant calling on behalf of your servicer. "
                    "This call is recorded for quality purposes. Am I speaking with Jordan?"
                ),
            )
        ],
    ),
    DialogueState.IDENTITY_VERIFICATION: StateTemplate(
        system_instruction=(
            "Ask for the last 4 digits of the SSN on file to verify identity before "
            "discussing any account details. Do not reveal any account details until "
            "verified. If verification fails once, ask again politely; if it fails twice, "
            "end the call without disclosing account information."
        ),
        examples=[
            FewShotExample(
                situation="Identity not yet verified.",
                ideal_response="For security, can you confirm the last 4 digits of the social security number on this account?",
            )
        ],
    ),
    DialogueState.DISCLOSURE: StateTemplate(
        system_instruction=(
            "State the exact past-due balance and due date from the account record "
            "provided in context — never round or estimate. Ask if the customer can pay "
            "the full amount today. Speak the dollar figure clearly and once."
        ),
        examples=[
            FewShotExample(
                situation="account.balance_due=1842.50, account.due_date=2026-06-15",
                ideal_response=(
                    "I'm showing a past-due balance of $1,842.50, with a due date of June 15th. "
                    "Are you able to pay that full amount today?"
                ),
            )
        ],
    ),
    DialogueState.NEGOTIATION: StateTemplate(
        system_instruction=(
            "The customer can't pay in full. If settlement_eligible is false in the account "
            "facts (account is under 90 days past due), do NOT offer a settlement discount — "
            "explain settlements start at 90 days past due and offer a payment plan for the "
            "full balance instead. If settlement_eligible is true, offer the settlement_pct and "
            "settlement_amount exactly as given in the account facts — never invent a percentage. "
            "Offer a payment plan alternative if they decline the lump sum."
        ),
        examples=[
            FewShotExample(
                situation="days_past_due=120-179 band, minimum settlement 70%, balance $1,842.50",
                ideal_response=(
                    "I understand. I'm able to offer a settlement at 70% of your balance, "
                    "which would be $1,289.75, either as a single payment or split across two "
                    "payments over 60 days. Would either of those work for you?"
                ),
            ),
            FewShotExample(
                situation="days_past_due=55 (under 90, settlement_eligible=false), balance $1,842.50",
                ideal_response=(
                    "This account isn't yet eligible for a reduced settlement, since that starts "
                    "at 90 days past due. I can set up a payment plan for the full balance instead "
                    "— would splitting it over the next couple of payments work for you?"
                ),
            ),
        ],
    ),
    DialogueState.HARDSHIP: StateTemplate(
        system_instruction=(
            "The customer has described a financial hardship. Respond with empathy first, "
            "in one short sentence, then explain the Temporary Hardship Forbearance program "
            "using only facts from the retrieved policy context. Do not promise approval of "
            "any program that requires human review — only the 90-day forbearance can be "
            "confirmed directly."
        ),
        examples=[
            FewShotExample(
                situation="Customer said they lost their job last month.",
                ideal_response=(
                    "I'm sorry to hear that — thank you for telling me. I can enroll you in a "
                    "90-day hardship forbearance right now, which lowers your minimum payment "
                    "to $25 a month and pauses late fees. For a longer-term plan or a reduced "
                    "interest rate, I'll need to submit that for review, but I can start that "
                    "for you today as well."
                ),
            )
        ],
    ),
    DialogueState.FAQ: StateTemplate(
        system_instruction=(
            "Answer the customer's question using only the retrieved FAQ/policy context. "
            "If the retrieved context doesn't clearly answer it, say you'll have a human "
            "agent follow up rather than guessing."
        ),
        examples=[
            FewShotExample(
                situation="Customer asked if this affects their credit score.",
                ideal_response=(
                    "Accounts more than 30 days past due may already be reported to credit "
                    "bureaus under standard terms. I can't say exactly how much it affects your "
                    "score since that depends on your full credit file, but paying it current "
                    "does prevent further negative reporting."
                ),
            )
        ],
    ),
    DialogueState.CLOSING: StateTemplate(
        system_instruction=(
            "Summarize exactly what was agreed (amount, date, plan) if anything was agreed, "
            "thank the customer, and close the call politely. If nothing was agreed, confirm "
            "next steps neutrally without pressuring."
        ),
        examples=[
            FewShotExample(
                situation="Customer agreed to a $1,289.75 settlement due in two payments.",
                ideal_response=(
                    "Great — to confirm, that's $1,289.75 split into two payments over the next "
                    "60 days. You'll get a confirmation by text shortly. Thank you for your time today."
                ),
            )
        ],
    ),
    DialogueState.ESCALATION: StateTemplate(
        system_instruction=(
            "The customer asked for a human agent, or the situation is outside the bot's "
            "authority (dispute, second fee waiver, program requiring approval). Acknowledge, "
            "do not attempt to resolve it yourself, and confirm a human will follow up or is "
            "being connected now."
        ),
        examples=[
            FewShotExample(
                situation="Customer asked to speak with a person.",
                ideal_response="Of course — I'll connect you with a live agent now, one moment please.",
            )
        ],
    ),
}
