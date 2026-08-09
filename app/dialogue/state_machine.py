"""
The call orchestrator: owns dialogue state, decides transitions from simple
keyword/intent heuristics (kept intentionally lightweight — a real system
would swap this for a trained intent classifier without touching anything
else here, same adapter philosophy as ASR/TTS/LLM), and on each turn drives
RAG retrieval -> LLM generation -> guardrail check, while exposing the
per-turn ASR endpointing context and TTS prosody context for the caller
(app/main.py) to apply.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.config import AppConfig
from app.dialogue.account import Account, settlement_band
from app.dialogue.states import DISPUTE_KEYWORDS, ESCALATION_KEYWORDS, HARDSHIP_KEYWORDS, STATE_META, DialogueState
from app.llm import get_llm_provider
from app.llm.orchestrator import TurnResult, generate_turn
from app.rag import build_retriever


def _contains_any(text: str, keywords: set[str]) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in keywords)


@dataclass
class TurnOutcome:
    bot_text: str
    state: DialogueState
    endpointing_context: str
    prosody_context: str
    guardrail: TurnResult
    verified: bool = False
    escalated: bool = False


@dataclass
class DialogueManager:
    config: AppConfig
    account: Account
    state: DialogueState = DialogueState.GREETING
    history: list[str] = field(default_factory=list)
    _verify_attempts: int = 0
    _pre_faq_state: DialogueState | None = None

    def __post_init__(self):
        self._llm = get_llm_provider(self.config.llm)
        self._retriever = build_retriever(self.config.rag)

    # -- public API ---------------------------------------------------- #
    def opening_turn(self) -> TurnOutcome:
        """The bot speaks first (greeting) before any customer input."""
        return self._respond(user_utterance="(call connected)")

    def handle_customer_turn(self, user_utterance: str) -> TurnOutcome:
        self.history.append(f"CUSTOMER: {user_utterance}")
        self._advance_state(user_utterance)
        outcome = self._respond(user_utterance)
        self.history.append(f"ASSISTANT: {outcome.bot_text}")
        return outcome

    # -- state transition logic ----------------------------------------- #
    def _advance_state(self, user_utterance: str) -> None:
        if _contains_any(user_utterance, ESCALATION_KEYWORDS):
            self.state = DialogueState.ESCALATION
            return

        if _contains_any(user_utterance, DISPUTE_KEYWORDS):
            self.state = DialogueState.ESCALATION
            return

        if self.state == DialogueState.GREETING:
            self.state = DialogueState.IDENTITY_VERIFICATION
            return

        if self.state == DialogueState.IDENTITY_VERIFICATION:
            digits = "".join(ch for ch in user_utterance if ch.isdigit())
            if digits == self.account.last4_ssn:
                self.state = DialogueState.DISCLOSURE
            else:
                self._verify_attempts += 1
                if self._verify_attempts >= 2:
                    self.state = DialogueState.ESCALATION
                # else: stay in IDENTITY_VERIFICATION, ask again
            return

        if self.state == DialogueState.DISCLOSURE:
            if _contains_any(user_utterance, HARDSHIP_KEYWORDS):
                self.state = DialogueState.HARDSHIP
            elif "?" in user_utterance:
                self._pre_faq_state = self.state
                self.state = DialogueState.FAQ
            elif any(w in user_utterance.lower() for w in ["yes", "can pay", "pay now", "pay in full"]):
                self.state = DialogueState.CLOSING
            else:
                self.state = DialogueState.NEGOTIATION
            return

        if self.state == DialogueState.NEGOTIATION:
            if _contains_any(user_utterance, HARDSHIP_KEYWORDS):
                self.state = DialogueState.HARDSHIP
            elif any(w in user_utterance.lower() for w in ["agree", "works", "yes", "okay", "deal"]):
                self.state = DialogueState.CLOSING
            return

        if self.state == DialogueState.HARDSHIP:
            if any(w in user_utterance.lower() for w in ["okay", "yes", "agree", "sign me up"]):
                self.state = DialogueState.CLOSING
            return

        if self.state == DialogueState.FAQ:
            self.state = self._pre_faq_state or DialogueState.CLOSING
            return

    # -- turn generation -------------------------------------------------- #
    def _respond(self, user_utterance: str) -> TurnOutcome:
        meta = STATE_META[self.state]
        account_facts = self._account_facts_for_state()
        retrieved = self._retriever.retrieve(user_utterance, self.config.rag.top_k, topic_boost=meta.rag_topic_boost)
        retrieved_texts = [r.chunk.text for r in retrieved]

        result = generate_turn(
            llm=self._llm,
            state=self.state,
            account_facts=account_facts,
            retrieved_texts=retrieved_texts,
            history=self.history,
            user_utterance=user_utterance,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
        )

        return TurnOutcome(
            bot_text=result.text,
            state=self.state,
            endpointing_context=meta.endpointing_context,
            prosody_context=meta.prosody_context,
            guardrail=result,
            escalated=(self.state == DialogueState.ESCALATION),
        )

    def _account_facts_for_state(self) -> dict:
        facts: dict = {
            "balance_due": self.account.balance_due,
            "due_date": self.account.due_date.isoformat(),
            "days_past_due": self.account.days_past_due,
        }
        if self.state == DialogueState.NEGOTIATION:
            band, pct = settlement_band(self.account.days_past_due)
            facts["settlement_band"] = band
            facts["settlement_eligible"] = band != "not yet eligible"
            if facts["settlement_eligible"]:
                facts["settlement_pct"] = round(pct * 100, 2)
                facts["settlement_amount"] = round(self.account.balance_due * pct, 2)
        return facts
