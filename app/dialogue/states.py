"""
Dialogue states for a collections call, and the metadata each state carries
that downstream ASR/TTS/RAG configuration keys off of. This is the mechanism
that makes 'deep configuration' actually contextual instead of static: the
bot doesn't use one endpointing/prosody setting for the whole call, it
switches per state.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DialogueState(str, Enum):
    GREETING = "greeting"
    IDENTITY_VERIFICATION = "identity_verification"
    DISCLOSURE = "disclosure"
    NEGOTIATION = "negotiation"
    HARDSHIP = "hardship"
    FAQ = "faq"
    CLOSING = "closing"
    ESCALATION = "escalation"


@dataclass(frozen=True)
class StateMeta:
    endpointing_context: str   # key into ASRConfig.endpointing
    prosody_context: str       # key into TTSConfig.prosody
    rag_topic_boost: list[str]


STATE_META: dict[DialogueState, StateMeta] = {
    DialogueState.GREETING: StateMeta("open_ended", "neutral", []),
    DialogueState.IDENTITY_VERIFICATION: StateMeta("numeric", "numeric_readout", []),
    DialogueState.DISCLOSURE: StateMeta("yes_no", "empathetic_disclosure", ["fees"]),
    DialogueState.NEGOTIATION: StateMeta("open_ended", "neutral", ["settlement", "fees"]),
    DialogueState.HARDSHIP: StateMeta("open_ended", "empathetic_disclosure", ["hardship", "fees"]),
    DialogueState.FAQ: StateMeta("open_ended", "neutral", ["general"]),
    DialogueState.CLOSING: StateMeta("yes_no", "neutral", []),
    DialogueState.ESCALATION: StateMeta("open_ended", "urgent_reminder", []),
}


HARDSHIP_KEYWORDS = {
    "lost my job", "laid off", "unemployed", "medical", "hospital", "surgery",
    "can't afford", "cannot afford", "disability", "divorce", "behind on everything",
}

ESCALATION_KEYWORDS = {"speak to a human", "talk to a person", "human agent", "representative", "supervisor"}

DISPUTE_KEYWORDS = {"dispute", "not mine", "already paid", "wasn't me", "fraud"}
