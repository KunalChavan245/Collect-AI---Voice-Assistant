"""
Simulated bank CRM/dialer integration boundary.

In production this module would be the one place that talks to the bank's
actual systems: the dialer POSTs here to trigger an outbound call for an
account, and this service POSTs a disposition back to the CRM once the call
ends. Keeping this as a thin, isolated module means the real integration
work (auth, retries, the bank's specific schema) never leaks into dialogue/
ASR/TTS/RAG code — swapping the mock HTTP call for a real one is localized.
"""
from __future__ import annotations

from pydantic import BaseModel


class OutboundCallTrigger(BaseModel):
    account_id: str
    campaign: str = "past_due_reminder"
    profile: str = "default"


class CallDisposition(BaseModel):
    call_id: str
    account_id: str
    outcome: str  # "resolved" | "escalated" | "abandoned"
    total_turns: int
    guardrail_trips: int
    notes: str = ""


def post_disposition_to_crm(disposition: CallDisposition) -> dict:
    """
    Stand-in for the real CRM callback (e.g. an authenticated POST to the
    bank's case-management API). Returns what a 200 response would look
    like so the rest of the system can be built/tested against a stable
    contract before the real endpoint is available.
    """
    return {"status": "accepted", "crm_case_id": f"CASE-{disposition.call_id}", "echo": disposition.model_dump()}
