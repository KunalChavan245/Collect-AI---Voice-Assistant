"""
FastAPI service. Endpoints:

  POST /crm/trigger-call     - simulated dialer/CRM asks us to start a call for an account
  POST /calls/{call_id}/turn - send one customer utterance (text), get the bot's reply + audio
  POST /calls/{call_id}/end  - close the call, post disposition back to the CRM
  GET  /metrics               - aggregated bot performance dashboard
  WS   /calls/{call_id}/stream - streaming audio turn (upload a wav, get transcript+reply+audio back)
"""
from __future__ import annotations

import os
import shutil
import tempfile

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from app.config import load_config
from app.dialogue.account import lookup_account
from app.integration.crm_webhook import CallDisposition, OutboundCallTrigger, post_disposition_to_crm
from app.integration.session import CallSession
from app.metrics.dashboard import compute_dashboard

app = FastAPI(title="CollectAI", version="0.1.0")

_ACTIVE_SESSIONS: dict[str, CallSession] = {}


class TurnRequest(BaseModel):
    text: str


class TurnResponse(BaseModel):
    call_id: str
    state: str
    bot_text: str
    audio_path: str
    endpointing_context: str
    prosody_context: str
    guardrail_passed: bool
    unverified_numbers: list[str]
    escalated: bool


@app.post("/crm/trigger-call")
def trigger_call(payload: OutboundCallTrigger) -> TurnResponse:
    account = lookup_account(payload.account_id)
    if account is None:
        raise HTTPException(404, f"No account {payload.account_id}")

    config = load_config(payload.profile)
    if config.llm.provider == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        config.llm.provider = "mock"  # keep the API usable without a key, same as scripts/demo_call.py
    session = CallSession(config=config, account=account)
    outcome, audio_path = session.start()
    _ACTIVE_SESSIONS[session.logger.call_id] = session

    return TurnResponse(
        call_id=session.logger.call_id,
        state=outcome.state.value,
        bot_text=outcome.bot_text,
        audio_path=audio_path,
        endpointing_context=outcome.endpointing_context,
        prosody_context=outcome.prosody_context,
        guardrail_passed=outcome.guardrail.guardrail_passed,
        unverified_numbers=outcome.guardrail.unverified_numbers,
        escalated=outcome.escalated,
    )


@app.post("/calls/{call_id}/turn")
def call_turn(call_id: str, payload: TurnRequest) -> TurnResponse:
    session = _ACTIVE_SESSIONS.get(call_id)
    if session is None:
        raise HTTPException(404, f"No active call {call_id}")

    outcome, audio_path = session.handle_text_turn(payload.text)
    return TurnResponse(
        call_id=call_id,
        state=outcome.state.value,
        bot_text=outcome.bot_text,
        audio_path=audio_path,
        endpointing_context=outcome.endpointing_context,
        prosody_context=outcome.prosody_context,
        guardrail_passed=outcome.guardrail.guardrail_passed,
        unverified_numbers=outcome.guardrail.unverified_numbers,
        escalated=outcome.escalated,
    )


@app.websocket("/calls/{call_id}/stream")
async def call_stream(websocket, call_id: str):  # type: ignore[no-untyped-def]
    """Accepts one uploaded wav chunk per message (bytes), runs VAD/endpointing
    + ASR + dialogue + TTS, and sends back the reply audio path as JSON."""
    await websocket.accept()
    session = _ACTIVE_SESSIONS.get(call_id)
    if session is None:
        await websocket.send_json({"error": f"No active call {call_id}"})
        await websocket.close()
        return

    try:
        while True:
            data = await websocket.receive_bytes()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            try:
                outcome, audio_path = session.handle_audio_turn(tmp_path)
                await websocket.send_json(
                    {
                        "state": outcome.state.value,
                        "bot_text": outcome.bot_text,
                        "audio_path": audio_path,
                        "guardrail_passed": outcome.guardrail.guardrail_passed,
                        "escalated": outcome.escalated,
                    }
                )
            finally:
                os.unlink(tmp_path)
    except Exception:
        await websocket.close()


@app.post("/calls/{call_id}/end")
def end_call(call_id: str, outcome: str = "resolved") -> dict:
    session = _ACTIVE_SESSIONS.pop(call_id, None)
    if session is None:
        raise HTTPException(404, f"No active call {call_id}")

    summary = session.end(outcome)
    disposition = CallDisposition(
        call_id=call_id,
        account_id=session.account.account_id,
        outcome=summary.outcome,
        total_turns=summary.total_turns,
        guardrail_trips=summary.guardrail_trips,
    )
    return post_disposition_to_crm(disposition)


@app.get("/metrics")
def metrics() -> dict:
    return compute_dashboard()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
