from app.config import load_config
from app.dialogue.account import lookup_account
from app.dialogue.state_machine import DialogueManager
from app.dialogue.states import DialogueState


def _manager(account_id="ACC-10293", profile="default"):
    cfg = load_config(profile)
    cfg.llm.provider = "mock"  # deterministic, no network/API key needed for tests
    account = lookup_account(account_id)
    return DialogueManager(config=cfg, account=account)


def _verify(mgr, ssn_digits: str):
    """Drive past greeting + identity verification: one turn to confirm
    presence (moves GREETING -> IDENTITY_VERIFICATION), one turn with the
    SSN digits (moves IDENTITY_VERIFICATION -> DISCLOSURE)."""
    mgr.opening_turn()
    mgr.handle_customer_turn("yes, this is me")
    return mgr.handle_customer_turn(ssn_digits)


def test_opening_turn_is_greeting():
    mgr = _manager()
    outcome = mgr.opening_turn()
    assert outcome.state == DialogueState.GREETING


def test_correct_identity_verification_advances_to_disclosure():
    mgr = _manager()
    outcome = _verify(mgr, "4821")  # matches ACC-10293's last4_ssn
    assert outcome.state == DialogueState.DISCLOSURE


def test_wrong_identity_twice_escalates():
    mgr = _manager()
    mgr.opening_turn()
    mgr.handle_customer_turn("yes, this is me")  # GREETING -> IDENTITY_VERIFICATION
    mgr.handle_customer_turn("0000")  # 1st wrong attempt, stays in IDENTITY_VERIFICATION
    outcome = mgr.handle_customer_turn("1111")  # 2nd wrong attempt -> ESCALATION
    assert outcome.state == DialogueState.ESCALATION


def test_hardship_keyword_routes_to_hardship_state():
    mgr = _manager()
    _verify(mgr, "4821")
    outcome = mgr.handle_customer_turn("I lost my job and can't afford this right now")
    assert outcome.state == DialogueState.HARDSHIP


def test_negotiation_offers_settlement_amount_grounded_in_account():
    mgr = _manager(account_id="ACC-55010")  # 190 days past due -> 55% band
    _verify(mgr, "1123")
    outcome = mgr.handle_customer_turn("No, I can't pay that today")
    assert outcome.state == DialogueState.NEGOTIATION
    assert outcome.guardrail.guardrail_passed


def test_escalation_keyword_routes_immediately():
    mgr = _manager()
    mgr.opening_turn()
    outcome = mgr.handle_customer_turn("I want to speak to a human representative")
    assert outcome.state == DialogueState.ESCALATION


def test_endpointing_and_prosody_context_change_per_state():
    mgr = _manager()
    greeting = mgr.opening_turn()  # GREETING: open_ended / neutral
    mgr.handle_customer_turn("yes, this is me")  # -> IDENTITY_VERIFICATION: numeric / numeric_readout
    disclosure = mgr.handle_customer_turn("4821")  # -> DISCLOSURE: yes_no / empathetic_disclosure
    assert disclosure.state == DialogueState.DISCLOSURE
    assert greeting.endpointing_context != disclosure.endpointing_context
    assert greeting.prosody_context != disclosure.prosody_context
