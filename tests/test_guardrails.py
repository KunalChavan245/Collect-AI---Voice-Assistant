from app.llm.guardrails import check_response


def test_response_with_only_grounded_numbers_passes():
    facts = {"balance_due": 1842.50, "days_past_due": 55}
    retrieved = ["Late fee: $35, applied once per missed due date."]
    text = "I'm showing a past-due balance of $1,842.50. There is also a $35 late fee noted."
    result = check_response(text, facts, retrieved)
    assert result.passed
    assert result.unverified_numbers == []


def test_response_with_invented_dollar_amount_fails():
    facts = {"balance_due": 1842.50}
    retrieved = []
    text = "Your balance is $999.99 and you owe nothing else."
    result = check_response(text, facts, retrieved)
    assert not result.passed
    assert "$999.99" in result.unverified_numbers


def test_response_with_invented_settlement_percent_fails():
    facts = {"settlement_pct": 70.0, "settlement_amount": 1289.75}
    retrieved = []
    text = "I can offer you a settlement at 50% of your balance."
    result = check_response(text, facts, retrieved)
    assert not result.passed
    assert "50%" in result.unverified_numbers


def test_percent_grounded_in_facts_passes():
    facts = {"settlement_pct": 70.0, "settlement_amount": 1289.75}
    retrieved = []
    text = "I can offer a settlement at 70% of your balance, which is $1,289.75."
    result = check_response(text, facts, retrieved)
    assert result.passed


def test_number_grounded_only_in_retrieved_policy_text_passes():
    facts = {}
    retrieved = ["Standard APR on past-due balances: 24.99%"]
    text = "Your account accrues interest at 24.99% APR."
    result = check_response(text, facts, retrieved)
    assert result.passed
