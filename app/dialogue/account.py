"""Mock bank/CRM account records. Stands in for the real integration point
mentioned in the JD ('integrate bot into bank's workflow') — in production
this would be a call to the bank's account-management API, but the dialogue
and guardrail logic downstream is identical either way."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class Account:
    account_id: str
    customer_name: str
    last4_ssn: str
    balance_due: float
    due_date: date
    days_past_due: int
    late_fee_waived_last_12mo: bool = False
    prior_hardship_enrollment: bool = False


MOCK_ACCOUNTS: dict[str, Account] = {
    "ACC-10293": Account(
        account_id="ACC-10293",
        customer_name="Jordan Lee",
        last4_ssn="4821",
        balance_due=1842.50,
        due_date=date(2026, 6, 15),
        days_past_due=55,
        late_fee_waived_last_12mo=False,
    ),
    "ACC-88213": Account(
        account_id="ACC-88213",
        customer_name="Priya Nair",
        last4_ssn="7790",
        balance_due=612.00,
        due_date=date(2026, 7, 1),
        days_past_due=28,
        late_fee_waived_last_12mo=True,
    ),
    "ACC-55010": Account(
        account_id="ACC-55010",
        customer_name="Miguel Santos",
        last4_ssn="1123",
        balance_due=5230.75,
        due_date=date(2026, 3, 2),
        days_past_due=190,
        late_fee_waived_last_12mo=False,
        prior_hardship_enrollment=True,
    ),
}


def lookup_account(account_id: str) -> Account | None:
    return MOCK_ACCOUNTS.get(account_id)


def settlement_band(days_past_due: int) -> tuple[str, float]:
    if days_past_due >= 270:
        return "270+", 0.40
    if days_past_due >= 180:
        return "180-269", 0.55
    if days_past_due >= 120:
        return "120-179", 0.70
    if days_past_due >= 90:
        return "90-119", 0.85
    return "not yet eligible", 1.0
