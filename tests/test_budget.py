from decimal import Decimal

import pytest

from experimentforge.policy.budget import BudgetExceededError, BudgetLedger


def test_reservation_prevents_overspend() -> None:
    ledger = BudgetLedger()
    ledger.reserve(Decimal("4.75"))
    with pytest.raises(BudgetExceededError):
        ledger.reserve(Decimal("0.26"))
    ledger.settle(Decimal("4.75"), Decimal("4.50"))
    assert ledger.spent_usd == Decimal("4.50")
    assert ledger.available_usd == Decimal("0.50")


def test_cancel_releases_reservation() -> None:
    ledger = BudgetLedger()
    ledger.reserve(Decimal("1.00"))
    ledger.cancel(Decimal("1.00"))
    assert ledger.available_usd == Decimal("5.00")


def test_kill_switch_blocks_calls() -> None:
    ledger = BudgetLedger()
    ledger.activate_kill_switch()
    with pytest.raises(BudgetExceededError, match="kill switch"):
        ledger.reserve(Decimal("0.01"))


def test_invalid_reservations_and_settlements_are_rejected() -> None:
    ledger = BudgetLedger()
    with pytest.raises(ValueError, match="positive"):
        ledger.reserve(Decimal("0"))
    ledger.reserve(Decimal("1.00"))
    with pytest.raises(ValueError, match="between zero"):
        ledger.settle(Decimal("1.00"), Decimal("1.01"))
    with pytest.raises(ValueError, match="absent reservation"):
        ledger.settle(Decimal("2.00"), Decimal("1.00"))
    with pytest.raises(ValueError, match="absent reservation"):
        ledger.cancel(Decimal("2.00"))
