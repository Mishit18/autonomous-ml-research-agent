"""Atomic monetary reservations for optional hosted inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from threading import Lock


class BudgetExceededError(RuntimeError):
    """Raised before a call that would exceed the configured lifetime budget."""


@dataclass
class BudgetLedger:
    lifetime_limit_usd: Decimal = Decimal("5.00")
    _reserved_usd: Decimal = Decimal("0.00")
    _spent_usd: Decimal = Decimal("0.00")
    _lock: Lock = field(default_factory=Lock, repr=False)
    killed: bool = False

    def reserve(self, estimate_usd: Decimal) -> None:
        if estimate_usd <= 0:
            raise ValueError("reservation must be positive")
        with self._lock:
            if self.killed:
                raise BudgetExceededError("hosted provider kill switch is active")
            projected = self._spent_usd + self._reserved_usd + estimate_usd
            if projected > self.lifetime_limit_usd:
                raise BudgetExceededError("hosted lifetime budget would be exceeded")
            self._reserved_usd += estimate_usd

    def settle(self, estimate_usd: Decimal, actual_usd: Decimal) -> None:
        if actual_usd < 0 or actual_usd > estimate_usd:
            raise ValueError("actual cost must be between zero and the reservation")
        with self._lock:
            if estimate_usd > self._reserved_usd:
                raise ValueError("cannot settle an absent reservation")
            self._reserved_usd -= estimate_usd
            self._spent_usd += actual_usd

    def cancel(self, estimate_usd: Decimal) -> None:
        with self._lock:
            if estimate_usd > self._reserved_usd:
                raise ValueError("cannot cancel an absent reservation")
            self._reserved_usd -= estimate_usd

    def activate_kill_switch(self) -> None:
        with self._lock:
            self.killed = True

    @property
    def spent_usd(self) -> Decimal:
        with self._lock:
            return self._spent_usd

    @property
    def available_usd(self) -> Decimal:
        with self._lock:
            return self.lifetime_limit_usd - self._spent_usd - self._reserved_usd
