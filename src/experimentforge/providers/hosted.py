"""Provider-neutral hosted placeholder with prepaid lifetime-budget enforcement."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import SecretStr

from experimentforge.policy.budget import BudgetLedger
from experimentforge.providers.base import ResponseT


class HostedProviderDisabledError(RuntimeError):
    """Raised before any hosted call when configuration is incomplete."""


@dataclass(frozen=True)
class HostedResult:
    content: Mapping[str, Any]
    actual_usd: Decimal


HostedTransport = Callable[[str, Mapping[str, Any], SecretStr], HostedResult]


class HostedProvider:
    """No vendor SDK; callers must inject an explicitly configured transport."""

    def __init__(
        self,
        *,
        enabled: bool,
        api_key: SecretStr | None,
        ledger: BudgetLedger,
        transport: HostedTransport | None = None,
        reservation_usd: Decimal = Decimal("0.25"),
    ) -> None:
        self.enabled = enabled
        self.api_key = api_key
        self.ledger = ledger
        self.transport = transport
        self.reservation_usd = reservation_usd

    def complete(self, prompt: str, response_type: type[ResponseT]) -> ResponseT:
        if not self.enabled:
            raise HostedProviderDisabledError("hosted provider is disabled")
        if self.api_key is None:
            raise HostedProviderDisabledError("hosted provider has no API key")
        if self.transport is None:
            raise HostedProviderDisabledError("hosted provider transport is only a placeholder")
        self.ledger.reserve(self.reservation_usd)
        try:
            result = self.transport(prompt, response_type.model_json_schema(), self.api_key)
        except Exception:
            self.ledger.cancel(self.reservation_usd)
            raise
        try:
            self.ledger.settle(self.reservation_usd, result.actual_usd)
        except Exception:
            self.ledger.cancel(self.reservation_usd)
            raise
        return response_type.model_validate(result.content)
