from decimal import Decimal
from threading import Event, Thread

import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from experimentforge.policy.budget import BudgetExceededError, BudgetLedger
from experimentforge.providers.hosted import (
    HostedProvider,
    HostedProviderDisabledError,
    HostedResult,
)
from experimentforge.providers.ollama import OllamaProvider


class Answer(BaseModel):
    decision: str


def test_ollama_sends_deterministic_schema_constrained_request() -> None:
    captured: dict[str, object] = {}

    def transport(payload: object) -> dict[str, object]:
        assert isinstance(payload, dict)
        captured.update(payload)
        return {"message": {"content": '{"decision":"continue"}'}}

    provider = OllamaProvider(transport=transport)
    assert provider.complete("plan", Answer).decision == "continue"
    assert captured["stream"] is False
    assert captured["options"] == {"temperature": 0, "seed": 42}
    assert isinstance(captured["format"], dict)


def test_ollama_rejects_bad_model_and_response() -> None:
    with pytest.raises(ValueError, match="model identifier"):
        OllamaProvider("bad model")
    provider = OllamaProvider(transport=lambda _payload: {})
    with pytest.raises(ValueError, match=r"message\.content"):
        provider.complete("plan", Answer)


def test_hosted_placeholder_is_disabled_without_configuration() -> None:
    ledger = BudgetLedger()
    with pytest.raises(HostedProviderDisabledError, match="disabled"):
        HostedProvider(enabled=False, api_key=None, ledger=ledger).complete("x", Answer)
    with pytest.raises(HostedProviderDisabledError, match="no API key"):
        HostedProvider(enabled=True, api_key=None, ledger=ledger).complete("x", Answer)
    with pytest.raises(HostedProviderDisabledError, match="placeholder"):
        HostedProvider(
            enabled=True, api_key=SecretStr("placeholder"), ledger=ledger
        ).complete("x", Answer)
    assert ledger.spent_usd == Decimal("0")


def test_hosted_call_reserves_then_settles_actual_cost() -> None:
    ledger = BudgetLedger()

    def transport(_prompt: str, schema: object, key: SecretStr) -> HostedResult:
        assert schema
        assert key.get_secret_value() == "secret"
        assert ledger.available_usd == Decimal("4.75")
        return HostedResult({"decision": "stop"}, Decimal("0.10"))

    provider = HostedProvider(
        enabled=True,
        api_key=SecretStr("secret"),
        ledger=ledger,
        transport=transport,
    )
    assert provider.complete("x", Answer).decision == "stop"
    assert ledger.spent_usd == Decimal("0.10")
    assert ledger.available_usd == Decimal("4.90")


def test_hosted_transport_failure_releases_reservation() -> None:
    ledger = BudgetLedger()

    def fail(*_args: object) -> HostedResult:
        raise RuntimeError("controlled transport failure")

    provider = HostedProvider(
        enabled=True,
        api_key=SecretStr("secret"),
        ledger=ledger,
        transport=fail,
    )
    with pytest.raises(RuntimeError, match="controlled"):
        provider.complete("x", Answer)
    assert ledger.available_usd == Decimal("5.00")


def test_hosted_provider_cannot_overrun_lifetime_cap() -> None:
    ledger = BudgetLedger(lifetime_limit_usd=Decimal("0.20"))
    provider = HostedProvider(
        enabled=True,
        api_key=SecretStr("secret"),
        ledger=ledger,
        transport=lambda *_args: HostedResult({"decision": "x"}, Decimal("0")),
    )
    with pytest.raises(BudgetExceededError):
        provider.complete("x", Answer)


def test_hosted_reservation_is_atomic_across_concurrent_calls() -> None:
    entered = Event()
    release = Event()
    ledger = BudgetLedger(lifetime_limit_usd=Decimal("0.25"))

    def transport(*_args: object) -> HostedResult:
        entered.set()
        release.wait(timeout=5)
        return HostedResult({"decision": "first"}, Decimal("0.10"))

    provider = HostedProvider(
        enabled=True,
        api_key=SecretStr("secret"),
        ledger=ledger,
        transport=transport,
    )
    result: list[str] = []
    first = Thread(target=lambda: result.append(provider.complete("one", Answer).decision))
    first.start()
    assert entered.wait(timeout=5)
    with pytest.raises(BudgetExceededError):
        provider.complete("two", Answer)
    release.set()
    first.join(timeout=5)
    assert result == ["first"]
    assert ledger.spent_usd == Decimal("0.10")


def test_hosted_invalid_content_is_charged_but_rejected() -> None:
    ledger = BudgetLedger()
    provider = HostedProvider(
        enabled=True,
        api_key=SecretStr("secret"),
        ledger=ledger,
        transport=lambda *_args: HostedResult({}, Decimal("0.05")),
    )
    with pytest.raises(ValidationError):
        provider.complete("x", Answer)
    assert ledger.spent_usd == Decimal("0.05")
