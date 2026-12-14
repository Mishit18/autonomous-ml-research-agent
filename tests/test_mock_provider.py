import pytest

from experimentforge.providers.mock import HealthResponse, MockProvider


def test_mock_provider_is_deterministic() -> None:
    provider = MockProvider({"health": {"status": "ok"}})
    assert provider.complete("health", HealthResponse).status == "ok"


def test_mock_provider_rejects_unregistered_prompts() -> None:
    provider = MockProvider({})
    with pytest.raises(KeyError, match="no deterministic response"):
        provider.complete("unknown", HealthResponse)


def test_mock_provider_supports_deterministic_wildcard() -> None:
    provider = MockProvider({"*": {"status": "offline"}})
    assert provider.complete("any canonical prompt", HealthResponse).status == "offline"
