import pytest
from pydantic import ValidationError

from experimentforge.config import Settings


def test_safe_defaults_are_offline() -> None:
    settings = Settings(_env_file=None)
    assert settings.provider == "ollama"
    assert settings.hosted_enabled is False


def test_hosted_provider_needs_explicit_enablement() -> None:
    with pytest.raises(ValidationError, match="disabled"):
        Settings(_env_file=None, provider="hosted")


def test_hosted_provider_needs_key() -> None:
    with pytest.raises(ValidationError, match="API key"):
        Settings(_env_file=None, provider="hosted", hosted_enabled=True)
