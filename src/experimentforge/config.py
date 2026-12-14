"""Validated configuration with safe local defaults."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EXPERIMENTFORGE_", env_file=".env", extra="ignore"
    )

    env: Literal["development", "test", "production"] = "development"
    provider: Literal["mock", "ollama", "hosted"] = "ollama"
    hosted_enabled: bool = False
    hosted_lifetime_budget_usd: float = Field(default=5.0, ge=0, le=5)
    hosted_api_key: SecretStr | None = None
    workspace_root: Path = Path("artifacts/workspaces")

    @model_validator(mode="after")
    def validate_hosted_provider(self) -> "Settings":
        if self.provider == "hosted" and not self.hosted_enabled:
            raise ValueError("hosted provider is disabled")
        if self.hosted_enabled and self.hosted_api_key is None:
            raise ValueError("hosted provider requires an API key")
        return self
