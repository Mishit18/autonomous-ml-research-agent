"""Deterministic offline provider used by CI and replay tests."""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from experimentforge.providers.base import ResponseT


class MockProvider:
    def __init__(self, responses: Mapping[str, Mapping[str, Any]]) -> None:
        self._responses = responses

    def complete(self, prompt: str, response_type: type[ResponseT]) -> ResponseT:
        if prompt not in self._responses:
            raise KeyError(f"no deterministic response registered for prompt: {prompt!r}")
        return response_type.model_validate(self._responses[prompt])


class HealthResponse(BaseModel):
    status: str
