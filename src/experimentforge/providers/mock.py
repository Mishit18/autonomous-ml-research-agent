"""Deterministic offline provider used by CI and replay tests."""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from experimentforge.providers.base import ResponseT


class MockProvider:
    def __init__(self, responses: Mapping[str, Mapping[str, Any]]) -> None:
        self._responses = responses

    def complete(self, prompt: str, response_type: type[ResponseT]) -> ResponseT:
        response = self._responses.get(prompt, self._responses.get("*"))
        if response is None:
            raise KeyError(f"no deterministic response registered for prompt: {prompt!r}")
        return response_type.model_validate(response)


class HealthResponse(BaseModel):
    status: str
