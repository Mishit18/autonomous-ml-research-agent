"""Loopback-only Ollama structured-output adapter."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field

from experimentforge.providers.base import ResponseT

OllamaTransport = Callable[[Mapping[str, Any]], Mapping[str, Any]]


class OllamaProvider:
    """Local provider with a fixed loopback endpoint and schema-constrained replies."""

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        *,
        timeout_seconds: int = 120,
        transport: OllamaTransport | None = None,
    ) -> None:
        if not model or len(model) > 200 or any(character.isspace() for character in model):
            raise ValueError("Ollama model must be one nonempty model identifier")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._transport = transport or self._call_local

    def _call_local(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            decoded = json.loads(response.read())
        if not isinstance(decoded, dict):
            raise ValueError("Ollama returned a non-object response")
        return decoded

    def complete(self, prompt: str, response_type: type[ResponseT]) -> ResponseT:
        response = self._transport(
            {
                "model": self.model,
                "stream": False,
                "format": response_type.model_json_schema(),
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "seed": 42},
            }
        )
        message = response.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Ollama response is missing message.content")
        return response_type.model_validate_json(message["content"])


class OllamaHealth(BaseModel):
    status: str = Field(min_length=1)
