"""Provider-neutral structured reasoning interface."""

from typing import Protocol, TypeVar

from pydantic import BaseModel

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class ReasoningProvider(Protocol):
    def complete(self, prompt: str, response_type: type[ResponseT]) -> ResponseT: ...
