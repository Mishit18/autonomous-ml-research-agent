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


def default_planning_fixture() -> Mapping[str, Any]:
    """Deterministic planning advice shared by offline CLI, API, and CI paths."""
    return {
        "hypotheses": [
            {
                "hypothesis_id": "H01",
                "category": "model_class",
                "statement": (
                    "Bounded gradient boosting may capture stable nonlinear interactions."
                ),
                "rationale": (
                    "The measured profile and linear baseline justify testing a nonlinear "
                    "learner on identical fixed folds."
                ),
                "expected_direction": "improve",
                "evidence_refs": ["profile:feature-types", "baseline:linear"],
                "priority": 5,
            },
            {
                "hypothesis_id": "H02",
                "category": "model_class",
                "statement": (
                    "A randomized tree ensemble provides a distinct nonlinear comparison."
                ),
                "rationale": (
                    "The measured profile supports a bounded ensemble comparison without "
                    "changing data, folds, or resource policy."
                ),
                "expected_direction": "inconclusive",
                "evidence_refs": ["profile:rows-features", "baseline:dummy"],
                "priority": 4,
            },
        ]
    }
