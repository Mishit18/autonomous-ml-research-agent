"""Paired, direction-aware statistical comparison of experiment results."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, ConfigDict

from experimentforge.research.baselines import BaselineResult, FoldResult, ModelFamily


class ComparisonDecision(StrEnum):
    CHALLENGER = "challenger"
    BASELINE = "baseline"
    INCONCLUSIVE = "inconclusive"


class ComparisonResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: int
    metric: str
    baseline_family: str
    challenger_family: str
    paired_folds: int
    oriented_mean_delta: float
    confidence_low: float
    confidence_high: float
    bootstrap_improvement_probability: float
    practical_threshold: float
    decision: ComparisonDecision


class ChampionDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    champion_family: str
    runner_up_family: str
    comparison: ComparisonResult


def result_from_mapping(payload: Mapping[str, Any]) -> BaselineResult:
    return BaselineResult(
        task_id=int(payload["task_id"]),
        model_family=cast(ModelFamily, str(payload["model_family"])),
        metric=str(payload["metric"]),
        higher_is_better=bool(payload["higher_is_better"]),
        fold_results=tuple(
            FoldResult(
                repeat=int(item["repeat"]),
                fold=int(item["fold"]),
                score=float(item["score"]),
                fit_seconds=float(item["fit_seconds"]),
                predict_seconds=float(item["predict_seconds"]),
                train_rows=int(item["train_rows"]),
                test_rows=int(item["test_rows"]),
            )
            for item in payload["fold_results"]
        ),
        mean_score=float(payload["mean_score"]),
        std_score=float(payload["std_score"]),
    )


def _validate_pair(baseline: BaselineResult, challenger: BaselineResult) -> None:
    if baseline.task_id != challenger.task_id:
        raise ValueError("paired results must belong to the same task")
    if (
        baseline.metric != challenger.metric
        or baseline.higher_is_better != challenger.higher_is_better
    ):
        raise ValueError("paired results must use the same metric and direction")
    baseline_keys = [(item.repeat, item.fold) for item in baseline.fold_results]
    challenger_keys = [(item.repeat, item.fold) for item in challenger.fold_results]
    if baseline_keys != challenger_keys or not baseline_keys:
        raise ValueError("paired results must contain identical nonempty fold keys")


def compare_results(
    baseline: BaselineResult,
    challenger: BaselineResult,
    *,
    practical_threshold: float = 0.0,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> ComparisonResult:
    _validate_pair(baseline, challenger)
    if practical_threshold < 0:
        raise ValueError("practical_threshold cannot be negative")
    if not 100 <= bootstrap_samples <= 100_000:
        raise ValueError("bootstrap_samples must be between 100 and 100000")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    baseline_scores = np.asarray([item.score for item in baseline.fold_results], dtype=float)
    challenger_scores = np.asarray([item.score for item in challenger.fold_results], dtype=float)
    differences = (
        challenger_scores - baseline_scores
        if baseline.higher_is_better
        else baseline_scores - challenger_scores
    )
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(differences), size=(bootstrap_samples, len(differences)))
    bootstrap_means = differences[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(bootstrap_means, [alpha, 1 - alpha])
    observed = float(differences.mean())
    if float(low) > practical_threshold:
        decision = ComparisonDecision.CHALLENGER
    elif float(high) < -practical_threshold:
        decision = ComparisonDecision.BASELINE
    else:
        decision = ComparisonDecision.INCONCLUSIVE
    return ComparisonResult(
        task_id=baseline.task_id,
        metric=baseline.metric,
        baseline_family=baseline.model_family,
        challenger_family=challenger.model_family,
        paired_folds=len(differences),
        oriented_mean_delta=observed,
        confidence_low=float(low),
        confidence_high=float(high),
        bootstrap_improvement_probability=float(np.mean(bootstrap_means > practical_threshold)),
        practical_threshold=practical_threshold,
        decision=decision,
    )


def select_champion(
    results: tuple[BaselineResult, ...],
    *,
    practical_threshold: float = 0.0,
    bootstrap_samples: int = 2_000,
    seed: int = 42,
) -> ChampionDecision:
    if len(results) < 2:
        raise ValueError("champion selection requires at least two results")
    reference = results[0]
    for result in results[1:]:
        _validate_pair(reference, result)
    ranked = sorted(
        results,
        key=lambda item: (
            item.mean_score if item.higher_is_better else -item.mean_score,
            item.model_family,
        ),
        reverse=True,
    )
    champion, runner_up = ranked[:2]
    comparison = compare_results(
        runner_up,
        champion,
        practical_threshold=practical_threshold,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    return ChampionDecision(
        champion_family=champion.model_family,
        runner_up_family=runner_up.model_family,
        comparison=comparison,
    )
