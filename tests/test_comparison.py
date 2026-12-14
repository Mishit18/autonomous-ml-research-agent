from experimentforge.research.baselines import BaselineResult, FoldResult
from experimentforge.research.comparison import (
    ComparisonDecision,
    compare_results,
    result_from_mapping,
    select_champion,
)


def result(family: str, scores: tuple[float, ...], higher: bool = True) -> BaselineResult:
    folds = tuple(
        FoldResult(0, index, score, 0.1, 0.01, 80, 20) for index, score in enumerate(scores)
    )
    return BaselineResult(
        task_id=1,
        model_family=family,  # type: ignore[arg-type]
        metric="roc_auc" if higher else "rmse",
        higher_is_better=higher,
        fold_results=folds,
        mean_score=sum(scores) / len(scores),
        std_score=0,
    )


def test_paired_bootstrap_detects_direction_aware_improvement() -> None:
    baseline = result("linear", (0.50, 0.52, 0.51, 0.49, 0.50))
    challenger = result("random_forest", (0.65, 0.64, 0.66, 0.63, 0.67))
    comparison = compare_results(baseline, challenger, bootstrap_samples=500)
    assert comparison.decision == ComparisonDecision.CHALLENGER
    assert comparison.confidence_low > 0
    lower_is_better = compare_results(
        result("linear", (5.0, 5.2, 4.8), False),
        result("hist_gradient_boosting", (3.0, 3.1, 2.9), False),
        bootstrap_samples=500,
    )
    assert lower_is_better.oriented_mean_delta > 0


def test_inconclusive_result_and_champion_ranking_are_deterministic() -> None:
    first = result("linear", (0.50, 0.55, 0.45, 0.52, 0.48))
    second = result("extra_trees", (0.51, 0.54, 0.46, 0.51, 0.49))
    comparison = compare_results(first, second, bootstrap_samples=500, practical_threshold=0.01)
    assert comparison.decision == ComparisonDecision.INCONCLUSIVE
    champion = select_champion((first, second), bootstrap_samples=500)
    assert champion.champion_family == "extra_trees"


def test_comparison_rejects_unpaired_or_invalid_inputs() -> None:
    first = result("linear", (0.5, 0.6))
    different_folds = result("extra_trees", (0.6,))
    try:
        compare_results(first, different_folds)
    except ValueError as error:
        assert "fold keys" in str(error)
    else:
        raise AssertionError("unpaired comparison was accepted")


def test_result_artifact_mapping_round_trips() -> None:
    original = result("linear", (0.5, 0.6))
    payload = {
        "task_id": original.task_id,
        "model_family": original.model_family,
        "metric": original.metric,
        "higher_is_better": original.higher_is_better,
        "fold_results": [item.__dict__ for item in original.fold_results],
        "mean_score": original.mean_score,
        "std_score": original.std_score,
    }
    assert result_from_mapping(payload) == original
