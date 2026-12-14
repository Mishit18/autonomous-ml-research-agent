import numpy as np
import pytest

from experimentforge.domain.models import TaskType
from experimentforge.research.mlp import BoundedTorchMLP


def test_bounded_mlp_classification_is_reproducible() -> None:
    pytest.importorskip("torch")
    features = np.asarray([[float(i), float(i % 2)] for i in range(16)], dtype=np.float32)
    target = np.asarray([i % 2 for i in range(16)])
    arguments = {
        "task_type": TaskType.BINARY,
        "hidden_width": 8,
        "hidden_layers": 1,
        "dropout": 0.0,
        "max_epochs": 2,
        "batch_size": 8,
        "patience": 1,
        "seed": 7,
    }
    first = BoundedTorchMLP(**arguments).fit(features, target)
    second = BoundedTorchMLP(**arguments).fit(features, target)
    assert first.epochs_trained_ <= 2
    assert np.array_equal(first.predict_proba(features), second.predict_proba(features))
    assert first.predict_proba(features).shape == (16, 2)


def test_bounded_mlp_regression_predictions_have_expected_shape() -> None:
    pytest.importorskip("torch")
    features = np.arange(16, dtype=np.float32).reshape(8, 2)
    target = np.arange(8, dtype=np.float32)
    model = BoundedTorchMLP(
        task_type=TaskType.REGRESSION,
        hidden_width=8,
        hidden_layers=1,
        max_epochs=1,
        batch_size=8,
    ).fit(features, target)
    assert model.predict(features).shape == (8,)
    with pytest.raises(AttributeError, match="predict_proba"):
        model.predict_proba(features)
