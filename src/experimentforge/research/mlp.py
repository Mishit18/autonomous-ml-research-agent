"""A small, deterministic and bounded PyTorch estimator for tabular tasks."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator

from experimentforge.domain.models import TaskType

_GPU_SLOT = threading.BoundedSemaphore(1)


class TorchUnavailableError(RuntimeError):
    """Raised when the optional MLP backend was not installed."""


class BoundedTorchMLP(BaseEstimator):  # type: ignore[misc]
    """Sklearn-compatible MLP with fixed epochs, batches and device policy."""

    def __init__(
        self,
        *,
        task_type: TaskType,
        hidden_width: int = 128,
        hidden_layers: int = 2,
        dropout: float = 0.1,
        learning_rate: float = 0.001,
        max_epochs: int = 100,
        batch_size: int = 256,
        weight_decay: float = 0.0001,
        patience: int = 10,
        seed: int = 42,
        use_gpu: bool = False,
    ) -> None:
        self.task_type = task_type
        self.hidden_width = hidden_width
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        self.use_gpu = use_gpu

    @staticmethod
    def _torch() -> Any:
        try:
            import torch
        except ImportError as error:
            raise TorchUnavailableError(
                "PyTorch MLP support requires: pip install 'experimentforge[mlp]'"
            ) from error
        return torch

    def _device(self, torch: Any) -> Any:
        if self.use_gpu and not torch.cuda.is_available():
            raise RuntimeError("GPU execution was requested but CUDA is unavailable")
        return torch.device("cuda" if self.use_gpu else "cpu")

    def fit(self, features: Any, target: Any) -> BoundedTorchMLP:
        torch = self._torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True)
        x = np.asarray(features, dtype=np.float32)
        y_array = np.asarray(target)
        self.n_features_in_ = x.shape[1]
        classification = self.task_type != TaskType.REGRESSION
        if classification:
            self.classes_ = np.unique(y_array)
            output_width = len(self.classes_)
            y: np.ndarray[Any, Any] = y_array.astype(np.int64, copy=False)
        else:
            output_width = 1
            y = y_array.astype(np.float32, copy=False).reshape(-1, 1)
        layers: list[Any] = []
        width = self.n_features_in_
        for _ in range(self.hidden_layers):
            layers.extend(
                [
                    torch.nn.Linear(width, self.hidden_width),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(self.dropout),
                ]
            )
            width = self.hidden_width
        layers.append(torch.nn.Linear(width, output_width))
        device = self._device(torch)
        self.model_ = torch.nn.Sequential(*layers).to(device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_function = torch.nn.CrossEntropyLoss() if classification else torch.nn.MSELoss()
        generator = torch.Generator().manual_seed(self.seed)
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(dataset)),
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        slot = _GPU_SLOT if self.use_gpu else _NullSlot()
        with slot:
            best_loss = float("inf")
            stale_epochs = 0
            self.epochs_trained_ = 0
            for epoch in range(self.max_epochs):
                self.model_.train()
                total_loss = 0.0
                for batch_x, batch_y in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_function(self.model_(batch_x.to(device)), batch_y.to(device))
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.detach().cpu()) * len(batch_x)
                epoch_loss = total_loss / len(dataset)
                self.epochs_trained_ = epoch + 1
                if epoch_loss < best_loss - 1e-7:
                    best_loss = epoch_loss
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        break
        return self

    def _outputs(self, features: Any) -> np.ndarray[Any, np.dtype[np.float32]]:
        torch = self._torch()
        device = self._device(torch)
        self.model_.eval()
        with torch.inference_mode():
            output = self.model_(torch.as_tensor(features, dtype=torch.float32, device=device))
        return np.asarray(output.detach().cpu().numpy(), dtype=np.float32)

    def predict_proba(self, features: Any) -> np.ndarray[Any, np.dtype[np.float32]]:
        if self.task_type == TaskType.REGRESSION:
            raise AttributeError("regression MLP does not provide predict_proba")
        torch = self._torch()
        return np.asarray(
            torch.softmax(torch.from_numpy(self._outputs(features)), dim=1).numpy(),
            dtype=np.float32,
        )

    def predict(self, features: Any) -> np.ndarray[Any, np.dtype[Any]]:
        outputs = self._outputs(features)
        if self.task_type == TaskType.REGRESSION:
            return np.asarray(outputs.reshape(-1))
        return np.asarray(self.classes_[outputs.argmax(axis=1)])


class _NullSlot:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None
