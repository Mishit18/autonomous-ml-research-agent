"""Core immutable contracts exchanged between orchestration nodes."""

from __future__ import annotations

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TaskType(StrEnum):
    BINARY = "binary_classification"
    MULTICLASS = "multiclass_classification"
    REGRESSION = "regression"


class CampaignStatus(StrEnum):
    CREATED = "created"
    PROFILING = "profiling"
    PLANNING = "planning"
    RUNNING = "running"
    ANALYZING = "analyzing"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"
    CANCELLED = "cancelled"


class ResourceBudget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_experiments: Annotated[int, Field(ge=1, le=200)] = 30
    max_repairs_per_run: Annotated[int, Field(ge=0, le=3)] = 2
    max_wall_seconds: Annotated[int, Field(ge=60, le=86_400)] = 7_200
    max_cpu_cores: Annotated[int, Field(ge=1, le=32)] = 4
    max_memory_gb: Annotated[int, Field(ge=1, le=64)] = 8
    max_gpu_jobs: Literal[0, 1] = 1
    max_hosted_usd: Annotated[float, Field(ge=0, le=5)] = 0


class DatasetRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    suite: Literal["OpenML-CC18", "OpenML-CTR23"]
    task_id: Annotated[int, Field(gt=0)]
    dataset_id: Annotated[int, Field(gt=0)]
    dataset_version: Annotated[int, Field(gt=0)]
    target: Annotated[str, Field(min_length=1)]
    task_type: TaskType
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

    @model_validator(mode="after")
    def suite_matches_task(self) -> DatasetRef:
        if self.suite == "OpenML-CC18" and self.task_type == TaskType.REGRESSION:
            raise ValueError("OpenML-CC18 entries must be classification tasks")
        if self.suite == "OpenML-CTR23" and self.task_type != TaskType.REGRESSION:
            raise ValueError("OpenML-CTR23 entries must be regression tasks")
        return self


class DummyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LinearParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    regularization: Annotated[float, Field(gt=0, le=1_000)] = 1.0
    max_iter: Annotated[int, Field(ge=100, le=10_000)] = 2_000


class ForestParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_estimators: Annotated[int, Field(ge=10, le=1_000)] = 200
    max_depth: Annotated[int | None, Field(ge=1, le=100)] = None
    min_samples_leaf: Annotated[int, Field(ge=1, le=100)] = 1
    max_features: Annotated[float, Field(gt=0, le=1)] = 1.0


class HistogramBoostingParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learning_rate: Annotated[float, Field(gt=0, le=1)] = 0.1
    max_iter: Annotated[int, Field(ge=10, le=1_000)] = 200
    max_leaf_nodes: Annotated[int, Field(ge=2, le=255)] = 31
    l2_regularization: Annotated[float, Field(ge=0, le=1_000)] = 0.0


class MLPParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hidden_width: Annotated[int, Field(ge=8, le=1_024)] = 128
    hidden_layers: Annotated[int, Field(ge=1, le=8)] = 2
    dropout: Annotated[float, Field(ge=0, lt=0.9)] = 0.1
    learning_rate: Annotated[float, Field(gt=0, le=0.1)] = 0.001
    max_epochs: Annotated[int, Field(ge=1, le=500)] = 100
    batch_size: Annotated[int, Field(ge=8, le=4_096)] = 256
    weight_decay: Annotated[float, Field(ge=0, le=1)] = 0.0001
    patience: Annotated[int, Field(ge=1, le=100)] = 10


PARAMETER_MODELS: dict[str, type[BaseModel]] = {
    "dummy": DummyParameters,
    "linear": LinearParameters,
    "random_forest": ForestParameters,
    "extra_trees": ForestParameters,
    "hist_gradient_boosting": HistogramBoostingParameters,
    "mlp": MLPParameters,
}


class ExperimentResources(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_cores: Annotated[int, Field(ge=1, le=32)] = 4
    memory_gb: Annotated[int, Field(ge=1, le=64)] = 8
    timeout_seconds: Annotated[int, Field(ge=10, le=86_400)] = 3_600


class ExperimentSpec(BaseModel):
    """Declarative experiment contract; never arbitrary executable source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: UUID = Field(default_factory=uuid4)
    dataset: DatasetRef
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 42
    primary_metric: Literal["roc_auc", "log_loss", "accuracy", "rmse", "mae", "r2"]
    model_family: Literal[
        "dummy", "linear", "random_forest", "extra_trees", "hist_gradient_boosting", "mlp"
    ]
    model_parameters: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    numeric_imputer: Literal["mean", "median"] = "median"
    categorical_imputer: Literal["most_frequent", "constant"] = "most_frequent"
    categorical_encoder: Literal["one_hot", "ordinal"] = "one_hot"
    scale_numeric: bool = False
    use_gpu: bool = False
    workspace: str
    resources: ExperimentResources = Field(default_factory=ExperimentResources)

    @field_validator("workspace")
    @classmethod
    def validate_relative_workspace(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("workspace must be a non-empty relative path without traversal")
        return value

    @model_validator(mode="after")
    def validate_metric_and_gpu(self) -> ExperimentSpec:
        classification = self.dataset.task_type != TaskType.REGRESSION
        if classification and self.primary_metric in {"rmse", "mae", "r2"}:
            raise ValueError("regression metric used for classification")
        if not classification and self.primary_metric in {"roc_auc", "log_loss", "accuracy"}:
            raise ValueError("classification metric used for regression")
        if self.use_gpu and self.model_family != "mlp":
            raise ValueError("v1 permits GPU use only for the bounded MLP")
        parameter_model = PARAMETER_MODELS[self.model_family]
        normalized = parameter_model.model_validate(self.model_parameters).model_dump(
            exclude_none=True
        )
        object.__setattr__(self, "model_parameters", normalized)
        return self


class Campaign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_id: UUID = Field(default_factory=uuid4)
    dataset: DatasetRef
    objective: Annotated[str, Field(min_length=10, max_length=500)]
    budget: ResourceBudget = Field(default_factory=ResourceBudget)
    status: CampaignStatus = CampaignStatus.CREATED
    completed_experiments: int = 0
    repair_attempts: dict[str, int] = Field(default_factory=dict)
