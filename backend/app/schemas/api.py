from typing import Any
from pydantic import BaseModel, Field


class ConfigureRequest(BaseModel):
    target: str
    positive_label: Any | None = None
    positive_labels: list[Any] | None = None


class TrainRequest(BaseModel):
    test_size: float = Field(default=.2, gt=.05, lt=.5)
    random_state: int = 42
    tune_hyperparameters: bool = False


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=100)
