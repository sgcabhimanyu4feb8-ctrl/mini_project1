from dataclasses import dataclass, field
from threading import RLock
from typing import Any

import pandas as pd


@dataclass
class Workspace:
    frame: pd.DataFrame | None = None
    target: str | None = None
    positive_labels: list[Any] | None = None
    dataset_id: str | None = None
    model_bundle: dict[str, Any] | None = None
    training_status: dict[str, Any] = field(default_factory=lambda: {"status": "idle", "progress": 0})
    experiments: list[dict[str, Any]] = field(default_factory=list)
    prediction_history: list[dict[str, Any]] = field(default_factory=list)
    lock: RLock = field(default_factory=RLock)


workspace = Workspace()
