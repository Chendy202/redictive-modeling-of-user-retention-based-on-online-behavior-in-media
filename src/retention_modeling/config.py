from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class PipelineConfig:
    data_dir: Path
    output_dir: Path
    threshold_days: int = 30
    min_history_interactions: int = 20
    test_size: float = 0.20
    random_state: int = 42
    cv_folds: int = 5
    label_strategy: str = "last_gap"
    n_jobs: int = -1
    save_processed_dataset: bool = True
