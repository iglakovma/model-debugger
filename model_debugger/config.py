from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AnalysisConfig:
    """Configuration for a model debugging run."""

    target_col: str
    pred_col: str | None = None
    proba_col: str | None = None
    positive_label: str | int | float = 1
    threshold: float = 0.5
    segment_cols: tuple[str, ...] = ()
    fairness_group_cols: tuple[str, ...] = ()
    min_segment_size: int = 30
    top_k_failures: int = 10
    calibration_bins: int = 10
