from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model_debugger import AnalysisConfig, ModelDebugger


def _make_df(n: int = 700, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    gender = rng.choice(["female", "male"], size=n)
    region = rng.choice(["north", "south", "west", "east"], size=n)

    base = (
        -0.7
        + (gender == "female") * 0.08
        + (region == "west") * 0.25
        + (region == "south") * -0.15
        + rng.normal(0, 0.75, size=n)
    )

    y_true = (1.0 / (1.0 + np.exp(-base)) > rng.random(size=n)).astype(int)
    y_proba = np.clip(1.0 / (1.0 + np.exp(-(base - (gender == "female") * 0.2 + rng.normal(0, 0.55, size=n)))), 0, 1)
    y_pred = (y_proba >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "gender": gender,
            "region": region,
        }
    )


def test_run_generates_artifacts(tmp_path: Path) -> None:
    df = _make_df()
    config = AnalysisConfig(
        target_col="y_true",
        pred_col="y_pred",
        proba_col="y_proba",
        positive_label=1,
        segment_cols=("gender", "region"),
        fairness_group_cols=("gender",),
        min_segment_size=30,
    )

    output_dir = tmp_path / "artifacts"
    result = ModelDebugger(df, config).run(output_dir)

    assert (output_dir / "summary.json").exists()
    assert (output_dir / "report.md").exists()
    assert (output_dir / "segment_metrics.csv").exists()
    assert (output_dir / "top_failure_slices.csv").exists()
    assert (output_dir / "calibration_table.csv").exists()
    assert (output_dir / "fairness_gender.csv").exists()

    plots_dir = output_dir / "plots"
    assert (plots_dir / "confusion_matrix.png").exists()
    assert (plots_dir / "calibration_curve.png").exists()
    assert (plots_dir / "failure_slices.png").exists()

    assert "overall" in result["summary"]
    assert result["summary"]["overall"]["accuracy"] >= 0.0


def test_proba_only_mode(tmp_path: Path) -> None:
    df = _make_df()
    config = AnalysisConfig(
        target_col="y_true",
        pred_col=None,
        proba_col="y_proba",
        positive_label=1,
        segment_cols=("gender",),
        fairness_group_cols=("region",),
        min_segment_size=25,
    )

    result = ModelDebugger(df, config).run(tmp_path / "proba_only_artifacts")

    assert "accuracy" in result["summary"]["overall"]
    assert "f1" in result["summary"]["overall"]
