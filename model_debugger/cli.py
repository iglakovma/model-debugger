from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import AnalysisConfig
from .core import ModelDebugger


def _parse_cols(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(col.strip() for col in raw.split(",") if col.strip())


def _parse_positive_label(raw: str):
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            continue
    return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-debugger",
        description="Analyze classification model predictions by slices, fairness, and calibration",
    )
    parser.add_argument("--input", required=True, help="Path to CSV with ground truth and model predictions")
    parser.add_argument("--target", required=True, help="Column with true labels")
    parser.add_argument("--pred", help="Column with predicted labels")
    parser.add_argument("--proba", help="Column with predicted probability of positive class")
    parser.add_argument("--positive-label", default="1", help="Positive class label (default: 1)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for converting proba to label")
    parser.add_argument(
        "--segments",
        help="Comma-separated columns for slice diagnostics (example: region,device,age_group)",
    )
    parser.add_argument(
        "--fairness-groups",
        help="Comma-separated columns for fairness diagnostics (example: gender,region)",
    )
    parser.add_argument("--min-segment-size", type=int, default=30, help="Minimum rows required for a segment")
    parser.add_argument("--top-k-failures", type=int, default=10, help="How many worst slices to include")
    parser.add_argument("--calibration-bins", type=int, default=10, help="Number of bins for calibration table")
    parser.add_argument("--output", default="artifacts", help="Directory for generated artifacts")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    config = AnalysisConfig(
        target_col=args.target,
        pred_col=args.pred,
        proba_col=args.proba,
        positive_label=_parse_positive_label(args.positive_label),
        threshold=args.threshold,
        segment_cols=_parse_cols(args.segments),
        fairness_group_cols=_parse_cols(args.fairness_groups),
        min_segment_size=args.min_segment_size,
        top_k_failures=args.top_k_failures,
        calibration_bins=args.calibration_bins,
    )

    debugger = ModelDebugger(df, config)
    result = debugger.run(args.output)

    print("Analysis complete")
    print(f"Output directory: {result['output_dir']}")
    print(json.dumps(result["summary"]["overall"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
