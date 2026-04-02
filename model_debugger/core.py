from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import AnalysisConfig


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


class ModelDebugger:
    """Diagnostics toolkit for classification model outputs."""

    def __init__(self, data: pd.DataFrame, config: AnalysisConfig):
        self.data = data.copy()
        self.config = config

        self._validate_config_and_columns()
        self._prepare_predictions()

    def _validate_config_and_columns(self) -> None:
        columns = set(self.data.columns)

        required_cols = [self.config.target_col]
        if self.config.pred_col is not None:
            required_cols.append(self.config.pred_col)
        if self.config.proba_col is not None:
            required_cols.append(self.config.proba_col)

        missing = [col for col in required_cols if col not in columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if self.config.pred_col is None and self.config.proba_col is None:
            raise ValueError("Either pred_col or proba_col must be provided")

        for col in [*self.config.segment_cols, *self.config.fairness_group_cols]:
            if col not in columns:
                raise ValueError(f"Column '{col}' was not found in input data")

        if not (0.0 <= self.config.threshold <= 1.0):
            raise ValueError("threshold must be in [0, 1]")

        if self.config.min_segment_size <= 0:
            raise ValueError("min_segment_size must be > 0")

        if self.config.top_k_failures <= 0:
            raise ValueError("top_k_failures must be > 0")

        if self.config.calibration_bins < 2:
            raise ValueError("calibration_bins must be >= 2")

    def _prepare_predictions(self) -> None:
        self.y_true = self.data[self.config.target_col]

        if self.config.proba_col is not None:
            self.y_prob = pd.to_numeric(self.data[self.config.proba_col], errors="coerce").clip(0.0, 1.0)
        else:
            self.y_prob = None

        if self.config.pred_col is not None:
            self.y_pred = self.data[self.config.pred_col]
        else:
            unique_true = list(pd.unique(self.y_true.dropna()))
            if len(unique_true) == 2 and self.config.positive_label in unique_true:
                negative_label = next(label for label in unique_true if label != self.config.positive_label)
            elif len(unique_true) == 2:
                negative_label = unique_true[0]
                self.config.positive_label = unique_true[1]
            else:
                negative_label = 0

            assert self.y_prob is not None
            self.y_pred = np.where(
                self.y_prob >= self.config.threshold,
                self.config.positive_label,
                negative_label,
            )

        if isinstance(self.y_pred, pd.Series):
            self.y_pred_series = self.y_pred.copy()
        else:
            self.y_pred_series = pd.Series(self.y_pred, index=self.data.index, name="y_pred")

        label_values = list(pd.unique(pd.concat([pd.Series(self.y_true), pd.Series(self.y_pred_series)]).dropna()))
        self.label_values = label_values
        self.is_binary = len(label_values) == 2

        if self.is_binary and self.config.positive_label not in label_values:
            self.config.positive_label = label_values[-1]

    def _average_mode(self) -> str:
        return "binary" if self.is_binary else "macro"

    def _ordered_binary_labels(self) -> list[Any]:
        if not self.is_binary:
            raise ValueError("Binary labels requested for non-binary task")
        positive = self.config.positive_label
        negative = next(label for label in self.label_values if label != positive)
        return [negative, positive]

    def _compute_quality_metrics(
        self,
        y_true: pd.Series | np.ndarray,
        y_pred: pd.Series | np.ndarray,
    ) -> dict[str, float]:
        pair_df = pd.DataFrame({"y_true": pd.Series(y_true), "y_pred": pd.Series(y_pred)}).dropna()
        if pair_df.empty:
            return {
                "accuracy": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "f1": float("nan"),
                "error_rate": float("nan"),
            }

        y_true_arr = pair_df["y_true"].to_numpy()
        y_pred_arr = pair_df["y_pred"].to_numpy()

        average = self._average_mode()
        kwargs: dict[str, Any] = {"average": average, "zero_division": 0}
        if self.is_binary:
            kwargs["pos_label"] = self.config.positive_label

        accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
        precision = float(precision_score(y_true_arr, y_pred_arr, **kwargs))
        recall = float(recall_score(y_true_arr, y_pred_arr, **kwargs))
        f1 = float(f1_score(y_true_arr, y_pred_arr, **kwargs))

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "error_rate": 1.0 - accuracy,
        }

    def overall_metrics(self) -> dict[str, float]:
        metrics = self._compute_quality_metrics(self.y_true, self.y_pred_series)

        if self.is_binary:
            valid = self.y_true.notna() & self.y_pred_series.notna()
            y_true_valid = self.y_true[valid]
            y_pred_valid = self.y_pred_series[valid]
            negative, positive = self._ordered_binary_labels()
            cm = confusion_matrix(y_true_valid, y_pred_valid, labels=[negative, positive])
            tn, fp, fn, tp = cm.ravel()
            metrics.update(
                {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }
            )

        if self.is_binary and self.y_prob is not None:
            valid = self.y_prob.notna() & self.y_true.notna()
            y_true_valid = self.y_true[valid]
            y_prob_valid = self.y_prob[valid]
            if len(y_true_valid) > 0:
                y_true_bin = (y_true_valid == self.config.positive_label).astype(int)
                if y_true_bin.nunique() == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_true_bin, y_prob_valid))
                metrics["log_loss"] = float(log_loss(y_true_bin, y_prob_valid, labels=[0, 1]))
                metrics["brier_score"] = float(brier_score_loss(y_true_bin, y_prob_valid))

        return metrics

    def segment_metrics(self, segment_cols: tuple[str, ...] | list[str]) -> pd.DataFrame:
        overall = self.overall_metrics()
        rows: list[dict[str, Any]] = []

        for col in segment_cols:
            grouped = self.data.groupby(col, dropna=False)
            for raw_value, group in grouped:
                if len(group) < self.config.min_segment_size:
                    continue

                y_true_seg = self.y_true.loc[group.index]
                y_pred_seg = self.y_pred_series.loc[group.index]
                quality = self._compute_quality_metrics(y_true_seg, y_pred_seg)

                value = "<NA>" if pd.isna(raw_value) else raw_value
                rows.append(
                    {
                        "segment_col": col,
                        "segment_value": value,
                        "size": int(len(group)),
                        "support": float(len(group) / len(self.data)),
                        "accuracy": quality["accuracy"],
                        "precision": quality["precision"],
                        "recall": quality["recall"],
                        "f1": quality["f1"],
                        "error_rate": quality["error_rate"],
                        "error_gap_vs_global": quality["error_rate"] - overall["error_rate"],
                        "f1_gap_vs_global": quality["f1"] - overall["f1"],
                    }
                )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "segment_col",
                    "segment_value",
                    "size",
                    "support",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "error_rate",
                    "error_gap_vs_global",
                    "f1_gap_vs_global",
                ]
            )

        result = pd.DataFrame(rows)
        return result.sort_values(
            by=["error_gap_vs_global", "size"],
            ascending=[False, False],
        ).reset_index(drop=True)

    def top_failure_slices(self, segments: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
        if segments.empty:
            return segments

        top_k = k if k is not None else self.config.top_k_failures
        return segments.nlargest(top_k, columns="error_gap_vs_global").reset_index(drop=True)

    def fairness_metrics(self, group_col: str) -> tuple[pd.DataFrame, dict[str, float]]:
        if not self.is_binary:
            return pd.DataFrame(), {}

        positive = self.config.positive_label
        rows: list[dict[str, Any]] = []

        for raw_value, group in self.data.groupby(group_col, dropna=False):
            if len(group) < self.config.min_segment_size:
                continue

            y_true_g = self.y_true.loc[group.index]
            y_pred_g = self.y_pred_series.loc[group.index]

            positives = y_true_g == positive
            predicted_positive = y_pred_g == positive

            tp = int(((predicted_positive) & (positives)).sum())
            tn = int((~predicted_positive & ~positives).sum())
            fp = int((predicted_positive & ~positives).sum())
            fn = int((~predicted_positive & positives).sum())

            value = "<NA>" if pd.isna(raw_value) else raw_value
            rows.append(
                {
                    "group_col": group_col,
                    "group_value": value,
                    "size": int(len(group)),
                    "selection_rate": _safe_divide(tp + fp, tp + fp + tn + fn),
                    "tpr": _safe_divide(tp, tp + fn),
                    "fpr": _safe_divide(fp, fp + tn),
                    "fnr": _safe_divide(fn, tp + fn),
                    "precision": _safe_divide(tp, tp + fp),
                }
            )

        if not rows:
            return pd.DataFrame(), {}

        fairness_df = pd.DataFrame(rows).sort_values("selection_rate", ascending=False).reset_index(drop=True)

        disparity = {}
        for metric in ["selection_rate", "tpr", "fpr", "fnr", "precision"]:
            metric_values = fairness_df[metric].dropna()
            if len(metric_values) > 0:
                disparity[f"{metric}_disparity"] = float(metric_values.max() - metric_values.min())

        return fairness_df, disparity

    def calibration_table(self) -> tuple[pd.DataFrame, dict[str, float]]:
        if not self.is_binary or self.y_prob is None:
            return pd.DataFrame(), {}

        calibration_df = pd.DataFrame(
            {
                "y_true": self.y_true,
                "y_prob": self.y_prob,
            }
        ).dropna()

        if calibration_df.empty:
            return pd.DataFrame(), {}

        y_true_bin = (calibration_df["y_true"] == self.config.positive_label).astype(int)
        bins = np.linspace(0.0, 1.0, self.config.calibration_bins + 1)
        calibration_df["bin"] = pd.cut(
            calibration_df["y_prob"],
            bins=bins,
            include_lowest=True,
            duplicates="drop",
        )

        table = (
            calibration_df.groupby("bin", observed=True)
            .agg(
                count=("y_prob", "size"),
                avg_confidence=("y_prob", "mean"),
                empirical_accuracy=("y_true", lambda s: float((s == self.config.positive_label).mean())),
            )
            .reset_index()
        )

        table["calibration_gap"] = (table["avg_confidence"] - table["empirical_accuracy"]).abs()

        total = table["count"].sum()
        ece = float((table["calibration_gap"] * table["count"] / total).sum()) if total else float("nan")
        mce = float(table["calibration_gap"].max()) if len(table) else float("nan")

        summary = {
            "ece": ece,
            "mce": mce,
            "brier_score": float(brier_score_loss(y_true_bin, calibration_df["y_prob"])),
        }

        return table, summary

    def plot_confusion_matrix(self, out_path: Path) -> Path | None:
        if not self.is_binary:
            return None

        negative, positive = self._ordered_binary_labels()
        valid = self.y_true.notna() & self.y_pred_series.notna()
        cm = confusion_matrix(self.y_true[valid], self.y_pred_series[valid], labels=[negative, positive])

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=[str(negative), str(positive)],
            yticklabels=[str(negative), str(positive)],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_calibration_curve(self, calibration_table: pd.DataFrame, out_path: Path) -> Path | None:
        if calibration_table.empty:
            return None

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.plot(
            calibration_table["avg_confidence"],
            calibration_table["empirical_accuracy"],
            marker="o",
            color="#1f77b4",
            label="Model",
        )
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_title("Calibration Curve")
        ax.legend(loc="best")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    def plot_failure_slices(self, failure_slices: pd.DataFrame, out_path: Path, top_n: int = 10) -> Path | None:
        if failure_slices.empty:
            return None

        top = failure_slices.head(top_n).copy()
        top["slice"] = top["segment_col"].astype(str) + "=" + top["segment_value"].astype(str)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=top,
            x="error_gap_vs_global",
            y="slice",
            color="#c84b31",
            ax=ax,
        )
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Error rate gap vs global")
        ax.set_ylabel("Slice")
        ax.set_title("Top Failure Slices")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    @staticmethod
    def _to_markdown_table(df: pd.DataFrame, max_rows: int = 10) -> str:
        if df.empty:
            return "_No rows._"

        preview = df.head(max_rows).copy()

        for col in preview.columns:
            if pd.api.types.is_float_dtype(preview[col]):
                preview[col] = preview[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")

        cols = list(preview.columns)
        header = "| " + " | ".join(cols) + " |"
        separator = "| " + " | ".join(["---"] * len(cols)) + " |"

        rows = []
        for _, row in preview.iterrows():
            values = [str(row[col]) for col in cols]
            rows.append("| " + " | ".join(values) + " |")

        return "\n".join([header, separator, *rows])

    def build_report_markdown(
        self,
        summary: dict[str, Any],
        segments: pd.DataFrame,
        failures: pd.DataFrame,
        fairness_outputs: dict[str, tuple[pd.DataFrame, dict[str, float]]],
        calibration: tuple[pd.DataFrame, dict[str, float]],
        plots: dict[str, str],
    ) -> str:
        overall_keys = ["accuracy", "precision", "recall", "f1", "error_rate", "roc_auc", "log_loss", "brier_score"]
        overall_lines = []
        for key in overall_keys:
            if key in summary:
                overall_lines.append(f"- **{key}**: {summary[key]:.4f}")

        calib_table, calib_summary = calibration

        report_parts = [
            "# Model Debugger Report",
            "",
            "## 1. Run Configuration",
            f"- Target column: `{self.config.target_col}`",
            f"- Prediction column: `{self.config.pred_col}`",
            f"- Probability column: `{self.config.proba_col}`",
            f"- Positive label: `{self.config.positive_label}`",
            f"- Threshold: `{self.config.threshold}`",
            f"- Rows analyzed: `{len(self.data)}`",
            "",
            "## 2. Overall Metrics",
            *overall_lines,
            "",
            "## 3. Top Failure Slices",
            self._to_markdown_table(
                failures[
                    [
                        "segment_col",
                        "segment_value",
                        "size",
                        "error_rate",
                        "error_gap_vs_global",
                        "f1",
                    ]
                ]
                if not failures.empty
                else failures
            ),
            "",
            "## 4. Segment Diagnostics (preview)",
            self._to_markdown_table(
                segments[
                    [
                        "segment_col",
                        "segment_value",
                        "size",
                        "support",
                        "error_rate",
                        "f1",
                        "error_gap_vs_global",
                    ]
                ]
                if not segments.empty
                else segments
            ),
            "",
            "## 5. Fairness Diagnostics",
        ]

        if fairness_outputs:
            for col, (fairness_df, disparity) in fairness_outputs.items():
                report_parts.append(f"### Group: `{col}`")
                report_parts.append(self._to_markdown_table(fairness_df))
                if disparity:
                    report_parts.append("Disparities:")
                    report_parts.extend([f"- `{k}`: {v:.4f}" for k, v in disparity.items()])
                report_parts.append("")
        else:
            report_parts.append("_Fairness columns were not provided._")
            report_parts.append("")

        report_parts.extend(
            [
                "## 6. Calibration",
                self._to_markdown_table(calib_table),
            ]
        )

        if calib_summary:
            report_parts.append("Calibration summary:")
            report_parts.extend([f"- `{k}`: {v:.4f}" for k, v in calib_summary.items()])

        report_parts.extend(
            [
                "",
                "## 7. Generated Plots",
                *[f"- `{name}`: `{path}`" for name, path in plots.items()],
                "",
                "---",
                "Generated by `model-debugger`.",
            ]
        )

        return "\n".join(report_parts)

    def run(self, output_dir: str | Path) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        summary = self.overall_metrics()

        segments = self.segment_metrics(self.config.segment_cols)
        failures = self.top_failure_slices(segments)

        fairness_outputs: dict[str, tuple[pd.DataFrame, dict[str, float]]] = {}
        for group_col in self.config.fairness_group_cols:
            fairness_outputs[group_col] = self.fairness_metrics(group_col)

        calibration = self.calibration_table()
        calibration_table, calibration_summary = calibration

        plots_dir = output_path / "plots"
        plots: dict[str, str] = {}

        cm_path = self.plot_confusion_matrix(plots_dir / "confusion_matrix.png")
        if cm_path is not None:
            plots["confusion_matrix"] = str(cm_path)

        cal_path = self.plot_calibration_curve(calibration_table, plots_dir / "calibration_curve.png")
        if cal_path is not None:
            plots["calibration_curve"] = str(cal_path)

        failure_plot_path = self.plot_failure_slices(failures, plots_dir / "failure_slices.png")
        if failure_plot_path is not None:
            plots["failure_slices"] = str(failure_plot_path)

        summary_payload: dict[str, Any] = {
            "overall": summary,
            "config": asdict(self.config),
            "row_count": int(len(self.data)),
            "fairness_disparities": {
                col: disparity for col, (_, disparity) in fairness_outputs.items() if disparity
            },
            "calibration": calibration_summary,
            "plots": plots,
        }

        (output_path / "summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if not segments.empty:
            segments.to_csv(output_path / "segment_metrics.csv", index=False)

        if not failures.empty:
            failures.to_csv(output_path / "top_failure_slices.csv", index=False)

        for col, (fairness_df, _) in fairness_outputs.items():
            if not fairness_df.empty:
                fairness_df.to_csv(output_path / f"fairness_{col}.csv", index=False)

        if not calibration_table.empty:
            calibration_table.to_csv(output_path / "calibration_table.csv", index=False)

        report_md = self.build_report_markdown(
            summary=summary,
            segments=segments,
            failures=failures,
            fairness_outputs=fairness_outputs,
            calibration=calibration,
            plots=plots,
        )
        (output_path / "report.md").write_text(report_md, encoding="utf-8")

        return {
            "summary": summary_payload,
            "output_dir": str(output_path),
            "artifacts": {
                "summary": str(output_path / "summary.json"),
                "report": str(output_path / "report.md"),
                "segment_metrics": str(output_path / "segment_metrics.csv") if not segments.empty else None,
                "top_failure_slices": str(output_path / "top_failure_slices.csv") if not failures.empty else None,
                "calibration_table": str(output_path / "calibration_table.csv") if not calibration_table.empty else None,
                "fairness": {
                    col: str(output_path / f"fairness_{col}.csv")
                    for col, (fairness_df, _) in fairness_outputs.items()
                    if not fairness_df.empty
                },
                "plots": plots,
            },
        }
