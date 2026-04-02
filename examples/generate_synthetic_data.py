from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataset(n_rows: int, random_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    gender = rng.choice(["female", "male"], size=n_rows, p=[0.5, 0.5])
    region = rng.choice(["north", "south", "west", "east"], size=n_rows, p=[0.25, 0.30, 0.20, 0.25])
    device = rng.choice(["ios", "android", "web"], size=n_rows, p=[0.35, 0.45, 0.20])
    age_group = rng.choice(["18-24", "25-34", "35-44", "45+"], size=n_rows, p=[0.22, 0.40, 0.24, 0.14])

    age_effect = pd.Series(age_group).map({"18-24": -0.20, "25-34": 0.05, "35-44": 0.30, "45+": 0.45}).to_numpy()
    region_effect = pd.Series(region).map({"north": 0.10, "south": -0.15, "west": 0.20, "east": -0.05}).to_numpy()
    device_effect = pd.Series(device).map({"ios": 0.12, "android": -0.05, "web": 0.18}).to_numpy()
    gender_effect = pd.Series(gender).map({"female": 0.03, "male": -0.03}).to_numpy()

    true_logit = -1.0 + age_effect + region_effect + device_effect + gender_effect + rng.normal(0.0, 0.55, size=n_rows)
    true_proba = _sigmoid(true_logit)
    y_true = rng.binomial(1, true_proba, size=n_rows)

    model_bias = (
        pd.Series(region).map({"north": 0.02, "south": -0.04, "west": -0.03, "east": 0.00}).to_numpy()
        + pd.Series(device).map({"ios": 0.04, "android": -0.02, "web": -0.01}).to_numpy()
        + pd.Series(gender).map({"female": -0.15, "male": 0.00}).to_numpy()
    )

    model_logit = true_logit + model_bias + rng.normal(0.0, 0.45, size=n_rows)
    y_proba = _sigmoid(model_logit)
    y_pred = (y_proba >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "id": np.arange(1, n_rows + 1),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "gender": gender,
            "region": region,
            "device": device,
            "age_group": age_group,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic data for model-debugger")
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="examples/sample_predictions.csv")
    args = parser.parse_args()

    df = generate_dataset(n_rows=args.rows, random_seed=args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
