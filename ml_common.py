from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_numeric_dataset(path, required_columns):
    """Load a CSV and validate the numeric columns required by a model."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    frame = pd.read_csv(source)
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if len(frame) < 10:
        raise ValueError("At least 10 rows are required for a train/test evaluation.")

    numeric = frame.loc[:, required_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Required columns contain missing or non-numeric values.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Required columns contain non-finite values.")
    return numeric


def evaluate_regression(frame, feature_columns, target_column, test_size=0.2, random_state=42):
    """Train a scaled linear model and compare it with a mean baseline."""
    required = list(feature_columns) + [target_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {', '.join(missing)}")
    if len(frame) < 10:
        raise ValueError("At least 10 rows are required for a train/test evaluation.")

    data = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    if data.isna().any().any() or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Model columns must contain finite numeric values.")

    features = data.loc[:, feature_columns]
    target = data[target_column]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state
    )

    # The scaler is inside the pipeline so it is fitted on training data only.
    model = make_pipeline(StandardScaler(), LinearRegression())
    baseline = DummyRegressor(strategy="mean")
    model.fit(x_train, y_train)
    baseline.fit(x_train, y_train)

    predicted = model.predict(x_test)
    baseline_predicted = baseline.predict(x_test)

    return {
        "rows": len(data),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "mae": mean_absolute_error(y_test, predicted),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
        "r2": r2_score(y_test, predicted),
        "baseline_mae": mean_absolute_error(y_test, baseline_predicted),
        "baseline_rmse": float(np.sqrt(mean_squared_error(y_test, baseline_predicted))),
        "baseline_r2": r2_score(y_test, baseline_predicted),
        "actual": y_test.to_numpy(),
        "predicted": predicted,
    }


def print_regression_report(title, evaluation):
    print(f"\n{title}")
    print("=" * len(title))
    print(f"Rows: {evaluation['rows']} (train={evaluation['train_rows']}, test={evaluation['test_rows']})")
    print("\nLinear regression")
    print(f"  MAE:  {evaluation['mae']:.3f}")
    print(f"  RMSE: {evaluation['rmse']:.3f}")
    print(f"  R²:   {evaluation['r2']:.3f}")
    print("\nMean baseline")
    print(f"  MAE:  {evaluation['baseline_mae']:.3f}")
    print(f"  RMSE: {evaluation['baseline_rmse']:.3f}")
    print(f"  R²:   {evaluation['baseline_r2']:.3f}")
    if evaluation["r2"] <= evaluation["baseline_r2"]:
        print("\nNote: The model did not outperform the baseline on this test split.")


def plot_predictions(evaluation, title):
    plt.figure(figsize=(7, 5))
    plt.scatter(evaluation["actual"], evaluation["predicted"], alpha=0.75)
    lower = min(evaluation["actual"].min(), evaluation["predicted"].min())
    upper = max(evaluation["actual"].max(), evaluation["predicted"].max())
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.xlabel("Actual values")
    plt.ylabel("Predicted values")
    plt.title(title)
    plt.tight_layout()
    plt.show()
