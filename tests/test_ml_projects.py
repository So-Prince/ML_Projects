import numpy as np
import pandas as pd
import pytest

from ml_common import evaluate_regression, load_numeric_dataset
from students_perf_analyzer import load_student_scores, summarize_scores


def test_regression_evaluation_beats_mean_baseline_on_signal_data():
    x = np.arange(100, dtype=float)
    frame = pd.DataFrame({"feature": x, "target": 4 * x + 7})
    result = evaluate_regression(frame, ["feature"], "target")
    assert result["rows"] == 100
    assert result["r2"] > 0.99
    assert result["mae"] < result["baseline_mae"]


def test_regression_rejects_missing_columns_and_non_numeric_values():
    with pytest.raises(ValueError, match="missing required columns"):
        evaluate_regression(pd.DataFrame({"x": [1, 2]}), ["x"], "target")
    invalid = pd.DataFrame({"x": [1, 2, "bad", 4, 5, 6, 7, 8, 9, 10], "y": range(10)})
    with pytest.raises(ValueError, match="finite numeric"):
        evaluate_regression(invalid, ["x"], "y")


def test_load_numeric_dataset_checks_required_columns(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"x": range(12), "y": range(12)}).to_csv(csv_path, index=False)
    loaded = load_numeric_dataset(csv_path, ["x", "y"])
    assert loaded.shape == (12, 2)
    with pytest.raises(ValueError, match="missing required columns"):
        load_numeric_dataset(csv_path, ["missing"])


def test_student_summary_statistics():
    scores = pd.DataFrame({
        "math": [60, 70, 80, 90],
        "english": [50, 60, 70, 80],
        "science": [70, 70, 80, 90],
    })
    summary = summarize_scores(scores)
    assert summary.loc["math", "mean"] == 75
    assert summary.loc["math", "median"] == 75
    assert summary.loc["science", "mode"] == 70
    assert summary.loc["math", "p50"] == 75


def test_student_loader_rejects_missing_subject_columns(tmp_path):
    csv_path = tmp_path / "students.csv"
    pd.DataFrame({"math": [70], "english": [80]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="missing subject columns"):
        load_student_scores(csv_path)
