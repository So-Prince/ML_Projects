import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUBJECTS = ["math", "english", "science"]
DEFAULT_DATASET = Path(__file__).with_name("students.csv")


def load_student_scores(path=DEFAULT_DATASET):
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Student dataset not found: {source}")
    frame = pd.read_csv(source)
    missing = [subject for subject in SUBJECTS if subject not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing subject columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Student dataset is empty.")
    scores = frame.loc[:, SUBJECTS].apply(pd.to_numeric, errors="coerce")
    if scores.isna().any().any() or not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("Subject scores must contain finite numeric values.")
    return scores


def summarize_scores(scores):
    summary = pd.DataFrame(index=SUBJECTS)
    summary["mean"] = scores.mean()
    summary["median"] = scores.median()
    summary["mode"] = scores.mode().iloc[0]
    summary["std_dev"] = scores.std()
    summary["variance"] = scores.var()
    for percentile in (50, 75, 90):
        summary[f"p{percentile}"] = scores.quantile(percentile / 100)
    return summary


def plot_score_distributions(scores):
    scores.hist(bins=10, figsize=(10, 6))
    plt.suptitle("Student score distributions by subject")
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Summarise student subject scores.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to the input CSV.")
    parser.add_argument("--plot", action="store_true", help="Display subject score histograms.")
    args = parser.parse_args()
    try:
        scores = load_student_scores(args.data)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"Records analysed: {len(scores)}")
    print(summarize_scores(scores).round(2).to_string())
    if args.plot:
        plot_score_distributions(scores)


if __name__ == "__main__":
    main()
