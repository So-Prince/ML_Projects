import argparse
from pathlib import Path

from ml_common import evaluate_regression, load_numeric_dataset, plot_predictions, print_regression_report

FEATURES = ["study_hours", "attendance", "previous_score", "sleep_hours", "assignments_completed"]
TARGET = "final_score"
DEFAULT_DATASET = Path(__file__).with_name("exampredictor.csv")


def run(data_path=DEFAULT_DATASET, show_plot=False):
    dataset = load_numeric_dataset(data_path, FEATURES + [TARGET])
    evaluation = evaluate_regression(dataset, FEATURES, TARGET)
    print_regression_report("Exam score prediction", evaluation)
    if show_plot:
        plot_predictions(evaluation, "Actual vs predicted exam scores")
    return evaluation


def main():
    parser = argparse.ArgumentParser(description="Evaluate a linear model for exam scores.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to the input CSV.")
    parser.add_argument("--plot", action="store_true", help="Display an actual-versus-predicted plot.")
    args = parser.parse_args()
    try:
        run(args.data, args.plot)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
