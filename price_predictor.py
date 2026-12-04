import argparse
from pathlib import Path

from ml_common import evaluate_regression, load_numeric_dataset, plot_predictions, print_regression_report

FEATURES = ["size_sqft", "bedrooms", "age", "distance_city"]
TARGET = "price"
DEFAULT_DATASET = Path(__file__).with_name("price_predictor.csv")


def run(data_path=DEFAULT_DATASET, show_plot=False):
    dataset = load_numeric_dataset(data_path, FEATURES + [TARGET])
    evaluation = evaluate_regression(dataset, FEATURES, TARGET)
    print_regression_report("House price prediction", evaluation)
    if show_plot:
        plot_predictions(evaluation, "Actual vs predicted house prices")
    return evaluation


def main():
    parser = argparse.ArgumentParser(description="Evaluate a linear model for house prices.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to the input CSV.")
    parser.add_argument("--plot", action="store_true", help="Display an actual-versus-predicted plot.")
    args = parser.parse_args()
    try:
        run(args.data, args.plot)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
