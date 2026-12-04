# Machine Learning and Data Analysis Projects

A collection of Python exercises covering student-score analysis and introductory regression workflows. The scripts read the committed CSV datasets without replacing them and provide repeatable train/test evaluation.

## Projects

| Script | Purpose | Input |
| --- | --- | --- |
| `students_perf_analyzer.py` | Descriptive statistics and score distributions for three subjects | `students.csv` |
| `exam_pre.py` | Linear regression for exam-score exploration | `exampredictor.csv` |
| `price_predictor.py` | Linear regression for house-price exploration | `price_predictor.csv` |
| `ml_common.py` | Shared dataset validation, train/test evaluation, baseline, and plotting utilities | — |

## Technology

- Python 3.12+
- pandas and NumPy
- Matplotlib
- scikit-learn
- pytest

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the analyses

From the repository root:

```bash
python students_perf_analyzer.py
python students_perf_analyzer.py --plot

python exam_pre.py
python exam_pre.py --plot
python exam_pre.py --data path/to/exam_data.csv

python price_predictor.py
python price_predictor.py --plot
python price_predictor.py --data path/to/house_data.csv
```

The scripts do not overwrite the input CSV files. Plot windows are opt-in with `--plot`.

## Evaluation methodology

The regression workflows:
1. Validate required columns and reject missing, non-numeric, or non-finite values.
2. Split data into training and test sets with a fixed random seed.
3. Fit feature standardisation only on the training data using a scikit-learn pipeline.
4. Train a linear regression model.
5. Compare it with a mean-prediction baseline.
6. Report MAE, RMSE, and R² on held-out data.

The committed exam and house-price datasets are small learning datasets generated with random values. Their target variables are not guaranteed to have a meaningful relationship with the input features. A low or negative R² is therefore a result to report honestly, not something to conceal. These datasets do not establish real-world predictive performance.

The committed student dataset uses sequential labels instead of student names. Keep future datasets anonymised or synthetic; do not publish identifiable student information without an appropriate lawful basis and consent.

## Tests and quality checks

```bash
python -m compileall -q .
pytest -q
```

Tests cover numeric data validation, train/test evaluation, baseline comparison, and descriptive statistics.

## Project structure

```text
.
├── exam_pre.py
├── price_predictor.py
├── students_perf_analyzer.py
├── ml_common.py
├── tests/
│   └── test_ml_projects.py
├── exampredictor.csv
├── price_predictor.csv
├── students.csv
└── requirements.txt
```

## Author

Prince Ofuru Solomon — [GitHub](https://github.com/So-Prince)

*Educational analysis and model-evaluation exercises; not validated production prediction systems.*
