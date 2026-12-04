# Machine Learning Projects

A collection of Python exercises exploring data analysis and introductory machine-learning workflows.

## Projects and scripts
- `students_perf_analyzer.py` — descriptive analysis of student subject scores.
- `price_predictor.py` — exploratory work and a basic house-price regression exercise.
- `exam_pre.py` — an introductory exam-score prediction workflow.
- CSV files provide supporting datasets for the scripts.

## Technologies
- Python
- pandas
- NumPy
- Matplotlib
- SciPy
- scikit-learn

## Setup
Create a virtual environment and install the commonly used dependencies:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install pandas numpy matplotlib scipy scikit-learn

## Run
From the repository root, run an individual script:

    python students_perf_analyzer.py
    python price_predictor.py
    python exam_pre.py

Some scripts generate or overwrite CSV files. Review the source and back up any data you want to preserve before execution.

## Methodology considerations
The current scripts are learning exercises. For reliable model evaluation:
- Keep a fixed, reproducible dataset split.
- Fit preprocessing only on training data.
- Compare results with a baseline model.
- Report metrics on held-out data.
- Avoid using randomly generated target values as evidence of predictive performance.

## Author
Prince Ofuru Solomon — [GitHub](https://github.com/So-Prince)

*Experimental learning repository; results are not validated production models.*