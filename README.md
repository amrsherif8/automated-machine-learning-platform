# ML Engine

A small AutoML project that loads a tabular dataset, preprocesses numerical and categorical columns, trains baseline models, and reports evaluation metrics.

## Requirements

Python 3.10 or newer is recommended.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python main.py
```

The current example loads `data.csv`, predicts the `Scores` column as a regression task, and prints each model's R² and MAE.

To use another dataset, update the file path, target column, and task in `main.py`. Supported dataset formats are CSV, JSON, and Excel.

## Project structure

- `main.py`: example entry point
- `src/loader.py`: dataset loading
- `src/preprocessing.py`: missing-value handling, scaling, and categorical encoding
- `src/trainer.py`: baseline model selection
- `src/model_registry.py`: model training and evaluation
- `src/engine.py`: pipeline orchestration
- `src/predictor.py`: load a saved model and make predictions
- `src/profiler.py`: basic dataset profiling
