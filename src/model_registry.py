from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    accuracy_score,
    f1_score
)

from sklearn.base import clone
import joblib

def train_models(X, y, task, preprocessor, models):

    stratify = y if task == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    results = {}
    trained_models = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        if task == "regression":
            metrics = {
                "R2": r2_score(y_test, predictions),
                "MAE": mean_absolute_error(y_test, predictions)
            }

        else:
            metrics = {
                "Accuracy": accuracy_score(y_test, predictions),
                "F1": f1_score(
                    y_test, predictions,
                    average="weighted"
                )
            }

        results[name] = metrics
        trained_models[name] = pipeline

    return results, trained_models