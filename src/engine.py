from .preprocessing import build_preprocessor
from .model_registry import train_models
from .trainer import get_models
def run_engine(df, target, task):
#validate
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found!")
    
    if task not in ["regression", "classification"]:
        raise ValueError("Task must be regression or classification")
    
    

    X = df.drop(columns=[target])
    y = df[target]

    preprocessor = build_preprocessor(X)

    models = get_models(task)

    # 6. Train and evaluate
    results, trained_models = train_models(
        X, y, task, preprocessor, models
    )


    return {
        "results": results,
        "trained_models": trained_models
    }