import json
import math
import os
import re
import shutil
import tempfile
import uuid
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import joblib
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.loader import load_dataset
from src.profiler import profile_dataset
from src.engine import run_engine
from src.predictor import make_prediction


BASE_DIR = os.path.join(tempfile.gettempdir(), "ml_engine_api")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = (".csv", ".json", ".xlsx", ".xls")
DATE_PARTS = ("year", "month", "day", "dayofweek", "quarter", "dayofyear", "hour")
DATE_ACTIONS = ("extract", "drop")

DATASETS: Dict[str, dict] = {}
MODELS: Dict[str, dict] = {}

app = FastAPI(title="ML Engine API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    target: Optional[str] = None
    task: Optional[str] = None
    drop_columns: List[str] = Field(default_factory=list)
    date_columns: Dict[str, str] = Field(default_factory=dict)
    date_parts: List[str] = Field(default_factory=lambda: ["year", "month", "day", "dayofweek"])
    reference_column: Optional[str] = None


class PredictRequest(BaseModel):
    records: List[Dict]
    model_name: Optional[str] = None


def native(obj):
    if isinstance(obj, dict):
        return {str(k): native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [native(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def parse_dates(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce")


def days_from_epoch(series):
    parsed = parse_dates(series)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    return (parsed - pd.Timestamp("1970-01-01")).dt.days


def detect_date_columns(df):
    found = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            found.append(col)
            continue
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            continue
        values = series.dropna()
        if values.empty:
            continue
        if pd.to_numeric(values, errors="coerce").notna().all():
            continue
        parsed = parse_dates(values)
        if parsed.notna().mean() >= 0.8:
            found.append(col)
    return found


def apply_dates(df, date_columns, date_parts):
    out = df.copy()
    for col, action in date_columns.items():
        if col not in out.columns:
            continue
        if action == "extract":
            parsed = parse_dates(out[col])
            for part in date_parts:
                out[f"{col}_{part}"] = getattr(parsed.dt, part)
        out = out.drop(columns=[col])
    return out


def infer_task(y):
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    values = y.dropna()
    if values.empty:
        return "classification"
    unique = values.nunique()
    has_decimals = bool((values % 1 != 0).any())
    if has_decimals or unique > 20 or unique / len(values) > 0.5:
        return "regression"
    return "classification"


def describe_columns(df, date_cols):
    columns = []
    for col in df.columns:
        columns.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "unique": int(df[col].nunique(dropna=True)),
            "missing": int(df[col].isna().sum()),
            "is_date": col in date_cols,
            "suggested_task": infer_task(df[col]) if col not in date_cols else None,
        })
    return columns


def get_dataset(dataset_id):
    if dataset_id not in DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return DATASETS[dataset_id]


def target_question(df, date_cols):
    return {
        "status": "needs_input",
        "needs": "target",
        "question": "Which column do you want to predict (target)?",
        "columns": describe_columns(df, date_cols),
        "date_columns_detected": date_cols,
        "next": "POST /datasets/{dataset_id}/train with {\"target\": \"<column>\"}",
    }


@app.get("/")
def root():
    return 

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please provide a CSV, JSON, or Excel file.",
        )

    dataset_id = uuid.uuid4().hex[:12]
    path = os.path.join(UPLOAD_DIR, f"{dataset_id}{ext}")

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        df = load_dataset(path)
    except Exception as exc:
        os.remove(path)
        raise HTTPException(status_code=400, detail=str(exc))

    date_cols = detect_date_columns(df)
    DATASETS[dataset_id] = {
        "path": path,
        "filename": file.filename,
        "df": df,
        "date_columns": date_cols,
    }

    response = target_question(df, date_cols)
    response["dataset_id"] = dataset_id
    response["filename"] = file.filename
    response["profile"] = profile_dataset(df)
    response["preview"] = json.loads(df.head(5).to_json(orient="records", date_format="iso"))
    response["next"] = f"POST /datasets/{dataset_id}/train with {{\"target\": \"<column>\"}}"
    return native(response)


@app.get("/datasets/{dataset_id}")
def dataset_info(dataset_id: str):
    dataset = get_dataset(dataset_id)
    df = dataset["df"]
    return native({
        "dataset_id": dataset_id,
        "filename": dataset["filename"],
        "profile": profile_dataset(df),
        "columns": describe_columns(df, dataset["date_columns"]),
        "date_columns_detected": dataset["date_columns"],
    })


@app.post("/datasets/{dataset_id}/train")
def train(dataset_id: str, request: TrainRequest):
    dataset = get_dataset(dataset_id)
    df = dataset["df"]
    date_cols = dataset["date_columns"]

    if not request.target:
        response = target_question(df, date_cols)
        response["dataset_id"] = dataset_id
        return native(response)

    if request.target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{request.target}' not found!")

    target_is_date = request.target in date_cols

    if request.target in request.date_columns:
        raise HTTPException(status_code=400, detail="Do not list the target in date_columns")

    if target_is_date and request.task == "classification":
        raise HTTPException(status_code=400, detail="A date target must use regression")

    reference = None
    if request.reference_column not in (None, "none"):
        reference = request.reference_column
        if not target_is_date:
            raise HTTPException(status_code=400, detail="reference_column is only for a date target")
        if reference not in date_cols or reference == request.target:
            raise HTTPException(status_code=400, detail="reference_column must be another date column")
        if reference in request.drop_columns:
            raise HTTPException(status_code=400, detail="reference_column cannot be in drop_columns")

    if target_is_date and request.reference_column is None:
        others = [c for c in date_cols if c != request.target]
        if others:
            return native({
                "status": "needs_input",
                "needs": "reference_column",
                "dataset_id": dataset_id,
                "question": "The target is a date. Predict the absolute date, or the gap in days from another date column?",
                "options": others + ["none"],
                "example": {"target": request.target, "reference_column": others[0]},
            })

    if request.task is not None and request.task not in ["regression", "classification"]:
        raise HTTPException(status_code=400, detail="Task must be regression or classification")

    unknown_drop = [c for c in request.drop_columns if c not in df.columns]
    if unknown_drop:
        raise HTTPException(status_code=400, detail=f"Columns to drop not found: {unknown_drop}")

    if request.target in request.drop_columns:
        raise HTTPException(status_code=400, detail="Target cannot be in drop_columns")

    unknown_dates = [c for c in request.date_columns if c not in df.columns]
    if unknown_dates:
        raise HTTPException(status_code=400, detail=f"Date columns not found: {unknown_dates}")

    bad_actions = {c: a for c, a in request.date_columns.items() if a not in DATE_ACTIONS}
    if bad_actions:
        raise HTTPException(
            status_code=400,
            detail=f"Date action must be one of {list(DATE_ACTIONS)}, got: {bad_actions}",
        )

    bad_parts = [p for p in request.date_parts if p not in DATE_PARTS]
    if bad_parts or not request.date_parts:
        raise HTTPException(
            status_code=400,
            detail=f"date_parts must be a non-empty list from {list(DATE_PARTS)}",
        )

    unresolved = [
        c for c in date_cols
        if c not in request.date_columns and c not in request.drop_columns and c != request.target
    ]
    if unresolved:
        return native({
            "status": "needs_input",
            "needs": "date_columns",
            "dataset_id": dataset_id,
            "question": "Date columns were detected. For each one choose 'extract' (turn it into year/month/day/... features) or 'drop' (ignore it).",
            "date_columns_detected": unresolved,
            "options": list(DATE_ACTIONS),
            "date_parts_available": list(DATE_PARTS),
            "example": {
                "target": request.target,
                "date_columns": {c: "extract" for c in unresolved},
                "date_parts": ["year", "month", "day", "dayofweek"],
            },
        })

    work = df.drop(columns=request.drop_columns)
    work = apply_dates(work, request.date_columns, request.date_parts)

    if target_is_date:
        work[request.target] = days_from_epoch(work[request.target])
        if reference:
            work[request.target] = work[request.target] - days_from_epoch(df[reference])

    rows_before = len(work)
    work = work.dropna(subset=[request.target])
    rows_dropped = rows_before - len(work)

    if work.drop(columns=[request.target]).shape[1] == 0:
        raise HTTPException(status_code=400, detail="No feature columns left to train on")

    if work.empty:
        raise HTTPException(status_code=400, detail="Target column has no valid values")

    task = "regression" if target_is_date else (request.task or infer_task(work[request.target]))

    try:
        output = run_engine(work, request.target, task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    results = native(output["results"])
    trained_models = output["trained_models"]

    score_key = "R2" if task == "regression" else "Accuracy"
    scored = {n: m[score_key] for n, m in results.items() if m.get(score_key) is not None}
    best_model = max(scored, key=scored.get) if scored else next(iter(results))

    model_id = uuid.uuid4().hex[:12]
    model_dir = os.path.join(MODELS_DIR, model_id)
    os.makedirs(model_dir, exist_ok=True)

    paths = {}
    for name, pipeline in trained_models.items():
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
        paths[name] = os.path.join(model_dir, f"{safe_name}.joblib")
        joblib.dump(pipeline, paths[name])

    required_columns = [c for c in work.columns if c != request.target]
    raw_required = [
        c for c in df.columns
        if c != request.target and c not in request.drop_columns
    ]

    MODELS[model_id] = {
        "dataset_id": dataset_id,
        "target": request.target,
        "task": task,
        "drop_columns": request.drop_columns,
        "date_columns": request.date_columns,
        "date_parts": request.date_parts,
        "feature_columns": required_columns,
        "input_columns": raw_required,
        "results": results,
        "best_model": best_model,
        "paths": paths,
        "target_is_date": target_is_date,
        "reference_column": reference,
    }

    return native({
        "status": "trained",
        "model_id": model_id,
        "dataset_id": dataset_id,
        "target": request.target,
        "task": task,
        "task_inferred": request.task is None,
        "rows_used": len(work),
        "rows_dropped_missing_target": rows_dropped,
        "results": results,
        "best_model": best_model,
        "best_score": {score_key: results[best_model].get(score_key)},
        "input_columns": raw_required,
        "target_is_date": target_is_date,
        "reference_column": reference,
        "next": f"POST /models/{model_id}/predict",
    })


@app.get("/models")
def list_models():
    return native([
        {
            "model_id": model_id,
            "target": meta["target"],
            "task": meta["task"],
            "best_model": meta["best_model"],
        }
        for model_id, meta in MODELS.items()
    ])


@app.get("/models/{model_id}")
def model_info(model_id: str):
    if model_id not in MODELS:
        raise HTTPException(status_code=404, detail="Model not found")
    meta = MODELS[model_id]
    return native({
        "model_id": model_id,
        "dataset_id": meta["dataset_id"],
        "target": meta["target"],
        "task": meta["task"],
        "results": meta["results"],
        "best_model": meta["best_model"],
        "available_models": list(meta["paths"].keys()),
        "input_columns": meta["input_columns"],
        "date_columns": meta["date_columns"],
        "date_parts": meta["date_parts"],
    })


@app.post("/models/{model_id}/predict")
def predict(model_id: str, request: PredictRequest):
    if model_id not in MODELS:
        raise HTTPException(status_code=404, detail="Model not found")

    meta = MODELS[model_id]
    model_name = request.model_name or meta["best_model"]

    if model_name not in meta["paths"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_name}' not found. Available: {list(meta['paths'].keys())}",
        )

    if not request.records:
        raise HTTPException(status_code=400, detail="records must not be empty")

    new_data = pd.DataFrame(request.records)

    missing = [c for c in meta["input_columns"] if c not in new_data.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"message": "Missing input columns", "missing": missing, "required": meta["input_columns"]},
        )

    reference_days = None
    if meta["reference_column"]:
        reference_days = days_from_epoch(new_data[meta["reference_column"]])

    new_data = new_data.drop(columns=[c for c in meta["drop_columns"] if c in new_data.columns])
    new_data = apply_dates(new_data, meta["date_columns"], meta["date_parts"])
    new_data = new_data[meta["feature_columns"]]

    try:
        predictions = make_prediction(meta["paths"][model_name], new_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if meta["target_is_date"]:
        days = np.asarray(predictions, dtype=float)
        if reference_days is not None:
            days = days + reference_days.to_numpy(dtype=float)
        predictions = [
            None if np.isnan(d) else (pd.Timestamp("1970-01-01") + pd.to_timedelta(int(round(d)), unit="D")).strftime("%Y-%m-%d")
            for d in days
        ]

    return native({
        "model_id": model_id,
        "model_name": model_name,
        "target": meta["target"],
        "predictions": predictions,
    })


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
