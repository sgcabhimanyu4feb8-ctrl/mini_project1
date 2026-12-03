from __future__ import annotations

import csv
import io
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.core.state import workspace
from app.data.ingestion import clean_records, inspect_frame, read_csv_bytes
from app.models.training import train_bundle
from app.schemas.api import ConfigureRequest, PredictRequest, TrainRequest


router = APIRouter(prefix="/api")
ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "artifacts")


def _require_frame() -> pd.DataFrame:
    if workspace.frame is None:
        raise HTTPException(409, "Upload a dataset before continuing.")
    return workspace.frame


@router.post("/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if workspace.training_status.get("status") == "running":
        raise HTTPException(409, "Wait for the current training run to finish before replacing its dataset.")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(415, "Please upload a .csv file.")
    content = await file.read()
    try:
        frame, dataset_id = read_csv_bytes(content)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    with workspace.lock:
        workspace.frame, workspace.dataset_id = frame, dataset_id
        workspace.target, workspace.positive_labels, workspace.model_bundle = None, None, None
        workspace.training_status = {"status": "idle", "progress": 0}
    summary = inspect_frame(frame)
    summary["dataset_id"] = dataset_id
    return summary


@router.get("/dataset/summary")
def dataset_summary():
    frame = _require_frame()
    summary = inspect_frame(frame)
    summary.update({"dataset_id": workspace.dataset_id, "target": workspace.target})
    if workspace.target and workspace.target in frame:
        summary["class_distribution"] = {str(k): int(v) for k, v in frame[workspace.target].value_counts(dropna=False).items()}
        summary["positive_labels"] = [str(x) for x in (workspace.positive_labels or [])]
    return summary


@router.get("/dataset/preview")
def dataset_preview(limit: int = 20):
    frame = _require_frame()
    limit = max(1, min(limit, 100))
    return {"columns": [str(c) for c in frame.columns], "rows": clean_records(frame.head(limit))}


@router.get("/dataset/values")
def dataset_values(column: str):
    frame = _require_frame()
    if column not in frame.columns:
        raise HTTPException(422, "Unknown column.")
    labels = list(pd.unique(frame[column].dropna()))
    return {"column":column,"values":[{"value":v.item() if hasattr(v,"item") else v,"count":int((frame[column]==v).sum())} for v in labels]}


@router.post("/dataset/configure")
def configure_dataset(request: ConfigureRequest):
    frame = _require_frame()
    if workspace.training_status.get("status") == "running":
        raise HTTPException(409, "Wait for the current training run to finish before changing target mapping.")
    if request.target not in frame.columns:
        raise HTTPException(422, "Target column is not in this dataset.")
    labels = list(pd.unique(frame[request.target].dropna()))
    positive = request.positive_labels if request.positive_labels is not None else request.positive_label
    if positive is None and set(labels) in ({0, 1}, {0.0, 1.0}):
        positive = 1
    if positive is None:
        raise HTTPException(422, {"message":"Choose which target label or labels count as the positive class.", "available_labels":[str(x) for x in labels]})
    positives = positive if isinstance(positive, list) else [positive]
    if not positives or any(item not in labels for item in positives) or len(positives) == len(labels):
        raise HTTPException(422, {"message":"Positive labels must be present and leave at least one negative label.", "available_labels":[str(x) for x in labels]})
    with workspace.lock:
        workspace.target = request.target
        workspace.positive_labels = positives
        workspace.model_bundle = None
        workspace.training_status = {"status":"idle", "message":"Target mapping changed; train a new model."}
    summary = inspect_frame(frame)
    summary.update({"target":request.target, "positive_labels":[str(x) for x in positives],
                    "class_distribution":{str(k):int(v) for k,v in frame[request.target].value_counts(dropna=False).items()}})
    return summary


def _train_task(test_size: float, random_state: int, target: str, positive: Any, tune_hyperparameters: bool):
    try:
        with workspace.lock:
            frame = workspace.frame.copy(deep=True)
            workspace.training_status = {"status":"running", "message":"Preparing a stratified split and fitting models"}
        bundle = train_bundle(frame, target, positive, test_size, random_state, tune_hyperparameters)
        with workspace.lock:
            workspace.training_status = {"status":"running", "message":"Saving the fitted model bundle"}
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        model_path = os.path.join(ARTIFACT_DIR, f"{bundle['experiment_id']}.joblib")
        joblib.dump(bundle, model_path)
        public = {k:v for k,v in bundle.items() if k not in ("models", "calibrator")}
        public.update({"dataset_id":workspace.dataset_id, "status":"complete", "artifact_version":bundle["experiment_id"]})
        with open(os.path.join(ARTIFACT_DIR, f"{bundle['experiment_id']}.json"), "w", encoding="utf-8") as history_file:
            json.dump(public, history_file, allow_nan=False)
        with workspace.lock:
            workspace.model_bundle = bundle
            workspace.training_status = {"status":"complete", "experiment_id":bundle["experiment_id"], "message":"Training and held-out evaluation complete"}
            workspace.experiments.insert(0, public)
    except Exception as exc:
        with workspace.lock:
            workspace.training_status = {"status":"failed", "error":str(exc)}


@router.post("/model/train", status_code=202)
def train_model(request: TrainRequest, background: BackgroundTasks):
    _require_frame()
    if not workspace.target:
        raise HTTPException(409, "Configure the target column before training.")
    if workspace.training_status["status"] == "running":
        raise HTTPException(409, "Training is already running.")
    labels = list(pd.unique(workspace.frame[workspace.target].dropna()))
    positive = workspace.positive_labels
    positive = positive or ([1] if set(labels) <= {0, 1} and 1 in labels else None)
    if positive is None:
        raise HTTPException(409, "Target positive class is missing. Configure the target again and select positive label(s).")
    background.add_task(_train_task, request.test_size, request.random_state, workspace.target, positive,
                        request.tune_hyperparameters)
    workspace.training_status = {"status":"running", "message":"Training queued"}
    return {"status":"running", "message":"Training started"}


@router.get("/model/status")
def model_status():
    return workspace.training_status


@router.get("/model/metrics")
def model_metrics():
    if not workspace.model_bundle:
        raise HTTPException(409, "No completed training run is available.")
    b = workspace.model_bundle
    return {k:b[k] for k in ("experiment_id","metrics","cross_validation","calibration_status","train_rows","test_rows","folds","created_at")}


@router.get("/model/schema")
def model_schema():
    if not workspace.model_bundle:
        raise HTTPException(409, "No completed training run is available.")
    b = workspace.model_bundle
    return {"features":[{"name":name, "dtype":b["feature_types"][name], "categorical":b["feature_types"][name] == "categorical"}
                         for name in b["feature_columns"]],
            "target":workspace.model_bundle["target"], "positive_labels":workspace.model_bundle["positive_labels"],
            "negative_labels":workspace.model_bundle["negative_labels"]}


@router.get("/model/comparison")
def model_comparison():
    if not workspace.model_bundle:
        raise HTTPException(409, "No completed training run is available.")
    return {"evaluation":"held_out_test", "models":workspace.model_bundle["metrics"], "cross_validation":workspace.model_bundle["cross_validation"]}


def _predict_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    bundle = workspace.model_bundle
    expected = bundle["feature_columns"]
    missing = [c for c in expected if c not in frame.columns]
    extra = [str(c) for c in frame.columns if c not in expected]
    if missing:
        raise HTTPException(422, {"message":"Input is missing required model features.", "missing_columns":missing, "unexpected_columns":extra})
    X = frame[expected]
    models = bundle["models"]
    out = pd.DataFrame(index=frame.index)
    for name, model in models.items():
        out[f"{name} probability"] = model.predict_proba(X)[:, 1]
    calibrated = bundle.get("calibrator")
    if calibrated is not None:
        out["Calibrated ensemble probability"] = calibrated.predict_proba(X)[:, 1]
    out["Predicted class"] = (out["Calibrated ensemble probability"] if calibrated is not None else out["Stacked Ensemble probability"]) >= .5
    out["Predicted class"] = out["Predicted class"].astype(int)
    return out, {"missing_values":{str(c):int(n) for c,n in frame[expected].isna().sum().items()}, "unexpected_columns_ignored":extra}


def _record_predictions(result: pd.DataFrame, source: str, limit: int=20):
    probability_column = "Calibrated ensemble probability" if "Calibrated ensemble probability" in result else "Stacked Ensemble probability"
    rows = result.tail(limit)
    created = datetime.now(timezone.utc).isoformat()
    events = [{"source":source,"predicted_class":int(row["Predicted class"]),
               "model_probability":float(row[probability_column]),"created_at":created} for _,row in rows.iterrows()]
    with workspace.lock:
        workspace.prediction_history = (events + workspace.prediction_history)[:20]


@router.post("/predict")
def predict(request: PredictRequest):
    if not workspace.model_bundle:
        raise HTTPException(409, "Train a model before making predictions.")
    frame = pd.DataFrame(request.records)
    result, data_quality = _predict_frame(frame)
    _record_predictions(result, "individual")
    return {"predictions":clean_records(result), "data_quality":data_quality,
            "label_mapping":{"0":workspace.model_bundle["negative_labels"], "1":workspace.model_bundle["positive_labels"]},
            "calibration_status":workspace.model_bundle["calibration_status"],
            "disclaimer":"Research output only; not a diagnosis or a measure of clinical certainty."}


@router.post("/predict/batch")
async def batch_predict(file: UploadFile = File(...)):
    if not workspace.model_bundle:
        raise HTTPException(409, "Train a model before making predictions.")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(415, "Please upload a .csv file.")
    try:
        frame, _ = read_csv_bytes(await file.read())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    result, quality = _predict_frame(frame)
    _record_predictions(result, "batch")
    csv_text = result.to_csv(index=False)
    summary = {"rows":len(result), "predicted_positive":int(result["Predicted class"].sum()),
              "mean_ensemble_probability":float(result["Calibrated ensemble probability"].mean() if "Calibrated ensemble probability" in result else result["Stacked Ensemble probability"].mean())}
    return {"summary":summary,"label_mapping":{"0":workspace.model_bundle["negative_labels"], "1":workspace.model_bundle["positive_labels"]},
            "data_quality":quality,"columns":list(result.columns),"rows":clean_records(result),"results_csv":csv_text,
            "disclaimer":"Research output only; not a diagnosis or a measure of clinical certainty."}


@router.get("/explain/global")
def explain_global():
    if not workspace.model_bundle:
        raise HTTPException(409, "Train a model before requesting explanations.")
    return {"method":"permutation importance on held-out test data (ROC-AUC scoring)",
            "feature_importance":workspace.model_bundle["feature_importance"],
            "note":"Feature importance describes model behavior and does not establish causation."}


@router.post("/explain/individual")
def explain_individual(request: PredictRequest):
    prediction = predict(request)
    bundle = workspace.model_bundle
    try:
        import shap
        feature_names = bundle["feature_columns"]
        background = pd.DataFrame(bundle["explanation_background"], columns=feature_names)
        current = pd.DataFrame(request.records, columns=feature_names)
        explainer = shap.KernelExplainer(lambda values: bundle["models"]["Stacked Ensemble"].predict_proba(
            pd.DataFrame(values, columns=feature_names))[:, 1], background)
        values = explainer.shap_values(current, nsamples=min(200, max(2 * len(feature_names) + 1, 80)))
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        cleaned_values = clean_records(current.iloc[[0]])[0]
        explanation = [{"feature":name, "value":cleaned_values[name], "shap_value":float(value)}
                       for name, value in zip(feature_names, values)]
        explanation.sort(key=lambda item:abs(item["shap_value"]), reverse=True)
        return {**prediction, "explanation":explanation,
                "explanation_status":"SHAP KernelExplainer for the fitted stacked ensemble.",
                "note":"Contributions explain this model output relative to sampled training rows. They do not establish clinical causes."}
    except (ImportError, Exception) as exc:
        return {**prediction, "explanation":None,
                "explanation_status":f"Individual SHAP explanation unavailable for this fitted model: {exc}",
                "note":"No individual feature contributions are invented."}


@router.get("/experiments")
def experiments():
    return {"experiments":workspace.experiments}


@router.get("/predictions/recent")
def recent_predictions():
    return {"predictions":workspace.prediction_history}


@router.get("/health")
def health():
    return {"status":"ok", "dataset_loaded":workspace.frame is not None, "model_trained":workspace.model_bundle is not None,
            "time":datetime.now(timezone.utc).isoformat()}
