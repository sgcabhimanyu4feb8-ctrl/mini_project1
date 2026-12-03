from __future__ import annotations

import io
import csv
import uuid
from typing import Any

import numpy as np
import pandas as pd


MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_ROWS = 250_000
MAX_COLUMNS = 500
ALIASES = {
    "age": ["age", "patient_age"], "sex": ["sex", "gender"],
    "cp": ["cp", "chest_pain", "chest_pain_type", "chestpain"],
    "trestbps": ["trestbps", "resting_bp", "resting_blood_pressure", "blood_pressure"],
    "chol": ["chol", "cholesterol", "serum_cholesterol"],
    "fbs": ["fbs", "fasting_blood_sugar"], "restecg": ["restecg", "resting_ecg"],
    "thalach": ["thalach", "max_heart_rate", "maximum_heart_rate"],
    "exang": ["exang", "exercise_angina", "exercise_induced_angina"],
    "oldpeak": ["oldpeak", "st_depression"], "slope": ["slope"],
    "ca": ["ca", "major_vessels", "num_major_vessels"], "thal": ["thal", "thalassemia"],
    "target": ["target", "heartdisease", "heart_disease", "output", "label", "diagnosis", "condition"]
}


def normalize_name(name: str) -> str:
    return "".join(ch for ch in name.lower().strip() if ch.isalnum())


def inspect_frame(frame: pd.DataFrame) -> dict[str, Any]:
    rows = frame.head(12).astype(object).where(pd.notna(frame.head(12)), None).to_dict(orient="records")
    candidate_targets = []
    reverse = {normalize_name(alias): canonical for canonical, aliases in ALIASES.items() for alias in aliases}
    for col in frame.columns:
        if reverse.get(normalize_name(str(col))) == "target":
            candidate_targets.append(str(col))
    numeric = [str(c) for c in frame.select_dtypes(include="number").columns]
    categorical = [str(c) for c in frame.columns if str(c) not in numeric]
    missing = {str(k): int(v) for k, v in frame.isna().sum().items()}
    outliers: dict[str, int] = {}
    for col in numeric:
        series = frame[col].dropna()
        if len(series):
            q1, q3 = series.quantile([.25, .75])
            spread = q3 - q1
            outliers[col] = int(((series < q1 - 1.5 * spread) | (series > q3 + 1.5 * spread)).sum())
    correlation_columns = numeric[:15]
    correlation_values: list[list[float | None]] = []
    if correlation_columns:
        corr = frame[correlation_columns].corr().astype(object)
        corr = corr.where(pd.notna(corr), None)
        correlation_values = [[None if pd.isna(value) else float(value) for value in row] for row in corr.to_numpy().tolist()]
    numeric_summary = frame[numeric].describe().T.reset_index().rename(columns={"index":"feature"}).astype(object)
    numeric_summary = numeric_summary.where(pd.notna(numeric_summary), None).to_dict(orient="records") if numeric else []
    return {
        "rows": len(frame), "columns_count": len(frame.columns), "columns": [str(c) for c in frame.columns],
        "preview": rows, "dtypes": {str(c): str(t) for c, t in frame.dtypes.items()},
        "numeric_columns": numeric, "categorical_columns": categorical,
        "missing_values": missing, "duplicate_rows": int(frame.duplicated().sum()),
        "outlier_counts_iqr": outliers, "target_candidates": candidate_targets,
        "numeric_summary": numeric_summary,
        "correlation": {"columns": correlation_columns, "values": correlation_values},
        "class_distribution": {}, "target": None,
    }


def clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    view = frame.astype(object).where(pd.notna(frame), None)
    records = view.to_dict(orient="records")
    return [
        {
            str(column): value.item() if isinstance(value, np.generic) else value
            for column, value in record.items()
        }
        for record in records
    ]


def read_csv_bytes(data: bytes) -> tuple[pd.DataFrame, str]:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV must be non-empty and no larger than 30 MB.")
    try:
        header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    except (UnicodeDecodeError, StopIteration, csv.Error) as exc:
        raise ValueError("CSV must start with a valid UTF-8 header row.") from exc
    cleaned_header = [str(value).strip() for value in header]
    if not cleaned_header or any(not value for value in cleaned_header):
        raise ValueError("Every column must have a name.")
    if len(set(cleaned_header)) != len(cleaned_header):
        raise ValueError("Column names must be unique.")
    try:
        frame = pd.read_csv(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Could not read this CSV: {exc}") from exc
    if frame.empty or frame.shape[0] > MAX_ROWS or frame.shape[1] > MAX_COLUMNS:
        raise ValueError("Dataset must contain rows and be within the 250,000 row / 500 column limits.")
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    frame.columns = [str(c).strip() for c in frame.columns]
    if not all(frame.columns):
        raise ValueError("Every column must have a name.")
    return frame, uuid.uuid4().hex[:12]
