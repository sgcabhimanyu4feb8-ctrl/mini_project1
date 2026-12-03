from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                             ("encode", OneHotEncoder(handle_unknown="ignore"))])
    parts = []
    if num:
        parts.append(("numeric", numeric, num))
    if cat:
        parts.append(("categorical", categorical, cat))
    return ColumnTransformer(parts, remainder="drop")


def _estimators(X: pd.DataFrame, y_train: pd.Series, random_state: int) -> list[tuple[str, Any]]:
    classes = y_train.nunique()
    estimators: list[tuple[str, Any]] = [
        ("Logistic Regression", LogisticRegression(max_iter=1500, class_weight="balanced")),
        ("Random Forest", RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=random_state, n_jobs=-1)),
    ]
    if XGBClassifier is not None:
        estimators.append(("XGBoost", XGBClassifier(n_estimators=180, max_depth=3, learning_rate=.05, subsample=.9,
                                                     colsample_bytree=.9, eval_metric="logloss", random_state=random_state,
                                                     n_jobs=2, verbosity=0)))
    estimators.extend([
        ("Support Vector Machine", SVC(C=1.0, class_weight="balanced", random_state=random_state)),
        ("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=max(1, min(7, len(y_train) // 4)))),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=120, learning_rate=.05, max_depth=2, random_state=random_state)),
    ])
    result = []
    for name, model in estimators:
        pipeline = Pipeline([("preprocess", _preprocessor(X)), ("classifier", model)])
        # Calibrate the complete preprocessing + SVM pipeline in each calibration fold.
        if name == "Support Vector Machine":
            result.append((name, CalibratedClassifierCV(estimator=pipeline, method="sigmoid", cv=3, ensemble=False)))
        else:
            result.append((name, pipeline))
    return result


def _metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float=.5) -> dict[str, Any]:
    pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, pred)), "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y_true, pred, zero_division=0)), "confusion_matrix": [[tn, fp], [fn, tp]],
        "brier_score": float(brier_score_loss(y_true, probs)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probs))
        metrics["pr_auc"] = float(average_precision_score(y_true, probs))
        fpr, tpr, _ = roc_curve(y_true, probs)
        precision, recall, _ = precision_recall_curve(y_true, probs)
        observed, predicted = calibration_curve(y_true, probs, n_bins=min(10, max(2, len(y_true) // 5)), strategy="uniform")
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        metrics["pr_curve"] = {"precision": precision.tolist(), "recall": recall.tolist()}
        metrics["calibration_curve"] = {"predicted_probability": predicted.tolist(), "observed_fraction": observed.tolist()}
    else:
        metrics.update({"roc_auc": None, "pr_auc": None})
    return metrics


def _search_space(name: str) -> dict[str, list[Any]]:
    spaces = {
        "Logistic Regression": {"classifier__C":[.01,.1,1,10]},
        "Random Forest": {"classifier__n_estimators":[150,250,400], "classifier__max_depth":[None,4,8,12],
                          "classifier__min_samples_leaf":[1,2,4]},
        "XGBoost": {"classifier__n_estimators":[100,180,260], "classifier__max_depth":[2,3,4],
                    "classifier__learning_rate":[.03,.05,.1], "classifier__subsample":[.8,1.0]},
        "Support Vector Machine": {"estimator__classifier__C":[.1,1,10], "estimator__classifier__gamma":["scale","auto"]},
        "K-Nearest Neighbors": {"classifier__n_neighbors":[3,5,7,9,11], "classifier__weights":["uniform","distance"]},
        "Gradient Boosting": {"classifier__n_estimators":[80,120,180], "classifier__learning_rate":[.03,.05,.1],
                              "classifier__max_depth":[1,2,3]},
    }
    return spaces[name]


def train_bundle(frame: pd.DataFrame, target: str, positive_label: Any | None = None,
                 test_size: float=.2, random_state: int=42, tune_hyperparameters: bool=False) -> dict[str, Any]:
    if target not in frame.columns:
        raise ValueError("Selected target column does not exist.")
    clean = frame.dropna(subset=[target]).copy()
    yraw = clean.pop(target)
    labels = list(pd.unique(yraw))
    if positive_label is None:
        if set(labels) == {0, 1} or set(labels) == {0.0, 1.0}:
            positive_label = [1]
        else:
            raise ValueError("Choose the positive class explicitly; this target is not encoded as 0/1.")
    positive_labels = positive_label if isinstance(positive_label, list) else [positive_label]
    if not positive_labels or any(value not in labels for value in positive_labels) or len(positive_labels) == len(labels):
        raise ValueError("Choose valid positive labels and leave at least one negative label.")
    # The positive-label selection is explicit; remaining labels form the negative class.
    y = yraw.isin(positive_labels).astype(int)
    counts = y.value_counts()
    if counts.min() < 4:
        raise ValueError("Each binary class needs at least four records for a stratified holdout and stacking.")
    X = clean
    if X.shape[1] == 0:
        raise ValueError("Select a target and at least one input feature.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    if y_train.value_counts().min() < 4:
        raise ValueError("The training partition needs at least four records from each class for nested stacking and SVM probability calibration.")
    folds = min(5, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Not enough records per class for out-of-fold stacking.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    estimators = _estimators(X_train, y_train, random_state)
    metrics: dict[str, Any] = {}
    fitted: dict[str, Any] = {}
    tuning: dict[str, Any] = {}
    selected_estimators: list[tuple[str, Any]] = []
    start = time.time()
    for name, estimator in estimators:
        if tune_hyperparameters:
            space = _search_space(name)
            if name == "K-Nearest Neighbors":
                max_neighbors = max(1, int(len(y_train) * (folds - 1) / folds))
                space["classifier__n_neighbors"] = [n for n in space["classifier__n_neighbors"] if n <= max_neighbors] or [1]
            search = RandomizedSearchCV(estimator, space, n_iter=6, scoring="roc_auc", cv=cv,
                                        random_state=random_state, n_jobs=1, refit=True, error_score="raise")
            search.fit(X_train, y_train)
            estimator = search.best_estimator_
            tuning[name] = {"best_params":search.best_params_, "best_cv_roc_auc":float(search.best_score_)}
        else:
            tuning[name] = {"tuned":False}
        estimator.fit(X_train, y_train)
        probs = estimator.predict_proba(X_test)[:, 1]
        metrics[name] = _metrics(y_test.to_numpy(), probs)
        fitted[name] = estimator
        selected_estimators.append((name, estimator))
    stacking = StackingClassifier(estimators=selected_estimators, final_estimator=LogisticRegression(max_iter=1500, class_weight="balanced"),
                                  cv=cv, stack_method="predict_proba", passthrough=False, n_jobs=1)
    stacking.fit(X_train, y_train)
    raw_stack = stacking.predict_proba(X_test)[:, 1]
    metrics["Stacked Ensemble"] = _metrics(y_test.to_numpy(), raw_stack)
    fitted["Stacked Ensemble"] = stacking
    calibration = None
    calibration_status = "Unavailable: calibration needs at least three examples per class in the training partition."
    try:
        calibration = CalibratedClassifierCV(estimator=stacking, method="sigmoid", cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state+1))
        calibration.fit(X_train, y_train)
        calibrated = calibration.predict_proba(X_test)[:, 1]
        metrics["Calibrated Ensemble"] = _metrics(y_test.to_numpy(), calibrated)
        calibration_status = "Sigmoid calibration fitted on training folds; evaluation uses held-out test data."
    except Exception as exc:
        calibration = None
        calibration_status = f"Unavailable for this dataset: {exc}"
    cv_summary: dict[str, Any] = {}
    for name, estimator in estimators:
        try:
            scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring={"roc_auc":"roc_auc", "recall":"recall"}, n_jobs=1)
            cv_summary[name] = {m: {"mean": float(np.mean(scores[f"test_{m}"])), "std": float(np.std(scores[f"test_{m}"], ddof=1) if folds > 1 else 0.0)} for m in ("roc_auc", "recall")}
        except Exception as exc:
            cv_summary[name] = {"error": str(exc)}
    if tune_hyperparameters:
        cv_summary["Stacked Ensemble"] = {"note":"The individual base-model search is fitted on the full training partition. An outer stacked CV score is omitted here to avoid reporting an optimistically selected configuration."}
    else:
        try:
            scores = cross_validate(stacking, X_train, y_train, cv=cv,
                                    scoring={"roc_auc":"roc_auc", "recall":"recall"}, n_jobs=1)
            cv_summary["Stacked Ensemble"] = {
                metric:{"mean":float(np.mean(scores[f"test_{metric}"])),
                        "std":float(np.std(scores[f"test_{metric}"], ddof=1) if folds > 1 else 0.0)}
                for metric in ("roc_auc", "recall")
            }
        except Exception as exc:
            cv_summary["Stacked Ensemble"] = {"error":str(exc)}
    experiment_id = uuid.uuid4().hex[:12]
    try:
        imp = permutation_importance(stacking, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=random_state, n_jobs=1)
        importance = sorted([{"feature": str(c), "importance_mean": float(m), "importance_std": float(s)} for c,m,s in zip(X.columns, imp.importances_mean, imp.importances_std)], key=lambda x:x["importance_mean"], reverse=True)
    except Exception:
        importance = []
    return {"experiment_id": experiment_id, "models": fitted, "calibrator": calibration,
            "feature_columns": list(X.columns),
            "feature_types": {str(name): ("categorical" if not pd.api.types.is_numeric_dtype(X[name]) else "numeric") for name in X.columns},
            "explanation_background": X_train.head(min(20, len(X_train))).astype(object).where(pd.notna(X_train.head(min(20, len(X_train)))), None).to_dict(orient="records"),
            "target": target, "positive_labels": [str(x) for x in positive_labels],
            "negative_labels": [str(x) for x in labels if x not in positive_labels],
            "metrics": metrics, "cross_validation": cv_summary, "feature_importance": importance,
            "tuning": tuning,
            "calibration_status": calibration_status, "train_rows": len(X_train), "test_rows": len(X_test),
            "folds": folds, "random_state": random_state, "trained_seconds": round(time.time()-start, 2),
            "class_counts": {str(k): int(v) for k,v in yraw.value_counts().items()}, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
