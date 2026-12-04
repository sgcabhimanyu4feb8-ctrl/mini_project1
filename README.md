# HeartShield

**Live app:** [Open HeartShield](https://heartshield-one.vercel.app/)

HeartShield is an academic demonstration of leakage-aware preprocessing, out-of-fold stacking, held-out evaluation, calibration, and batch inference for binary heart-disease datasets. It is not clinically validated and must not be used for diagnosis or medical decisions.

## Current implementation

- CSV upload and inspection: preview, inferred column types, missing values, duplicates, IQR outlier counts, and explicit target / positive-label selection.
- Training: stratified train/test split; numeric median imputation and scaling and categorical most-frequent imputation and one-hot encoding are fitted within each model pipeline; Logistic Regression, Random Forest, XGBoost (when installed), SVM, KNN, Gradient Boosting, and an out-of-fold `StackingClassifier` with Logistic Regression meta-learner. Optional randomized hyperparameter search uses training folds only.
- Evaluation: held-out accuracy, precision, sensitivity, specificity, F1, ROC-AUC, PR-AUC, confusion matrix, Brier score, and ROC / PR / calibration curve points; stratified CV ROC-AUC and sensitivity means / standard deviations are reported for base models and the stack when tuning is off; sigmoid calibration is attempted with training folds and reported when it succeeds.
- Inference: individual and batch predictions run through the saved training pipelines. Global permutation importance is computed on held-out test data. Individual SHAP KernelExplainer is attempted for the fitted stack and actual training background rows; the API reports when it cannot run for a particular schema.
- The Next.js frontend provides overview, dataset studio, individual and batch prediction, model laboratory, ensemble architecture, explainability, experiment history, and project context pages. It uses real API data and meaningful empty/error states.

Experiments and model artifacts are stored under `backend/artifacts`. The workspace dataset itself stays in process memory and needs to be uploaded again after an API restart. Artifacts are local files and should be kept private because they are derived from uploaded data.

## Public demo dataset

The Dataset Studio includes a one-click demo built from the 303-record Cleveland subset of the UCI Heart Disease dataset. It uses the published 13 inputs, preserves missing values for the preprocessing pipeline, and explicitly maps target labels 1–4 to positive and 0 to negative before training. The same public source and citation are linked in the interface. UCI licenses this dataset under CC BY 4.0: [dataset record and citation](https://archive.ics.uci.edu/dataset/45/heart%2Bdisease). These results are for an academic demonstration and are not clinical evidence.
## Run locally

Requirements: Python 3.10+ and Node.js with npm. This workspace includes a checksum-verified portable Node.js 24 LTS runtime under `.tools/node24` for the current Windows x64 environment; it does not change the machine-wide Node installation.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
uvicorn app.main:app --app-dir backend --reload --port 8000
```

In another terminal:

```powershell
cd frontend
..\.tools\node24\node-v24.23.0-win-x64\npm.cmd install
..\.tools\node24\node-v24.23.0-win-x64\npm.cmd run dev
```

Open the Next.js URL shown by npm (typically `http://localhost:3000`). The API defaults to `http://localhost:8000`; use the settings button in the sidebar to change its base address. Or set `NEXT_PUBLIC_API_BASE_URL` before building. FastAPI's interactive API documentation is at `http://localhost:8000/docs`.

## Tests

```powershell
python -m pip install -r backend\requirements-dev.txt
$env:PYTHONPATH = "backend"
python -m pytest backend\tests
```

## Configuration and deployment

- `HEARTSHIELD_CORS_ORIGINS` is a comma-separated allowlist. Set it to the exact frontend origin(s) in deployment.
- Set `NEXT_PUBLIC_API_BASE_URL` to the public backend URL in the Vercel frontend project, and configure the matching frontend origin in Render.
- The API is suitable for a private academic deployment. Before public hosting, add authentication, per-user storage isolation, request quotas, and a managed artifact store. Do not expose uploaded datasets or artifacts publicly.
- Vercel: set the project root directory to `frontend`, then configure `NEXT_PUBLIC_API_BASE_URL` and deploy. `frontend/vercel.json` selects the Next.js framework.
- Render: deploy from the repository root using `render.yaml`; set `HEARTSHIELD_CORS_ORIGINS` to the deployed frontend origin.

## Research and interpretation

Target labels are never silently inferred for training. For a non-binary target, choose which observed labels count as positive; all other labels are mapped to negative, and that mapping is recorded with the experiment. The model's binary output is a dataset-label prediction, not a patient's diagnosis. Calibration describes agreement between model probabilities and outcomes in the study data; it does not create clinical certainty.
