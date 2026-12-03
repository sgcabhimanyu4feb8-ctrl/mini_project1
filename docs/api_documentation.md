# API reference

FastAPI serves interactive OpenAPI documentation at `/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /api/dataset/upload` | Upload and inspect a CSV (`file` form field). |
| `GET /api/dataset/summary` | Current dataset dimensions, types, missingness, duplicates, outliers and target mapping. |
| `GET /api/dataset/preview?limit=20` | Return a bounded dataset preview. |
| `GET /api/dataset/values?column=target` | Return observed labels and counts for explicit target mapping. |
| `POST /api/dataset/configure` | Save target and positive label(s). |
| `POST /api/model/train` | Start training (`test_size`, `random_state`); responds `202`. |
| `GET /api/model/status` | Poll training state. |
| `GET /api/model/schema` | Read fitted inference feature schema. |
| `GET /api/model/metrics` | Held-out metrics, cross-validation summary and calibration status. |
| `GET /api/model/comparison` | Model comparison payload. |
| `POST /api/predict` | Predict one or more records (maximum 100 per request). |
| `POST /api/predict/batch` | Upload an inference CSV and return predictions plus results CSV. |
| `GET /api/explain/global` | Held-out permutation importance. |
| `POST /api/explain/individual` | Prediction and best-effort local SHAP explanation. |
| `GET /api/experiments` | In-memory experiment list restored from local artifact summaries on startup. |
| `GET /api/predictions/recent` | Recent prediction summaries for the active API session (input values are not included). |
| `GET /api/health` | Service and active workspace status. |

Error responses use appropriate 4xx statuses for invalid requests, missing prerequisites, and incompatible schemas. Prediction responses include a research disclaimer. Batch inference does not require a target column; extra columns are reported and ignored, while missing required feature columns return `422`.
