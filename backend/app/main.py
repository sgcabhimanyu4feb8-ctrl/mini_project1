import os
import glob
import json
import joblib

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.state import workspace
from app.api.routes import ARTIFACT_DIR

app = FastAPI(title="HeartShield API", version="0.1.0",
              description="Academic heart disease ML research service. Not clinically validated.")
origins = os.getenv("HEARTSHIELD_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins if o.strip()], allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(router)


def load_saved_runs():
    """Restore locally persisted model versions and experiment summaries."""
    if not os.path.isdir(ARTIFACT_DIR):
        return
    histories = []
    for path in glob.glob(os.path.join(ARTIFACT_DIR, "*.json")):
        try:
            with open(path, encoding="utf-8") as record:
                histories.append(json.load(record))
        except (OSError, ValueError):
            continue
    histories.sort(key=lambda item:item.get("created_at", ""), reverse=True)
    workspace.experiments = histories
    if histories:
        version = histories[0].get("artifact_version")
        model_path = os.path.join(ARTIFACT_DIR, f"{version}.joblib")
        if version and os.path.isfile(model_path):
            try:
                workspace.model_bundle = joblib.load(model_path)
                workspace.training_status = {"status":"complete", "progress":100, "experiment_id":version,
                                             "message":"Restored a locally saved model version"}
            except Exception:
                workspace.model_bundle = None


load_saved_runs()


@app.get("/")
def root():
    return {"name":"HeartShield API", "docs":"/docs", "disclaimer":"For research and demonstration only; not a clinical system."}
