from fastapi.testclient import TestClient

from app.core.state import workspace
from app.main import app


def test_upload_summary_and_explicit_target_configuration():
    workspace.frame = None
    workspace.target = None
    workspace.positive_labels = None
    workspace.model_bundle = None
    client = TestClient(app)
    response = client.post("/api/dataset/upload", files={"file": ("heart.csv", b"age,target\n54,0\n61,1\n", "text/csv")})
    assert response.status_code == 200
    assert response.json()["rows"] == 2

    configured = client.post("/api/dataset/configure", json={"target":"target", "positive_labels":[1]})
    assert configured.status_code == 200
    assert configured.json()["positive_labels"] == ["1"]
    assert configured.json()["class_distribution"] == {"0":1,"1":1}

    preview = client.get("/api/dataset/preview")
    assert preview.status_code == 200
    assert len(preview.json()["rows"]) == 2
    workspace.frame = None
    workspace.target = None
    workspace.positive_labels = None
    workspace.model_bundle = None
