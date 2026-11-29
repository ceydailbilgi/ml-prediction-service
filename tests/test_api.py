import copy
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import CustomerFeatures  # noqa: E402
from train import build_pipeline, load_data  # noqa: E402

VALID = CustomerFeatures.model_config["json_schema_extra"]["examples"][0]


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    # Train a small model once so the tests do not depend on a pre-built model file.
    X, y = load_data(str(Path(__file__).resolve().parent.parent / "telco.csv"))
    model = build_pipeline(n_estimators=20).fit(X, y)
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(model, path)

    import os
    os.environ["MODEL_PATH"] = str(path)
    from app import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["risk_level"] in ("low", "medium", "high")


def test_unknown_category_rejected(client):
    bad = copy.deepcopy(VALID)
    bad["contract"] = "Lifetime"
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field_rejected(client):
    bad = copy.deepcopy(VALID)
    del bad["tenure_in_months"]
    assert client.post("/predict", json=bad).status_code == 422


def test_out_of_range_rejected(client):
    bad = copy.deepcopy(VALID)
    bad["age"] = 5
    assert client.post("/predict", json=bad).status_code == 422
