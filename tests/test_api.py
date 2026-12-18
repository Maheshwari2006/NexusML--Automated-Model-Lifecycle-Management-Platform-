"""API tests. They need fastapi + httpx (pip install -r requirements-dev.txt)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from backend.api.main import create_app  # noqa: E402
from tests.conftest import ADMIN_KEY, GOOD_RECORD  # noqa: E402

AUTH = {"X-API-Key": ADMIN_KEY}


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def test_root_health_and_docs(client):
    assert client.get("/").status_code == 200
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["active_model"] == "v1"
    assert client.get("/docs").status_code == 200
    assert "/predict" in client.get("/openapi.json").json()["paths"]


def test_predict_valid_and_invalid(client):
    r = client.post("/predict", json=GOOD_RECORD)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("Yes", "No") and 0 <= body["attrition_probability"] <= 1 and body["model_version"] == "v1"
    assert client.post("/predict", json={**GOOD_RECORD, "Age": 3}).status_code == 422
    assert client.post("/predict", json={**GOOD_RECORD, "OverTime": "Maybe"}).status_code == 422
    assert client.post("/predict", json={**GOOD_RECORD, "extra": 1}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={**GOOD_RECORD, "YearsAtCompany": 30}).status_code == 422


def test_versions_and_monitoring(client):
    client.post("/predict", json=GOOD_RECORD)
    v = client.get("/models/versions").json()
    assert v["active"] == "v1" and v["versions"][0]["version"] == "v1"
    s = client.get("/monitoring/summary").json()
    assert s["total_predictions"] == 1
    assert client.get("/monitoring/drift").json()["status"] == "insufficient_data"
    rep = client.post("/monitoring/report")
    assert rep.status_code == 200 and "attachment" in rep.headers["content-disposition"]
    assert rep.json()["activity"]["total_predictions"] == 1


@pytest.mark.parametrize("method,path,body", [
    ("post", "/models/rollback", {}), ("post", "/models/promote", {"version": "v1"}),
    ("post", "/retraining/run", {}), ("post", "/evaluation/run", {}),
    ("post", "/feedback", {"prediction_id": 1, "actual_attrition": "No"}),
])
def test_admin_endpoints_require_the_key(client, method, path, body):
    assert getattr(client, method)(path, json=body).status_code == 401
    assert getattr(client, method)(path, json=body, headers={"X-API-Key": "wrong"}).status_code == 401


def test_admin_endpoints_fail_closed_without_configured_key(settings):
    from dataclasses import replace
    with TestClient(create_app(replace(settings, admin_api_key=None))) as c:
        assert c.post("/retraining/run", json={}, headers=AUTH).status_code == 503


def test_full_lifecycle_over_http(client):
    assert client.get("/evaluation/report").status_code == 404
    assert client.get("/evaluation/approval").json()["history"] == []
    r = client.post("/retraining/run", json={"n_estimators": 60}, headers=AUTH)
    assert r.status_code == 200 and r.json()["candidate_version"] == "v2"
    assert client.get("/retraining/latest").json()["candidate_version"] == "v2"
    ev = client.post("/evaluation/run", json={}, headers=AUTH)
    assert ev.status_code == 200
    decision = ev.json()["decision"]
    assert client.get("/evaluation/report").json()["version"] == "v2"
    assert client.get("/evaluation/approval").json()["history"][0]["decision"] == decision
    p = client.post("/models/promote", json={"version": "v2"}, headers=AUTH)
    if decision == "approved":
        assert p.status_code == 200 and client.get("/health").json()["active_model"] == "v2"
        rb = client.post("/models/rollback", json={"reason": "test"}, headers=AUTH)
        assert rb.status_code == 200 and rb.json()["active"] == "v1"
    else:
        assert p.status_code == 409 and client.get("/health").json()["active_model"] == "v1"


def test_rollback_without_history_is_a_conflict(client):
    assert client.post("/models/rollback", json={}, headers=AUTH).status_code == 409
    assert client.post("/models/rollback", json={"target_version": "bad"}, headers=AUTH).status_code == 422


def test_bad_retraining_parameters_are_rejected(client):
    assert client.post("/retraining/run", json={"n_estimators": 5}, headers=AUTH).status_code == 422
