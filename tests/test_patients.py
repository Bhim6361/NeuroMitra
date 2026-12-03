"""Tests for NeuroMitra Patient Management, FK linking, and patient-level authorization."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.supabase_client import SupabaseRepository, get_repository
from ml.forecast_features import FORECAST_FEATURE_NAMES
from ml.forecast_preprocessing import ForecastPreprocessingConfig
from ml.preprocessing import FEATURE_NAMES
from tests.test_neuromitra_backend import FakeSupabaseClient, _DummyThresholdModel


class _DummyProbModel:
    classes_ = np.array([0, 1])

    def __init__(self, prob: float) -> None:
        self._prob = float(prob)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([1 if self._prob >= 0.5 else 0] * len(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile(np.array([[1.0 - self._prob, self._prob]]), (len(X), 1))


@pytest.fixture()
def patient_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_client = FakeSupabaseClient()
    fake_client.tables["patients"] = []
    fake_client.tables["seizure_forecasts"] = []
    fake_repo = SupabaseRepository(client=fake_client)

    det_bundle = tmp_path / "seizure_model.pkl"
    joblib.dump(
        {
            "model": _DummyThresholdModel(0.91),
            "window_seconds": 4,
            "feature_names": list(FEATURE_NAMES),
            "sampling_frequency": 128,
        },
        det_bundle,
    )
    fc_bundle = tmp_path / "seizure_forecasting_model.pkl"
    joblib.dump(
        {
            "model": _DummyProbModel(0.86),
            "model_type": "DummyForecast",
            "version": "forecast-test-v1",
            "feature_names": list(FORECAST_FEATURE_NAMES),
            "sampling_frequency": 128.0,
            "window_duration": 30.0,
            "window_step": 15.0,
            "forecast_horizon": 120,
            "threshold": 0.50,
            "uncertain_margin": 0.10,
            "preprocessing_config": ForecastPreprocessingConfig().to_dict(),
        },
        fc_bundle,
    )
    monkeypatch.setenv("MODEL_PATH", str(det_bundle))
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(fc_bundle))
    monkeypatch.setenv("BACKEND_API_KEY", "clinician-api-key")

    app.dependency_overrides[get_repository] = lambda: fake_repo
    try:
        with TestClient(app) as client:
            yield client, fake_repo
    finally:
        app.dependency_overrides.clear()


def test_patient_crud_and_full_fk_clinical_chain(patient_api_client) -> None:
    client, _repo = patient_api_client
    headers = {"X-API-Key": "clinician-api-key", "X-User-Id": "doc-1", "X-User-Role": "clinician"}

    # 1. Create patient
    create_resp = client.post(
        "/patients/",
        headers=headers,
        json={
            "patient_code": "PT-101",
            "full_name": "Aarav Sharma",
            "age": 28,
            "gender": "Male",
            "contact_number": "+91-9000000001",
            "medical_history": "Focal epilepsy",
            "seizure_history": "2 episodes last month",
            "caregiver_name": "Meera Sharma",
            "caregiver_contact": "+91-9000000002",
        },
    )
    assert create_resp.status_code == 201
    patient = create_resp.json()["patient"]
    pid = patient["id"]
    assert patient["patient_code"] == "PT-101"
    assert patient["owner_user_id"] == "doc-1"

    # Duplicate patient_code is rejected with 409
    dup_resp = client.post(
        "/patients/",
        headers=headers,
        json={"patient_code": "PT-101", "full_name": "Other Name"},
    )
    assert dup_resp.status_code == 409

    # 2. Upload EEG linked to patient_id
    csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
    up = client.post(
        "/upload-eeg",
        headers=headers,
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"patient_id": pid, "sampling_frequency": "128", "time_column": "time_sec"},
    )
    assert up.status_code == 201
    assert up.json()["patient_id"] == pid
    sid = up.json()["session_id"]

    # 3. Run seizure detection on linked session -> links prediction & alert to patient_id
    pred = client.post("/predict", headers=headers, json={"session_id": sid})
    assert pred.status_code == 200
    assert pred.json()["prediction_label"] == "SEIZURE ALERT"
    assert pred.json()["alert_created"] is True

    # 4. Run 2-hour forecasting linked to patient_id
    fc = client.post("/forecast/predict", headers=headers, json={"patient_id": pid, "signal": [0.1] * (128 * 35), "sampling_frequency": 128.0})
    # Note: constant signal triggers UNCERTAIN, still persisted to seizure_forecasts with patient_id
    assert fc.status_code == 200
    assert fc.json()["forecast_id"] is not None

    # 5. GET /patients/{id} returns profile + all 4 linked histories
    detail = client.get(f"/patients/{pid}", headers=headers)
    assert detail.status_code == 200
    djson = detail.json()
    assert djson["patient"]["id"] == pid
    assert len(djson["eeg_sessions"]) == 1
    assert len(djson["prediction_history"]) == 1
    assert len(djson["seizure_forecasts"]) == 1
    assert len(djson["caregiver_alerts"]) == 1
    assert djson["caregiver_alerts"][0]["patient_id"] == pid

    # 6. Update & Delete patient
    upd = client.put(f"/patients/{pid}", headers=headers, json={"age": 29, "caregiver_name": "Rohan Sharma"})
    assert upd.status_code == 200
    assert upd.json()["patient"]["age"] == 29

    del_resp = client.delete(f"/patients/{pid}", headers=headers)
    assert del_resp.status_code == 200
    assert client.get(f"/patients/{pid}", headers=headers).status_code == 404


def test_patient_level_authorization_blocks_cross_user_access(patient_api_client) -> None:
    client, _repo = patient_api_client
    headers_a = {"X-API-Key": "clinician-api-key", "X-User-Id": "user-a", "X-User-Role": "clinician"}
    headers_b = {"X-API-Key": "clinician-api-key", "X-User-Id": "user-b", "X-User-Role": "clinician"}
    headers_patient_b = {"X-API-Key": "clinician-api-key", "X-User-Id": "user-b", "X-User-Role": "patient"}

    # Unauthenticated request is rejected with 401
    assert client.get("/patients/").status_code == 401

    # User A registers Patient A and uploads a session + triggers prediction & alert
    pa = client.post(
        "/patients/",
        headers=headers_a,
        json={"patient_code": "PT-A", "full_name": "Patient Alpha"},
    ).json()["patient"]
    pid_a = pa["id"]

    csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
    sid_a = client.post(
        "/upload-eeg",
        headers=headers_a,
        files={"file": ("alpha.csv", csv_bytes, "text/csv")},
        data={"patient_id": pid_a, "sampling_frequency": "128", "time_column": "time_sec"},
    ).json()["session_id"]

    pred_a = client.post("/predict", headers=headers_a, json={"session_id": sid_a}).json()
    pred_id_a = pred_a["prediction_id"]
    alert_id_a = pred_a["alert_id"]

    # User B registers Patient B
    pb = client.post(
        "/patients/",
        headers=headers_b,
        json={"patient_code": "PT-B", "full_name": "Patient Beta"},
    ).json()["patient"]

    # User B listing patients sees ONLY Patient B
    list_b = client.get("/patients/", headers=headers_b).json()
    assert [p["id"] for p in list_b["patients"]] == [pb["id"]]

    # User B / Patient B CANNOT access Patient A's profile, update, delete, upload, sessions, predictions, forecasts, or alerts
    assert client.get(f"/patients/{pid_a}", headers=headers_b).status_code == 403
    assert client.put(f"/patients/{pid_a}", headers=headers_b, json={"full_name": "Hacked"}).status_code == 403
    assert client.delete(f"/patients/{pid_a}", headers=headers_b).status_code == 403
    assert (
        client.post(
            "/upload-eeg",
            headers=headers_b,
            files={"file": ("hack.csv", csv_bytes, "text/csv")},
            data={"patient_id": pid_a, "sampling_frequency": "128", "time_column": "time_sec"},
        ).status_code
        == 403
    )
    assert client.get(f"/sessions/{sid_a}", headers=headers_b).status_code == 403
    assert client.delete(f"/sessions/{sid_a}", headers=headers_b).status_code == 403
    assert client.post("/predict", headers=headers_b, json={"session_id": sid_a}).status_code == 403
    assert client.get(f"/predictions/{pred_id_a}", headers=headers_b).status_code == 403
    assert client.patch(f"/alerts/{alert_id_a}", headers=headers_b, json={"alert_status": "Resolved"}).status_code == 403
    assert client.get("/forecast/history", headers=headers_b, params={"patient_id": pid_a}).status_code == 403
    assert client.get("/sessions/", headers=headers_patient_b).json()["count"] == 0
    assert client.get("/alerts/", headers=headers_patient_b).json()["count"] == 0
