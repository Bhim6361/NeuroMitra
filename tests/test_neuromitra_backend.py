"""Comprehensive backend, preprocessing, ML inference, and Supabase CRUD tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.prediction import inspect_model_bundle, predict_from_signal_matrix
from backend.signal_quality import assess_signal_quality
from backend.supabase_client import SupabaseRepository, get_repository
from ml.preprocessing import (
    EEGValidationError,
    FEATURE_NAMES,
    extract_features,
    parse_eeg_csv_bytes,
    preprocess_eeg_dataframe,
)


# ---------------------------------------------------------------------------
# In-memory fake Supabase client for isolated DB & Storage testing
# ---------------------------------------------------------------------------
@dataclass
class _FakeResult:
    data: list[dict[str, Any]]


class _FakeTableQuery:
    def __init__(self, tables: dict[str, list[dict[str, Any]]], name: str) -> None:
        self._tables = tables
        self._name = name
        self._op = "select"
        self._payload: Any = None
        self._filters: list[tuple[str, Any]] = []
        self._order_col: str | None = None
        self._order_desc: bool = False
        self._limit: int | None = None
        self._range: tuple[int, int] | None = None

    def select(self, *_cols: str) -> "_FakeTableQuery":
        self._op = "select"
        return self

    def insert(self, record: dict[str, Any]) -> "_FakeTableQuery":
        self._op = "insert"
        self._payload = dict(record)
        return self

    def update(self, updates: dict[str, Any]) -> "_FakeTableQuery":
        self._op = "update"
        self._payload = dict(updates)
        return self

    def delete(self) -> "_FakeTableQuery":
        self._op = "delete"
        return self

    def eq(self, col: str, value: Any) -> "_FakeTableQuery":
        self._filters.append((col, value))
        return self

    def order(self, col: str, desc: bool = False) -> "_FakeTableQuery":
        self._order_col = col
        self._order_desc = desc
        return self

    def limit(self, count: int) -> "_FakeTableQuery":
        self._limit = count
        return self

    def range(self, start: int, end: int) -> "_FakeTableQuery":
        self._range = (start, end)
        return self

    def _matches(self, row: dict[str, Any]) -> bool:
        return all(row.get(col) == val for col, val in self._filters)

    def execute(self) -> _FakeResult:
        rows = self._tables.setdefault(self._name, [])
        if self._op == "insert":
            rows.append(self._payload)
            return _FakeResult(data=[dict(self._payload)])

        if self._op == "update":
            updated: list[dict[str, Any]] = []
            for row in rows:
                if self._matches(row):
                    row.update(self._payload)
                    updated.append(dict(row))
            return _FakeResult(data=updated)

        if self._op == "delete":
            kept: list[dict[str, Any]] = []
            deleted: list[dict[str, Any]] = []
            for row in rows:
                if self._matches(row):
                    deleted.append(dict(row))
                else:
                    kept.append(row)
            self._tables[self._name] = kept
            return _FakeResult(data=deleted)

        matched = [dict(r) for r in rows if self._matches(r)]
        if self._order_col:
            matched.sort(key=lambda r: str(r.get(self._order_col, "")), reverse=self._order_desc)
        if self._range is not None:
            s, e = self._range
            matched = matched[s : e + 1]
        if self._limit is not None:
            matched = matched[: self._limit]
        return _FakeResult(data=matched)


class _FakeStorageBucket:
    def __init__(self, buckets: dict[str, dict[str, bytes]], name: str) -> None:
        self._buckets = buckets
        self._name = name

    def upload(self, *, path: str, file: bytes, file_options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._buckets.setdefault(self._name, {})[path] = bytes(file)
        return {"Key": path}

    def download(self, path: str) -> bytes:
        return self._buckets.get(self._name, {})[path]

    def remove(self, paths: list[str]) -> list[dict[str, Any]]:
        bucket_files = self._buckets.setdefault(self._name, {})
        removed: list[dict[str, Any]] = []
        for p in paths:
            if p in bucket_files:
                del bucket_files[p]
                removed.append({"name": p})
        return removed


class _FakeStorage:
    def __init__(self, buckets: dict[str, dict[str, bytes]]) -> None:
        self._buckets = buckets

    def from_(self, bucket: str) -> _FakeStorageBucket:
        return _FakeStorageBucket(self._buckets, bucket)


class FakeSupabaseClient:
    def __init__(self) -> None:
        self.tables: dict[str, list[dict[str, Any]]] = {
            "eeg_sessions": [],
            "prediction_history": [],
            "caregiver_alerts": [],
            "model_performance_metrics": [],
        }
        self.buckets: dict[str, dict[str, bytes]] = {}
        self.storage = _FakeStorage(self.buckets)

    def table(self, name: str) -> _FakeTableQuery:
        return _FakeTableQuery(self.tables, name)


class _DummyThresholdModel:
    """Deterministic stub model supporting predict_proba for unit tests."""

    classes_ = np.array([0, 1])

    def __init__(self, seizure_prob: float) -> None:
        self._prob = float(seizure_prob)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([1 if self._prob >= 0.5 else 0] * len(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self._prob
        return np.tile(np.array([[1.0 - p, p]]), (len(X), 1))


@pytest.fixture()
def fake_repo() -> SupabaseRepository:
    return SupabaseRepository(client=FakeSupabaseClient())


@pytest.fixture()
def api_client(fake_repo: SupabaseRepository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # Ensure default tests run with missing model unless overridden
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_seizure_model.pkl"))
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(tmp_path / "missing_forecast_model.pkl"))
    app.dependency_overrides[get_repository] = lambda: fake_repo
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Signal quality & preprocessing tests
# ---------------------------------------------------------------------------
def test_signal_quality_consistent_keys() -> None:
    empty_res = assess_signal_quality([], sampling_rate=256)
    assert empty_res["quality"] == "UNCERTAIN"
    assert empty_res["is_valid"] is False

    flat_res = assess_signal_quality(np.ones(512), sampling_rate=256)
    assert flat_res["quality"] == "UNCERTAIN"
    assert flat_res["is_valid"] is False
    assert "Flat or constant signal" in flat_res["issues"]

    valid_wave = np.sin(np.linspace(0, 10 * np.pi, 512))
    ok_res = assess_signal_quality(valid_wave, sampling_rate=256)
    assert ok_res["quality"] == "VALID_FOR_FURTHER_CHECK"
    assert ok_res["is_valid"] is True


def test_preprocessing_preserves_missing_sfreq_and_handles_nan_inf() -> None:
    raw = Path("test_data/sample_eeg_missing_inf.csv").read_bytes()
    df, meta = parse_eeg_csv_bytes(raw, filename="sample_eeg_missing_inf.csv")
    assert meta["raw_row_count"] == 640

    pre = preprocess_eeg_dataframe(df, sampling_frequency=None, missing_strategy="interpolate")
    assert pre.sampling_frequency is None
    assert pre.duration_seconds is None
    assert pre.channel_names == ["Fp1", "C3"]
    assert pre.sample_count == 640
    assert pre.cleaning_stats["raw_nan_count"] >= 1
    assert pre.cleaning_stats["infinite_values_replaced"] >= 2
    assert np.all(np.isfinite(pre.signal_matrix))


def test_preprocessing_rejects_invalid_csv_inputs() -> None:
    with pytest.raises(EEGValidationError):
        parse_eeg_csv_bytes(b"hello", filename="not_a_csv.txt")

    with pytest.raises(EEGValidationError):
        parse_eeg_csv_bytes(b"", filename="empty.csv")

    with pytest.raises(EEGValidationError):
        parse_eeg_csv_bytes(b"\x00\x01\x02", filename="binary.csv")

    raw = Path("test_data/invalid_non_numeric.csv").read_bytes()
    df, _ = parse_eeg_csv_bytes(raw, filename="invalid_non_numeric.csv")
    with pytest.raises(EEGValidationError):
        preprocess_eeg_dataframe(df)


def test_extract_features_matches_train_all_shape() -> None:
    segment = np.sin(np.linspace(0, 8 * np.pi, 512)).reshape(1, 512)
    feats = extract_features(segment, sfreq=128.0)
    assert len(feats) == len(FEATURE_NAMES) == 9
    assert all(np.isfinite(feats))


# ---------------------------------------------------------------------------
# Missing-model & thresholded ML inference tests
# ---------------------------------------------------------------------------
def test_missing_model_behavior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nope.pkl"))
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(tmp_path / "nope_fc.pkl"))

    bundle, status_info = inspect_model_bundle()
    assert bundle is None
    assert status_info["prediction_available"] is False
    assert status_info["status"] == "not_configured"
    assert status_info["forecasting_available"] is False
    assert status_info["forecasting_status"] == "not_configured"

    sig = np.sin(np.linspace(0, 16 * np.pi, 1024)).reshape(1, 1024)
    res = predict_from_signal_matrix(sig, sampling_frequency=128.0)
    assert res["prediction_available"] is False
    assert res["status"] == "not_configured"
    assert res["prediction_label"] is None
    assert res["confidence"] is None


@pytest.mark.parametrize(
    ("prob", "expected_label"),
    [
        (0.12, "NORMAL"),
        (0.50, "UNCERTAIN"),
        (0.88, "SEIZURE ALERT"),
    ],
)
def test_trained_bundle_thresholds(
    tmp_path: Path,
    prob: float,
    expected_label: str,
) -> None:
    bundle_path = tmp_path / "test_model.pkl"
    joblib.dump(
        {
            "model": _DummyThresholdModel(prob),
            "window_seconds": 4,
            "feature_names": list(FEATURE_NAMES),
            "sampling_frequency": 128,
        },
        bundle_path,
    )
    sig = np.sin(np.linspace(0, 24 * np.pi, 1024)).reshape(1, 1024)
    res = predict_from_signal_matrix(
        sig,
        sampling_frequency=128.0,
        signal_quality={"is_valid": True, "issues": []},
        model_path=bundle_path,
    )
    assert res["prediction_available"] is True
    assert res["prediction_label"] == expected_label
    assert res["window_count"] >= 1


def test_signal_quality_failure_forces_uncertain(tmp_path: Path) -> None:
    bundle_path = tmp_path / "test_model.pkl"
    joblib.dump(
        {
            "model": _DummyThresholdModel(0.95),
            "window_seconds": 4,
            "feature_names": list(FEATURE_NAMES),
            "sampling_frequency": 128,
        },
        bundle_path,
    )
    sig = np.zeros((1, 1024))
    res = predict_from_signal_matrix(
        sig,
        sampling_frequency=128.0,
        signal_quality={"is_valid": False, "issues": ["Flat or constant signal"]},
        model_path=bundle_path,
    )
    assert res["prediction_available"] is True
    assert res["prediction_label"] == "UNCERTAIN"
    assert res["signal_quality_ok"] is False


# ---------------------------------------------------------------------------
# FastAPI endpoint & Supabase CRUD integration tests
# ---------------------------------------------------------------------------
def test_health_and_model_status_endpoints(api_client: TestClient) -> None:
    h = api_client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "ok"
    assert h_json["database"]["status"] == "connected"
    assert h_json["model"]["prediction_available"] is False
    assert h_json["model"]["status"] == "not_configured"

    ms = api_client.get("/model-status")
    assert ms.status_code == 200
    ms_json = ms.json()
    assert ms_json["prediction_available"] is False
    assert ms_json["status"] == "not_configured"
    assert ms_json["forecasting_available"] is False


def test_upload_sessions_and_missing_model_predict_flow(api_client: TestClient) -> None:
    csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
    up = api_client.post(
        "/upload-eeg",
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"sampling_frequency": "128", "time_column": "time_sec"},
    )
    assert up.status_code == 201
    up_json = up.json()
    assert up_json["file_name"] == "sample_eeg_valid.csv"
    assert up_json["sample_count"] == 1280
    assert up_json["channel_names"] == ["Fp1", "C3"]
    assert up_json["upload_status"] == "uploaded"
    session_id = up_json["session_id"]

    sess_list = api_client.get("/sessions/")
    assert sess_list.status_code == 200
    assert sess_list.json()["count"] == 1
    assert sess_list.json()["sessions"][0]["id"] == session_id

    sess_detail = api_client.get(f"/sessions/{session_id}")
    assert sess_detail.status_code == 200
    assert sess_detail.json()["session"]["id"] == session_id

    pred = api_client.post("/predict", json={"session_id": session_id})
    assert pred.status_code == 200
    pred_json = pred.json()
    assert pred_json["prediction_available"] is False
    assert pred_json["status"] == "not_configured"
    assert pred_json["alert_created"] is False


def test_upload_validation_errors(api_client: TestClient) -> None:
    bad_ext = api_client.post(
        "/upload-eeg",
        files={"file": ("notes.txt", b"a,b\n1,2\n", "text/plain")},
    )
    assert bad_ext.status_code == 400

    empty_csv = api_client.post(
        "/upload-eeg",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_csv.status_code == 400


def test_seizure_prediction_creates_alert_and_alert_routes_enforce_seizure_only(
    api_client: TestClient,
    fake_repo: SupabaseRepository,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bundle_path = tmp_path / "seizure_model.pkl"
    joblib.dump(
        {
            "model": _DummyThresholdModel(0.92),
            "window_seconds": 4,
            "feature_names": list(FEATURE_NAMES),
            "sampling_frequency": 128,
        },
        bundle_path,
    )
    monkeypatch.setenv("MODEL_PATH", str(bundle_path))

    csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
    up = api_client.post(
        "/upload-eeg",
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"sampling_frequency": "128", "time_column": "time_sec"},
    )
    session_id = up.json()["session_id"]

    pred = api_client.post("/predict", json={"session_id": session_id})
    assert pred.status_code == 200
    pjson = pred.json()
    assert pjson["prediction_available"] is True
    assert pjson["prediction_label"] == "SEIZURE ALERT"
    assert pjson["alert_created"] is True
    alert_id = pjson["alert_id"]
    assert alert_id is not None

    alerts = api_client.get("/alerts/")
    assert alerts.status_code == 200
    assert alerts.json()["count"] == 1
    assert alerts.json()["alerts"][0]["prediction_id"] == pjson["prediction_id"]
    assert alerts.json()["alerts"][0]["is_demo"] is False

    # Updating alert status works
    patch_resp = api_client.patch(f"/alerts/{alert_id}", json={"alert_status": "Acknowledged"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["alert"]["alert_status"] == "Acknowledged"

    # Creating an alert for a NORMAL prediction must be rejected with 400
    normal_pred = fake_repo.create_prediction_record(
        {"session_id": session_id, "prediction_label": "NORMAL", "signal_quality_ok": True}
    )
    bad_alert = api_client.post("/alerts/", json={"prediction_id": normal_pred["id"]})
    assert bad_alert.status_code == 400
    assert "SEIZURE ALERT" in bad_alert.json()["detail"]

    # Duplicate alert for the same SEIZURE ALERT prediction must be rejected with 409
    dup_alert = api_client.post(
        "/alerts/",
        json={"prediction_id": pjson["prediction_id"], "is_demo": False},
    )
    assert dup_alert.status_code == 409

    # Prediction history endpoints return stored metadata (model_version, prediction_timestamp, signal_quality)
    preds_list = api_client.get("/predictions/", params={"session_id": session_id})
    assert preds_list.status_code == 200
    assert preds_list.json()["count"] == 2
    seizure_hist = api_client.get(f"/predictions/{pjson['prediction_id']}")
    assert seizure_hist.status_code == 200
    rec = seizure_hist.json()["prediction"]
    assert rec["model_version"]
    assert rec["prediction_timestamp"]
    assert rec["signal_quality"] == "VALID_FOR_FURTHER_CHECK"
    assert api_client.get("/predictions/missing-id").status_code == 404

    # Creating an explicit alert when create_alert_on_seizure=False succeeds once with date & time
    pred2 = api_client.post(
        "/predict",
        json={"session_id": session_id, "create_alert_on_seizure": False},
    )
    assert pred2.status_code == 200
    p2_id = pred2.json()["prediction_id"]
    seizure_alert = api_client.post(
        "/alerts/",
        json={"prediction_id": p2_id, "is_demo": False},
    )
    assert seizure_alert.status_code == 201
    assert seizure_alert.json()["external_notification_sent"] is False
    assert seizure_alert.json()["alert"]["alert_date"]
    assert seizure_alert.json()["alert"]["alert_time"]


def test_api_authentication_enforcement(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND_API_KEY", "test-secret-token")
    assert api_client.get("/health").status_code == 200
    assert api_client.get("/sessions/").status_code == 401
    assert api_client.get("/predictions/").status_code == 401
    assert api_client.get("/alerts/", headers={"X-API-Key": "wrong"}).status_code == 401
    assert api_client.get("/sessions/", headers={"X-API-Key": "test-secret-token"}).status_code == 200
    assert (
        api_client.get("/alerts/", headers={"Authorization": "Bearer test-secret-token"}).status_code == 200
    )

    monkeypatch.delenv("BACKEND_API_KEY")
    monkeypatch.setenv("REQUIRE_API_AUTH", "true")
    assert api_client.get("/sessions/").status_code == 503


def test_upload_rolls_back_storage_when_db_insert_fails(
    api_client: TestClient,
    fake_repo: SupabaseRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.supabase_client import SupabaseOperationError

    def _fail_insert(_session_data: dict[str, Any]) -> dict[str, Any]:
        raise SupabaseOperationError("Simulated DB insert failure")

    monkeypatch.setattr(fake_repo, "create_eeg_session", _fail_insert)

    csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
    resp = api_client.post(
        "/upload-eeg",
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"sampling_frequency": "128", "time_column": "time_sec"},
    )
    assert resp.status_code == 502
    bucket_contents = fake_repo.client.buckets.get("eeg-uploads", {})
    assert bucket_contents == {}


def test_delete_session_removes_storage_file_and_handles_missing_or_error(
    api_client: TestClient,
    fake_repo: SupabaseRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
    up = api_client.post(
        "/upload-eeg",
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"sampling_frequency": "128", "time_column": "time_sec"},
    )
    assert up.status_code == 201
    session_id = up.json()["session_id"]
    storage_path = up.json()["storage_path"]
    assert storage_path in fake_repo.client.buckets.get("eeg-uploads", {})

    # Deleting session removes both DB row and Storage file
    del_resp = api_client.delete(f"/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert storage_path not in fake_repo.client.buckets.get("eeg-uploads", {})
    assert api_client.get(f"/sessions/{session_id}").status_code == 404

    # Deleting a session whose storage file is already missing or errors still succeeds cleanly
    up2 = api_client.post(
        "/upload-eeg",
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"sampling_frequency": "128", "time_column": "time_sec"},
    )
    sid2 = up2.json()["session_id"]
    sp2 = up2.json()["storage_path"]
    del fake_repo.client.buckets["eeg-uploads"][sp2]
    assert api_client.delete(f"/sessions/{sid2}").status_code == 200

    up3 = api_client.post(
        "/upload-eeg",
        files={"file": ("sample_eeg_valid.csv", csv_bytes, "text/csv")},
        data={"sampling_frequency": "128", "time_column": "time_sec"},
    )
    sid3 = up3.json()["session_id"]

    def _boom(*_args, **_kwargs):
        raise RuntimeError("Simulated storage deletion failure")

    monkeypatch.setattr(fake_repo.client.storage.from_("eeg-uploads"), "remove", _boom)
    assert api_client.delete(f"/sessions/{sid3}").status_code == 200
