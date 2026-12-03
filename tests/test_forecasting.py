"""Unit and integration tests for NeuroMitra 2-hour-ahead seizure forecasting."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.supabase_client import SupabaseRepository, get_repository
from ml.forecast_features import (
    FORECAST_FEATURE_NAMES,
    extract_forecast_feature_matrix,
    extract_forecast_features_from_window,
)
from ml.forecast_inference import (
    get_forecast_model_status,
    run_forecast_from_csv_bytes,
    run_forecast_from_signal_matrix,
)
from ml.forecast_labels import (
    LABEL_INTERICTAL,
    LABEL_PREICTAL,
    ForecastLabelConfig,
    SeizureEvent,
    label_forecast_window,
    merge_overlapping_seizures,
)
from ml.forecast_preprocessing import (
    ForecastPreprocessingConfig,
    load_edf_recording,
    preprocess_for_forecasting,
)
from ml.preprocessing import EEGValidationError
from ml.train_forecasting import (
    build_chbmit_forecasting_dataset,
    train_and_evaluate_forecasting_models,
)
from tests.test_neuromitra_backend import FakeSupabaseClient


class _DummyForecastModel:
    classes_ = np.array([0, 1])

    def __init__(self, prob: float) -> None:
        self._prob = float(prob)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([1 if self._prob >= 0.5 else 0] * len(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self._prob
        return np.tile(np.array([[1.0 - p, p]]), (len(X), 1))


# ---------------------------------------------------------------------------
# Dataset & label generation (leak-free 120-minute horizon)
# ---------------------------------------------------------------------------
def test_missing_dataset_and_missing_edf_raise_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="CHB-MIT"):
        build_chbmit_forecasting_dataset(tmp_path / "does_not_exist")

    with pytest.raises(FileNotFoundError):
        load_edf_recording(tmp_path / "missing.edf")


def test_forecast_label_generation_and_leakage_prevention() -> None:
    cfg = ForecastLabelConfig(
        horizon_minutes=120.0,
        sph_minutes=5.0,
        postictal_minutes=30.0,
        interictal_margin_minutes=240.0,
    )
    # Seizure at t=20000s..20060s
    sz = [SeizureEvent(start_sec=20000.0, end_sec=20060.0, patient_id="chb01")]

    # Window ending 60 min before onset -> inside (5m, 125m] preictal horizon -> PREICTAL (1)
    assert label_forecast_window(16370.0, 16400.0, sz, cfg) == LABEL_PREICTAL

    # Window ending 2 min before onset (inside SPH) -> EXCLUDED (None), no leakage
    assert label_forecast_window(19850.0, 19880.0, sz, cfg) is None

    # Window overlapping ictal event -> EXCLUDED (None)
    assert label_forecast_window(19990.0, 20020.0, sz, cfg) is None

    # Window inside postictal 30-min exclusion -> EXCLUDED (None)
    assert label_forecast_window(20100.0, 20130.0, sz, cfg) is None

    # Window far before seizure (>240 min before onset) -> INTERICTAL (0)
    assert label_forecast_window(1000.0, 1030.0, sz, cfg) == LABEL_INTERICTAL


def test_merge_overlapping_seizures() -> None:
    merged = merge_overlapping_seizures(
        [
            SeizureEvent(start_sec=100.0, end_sec=150.0),
            SeizureEvent(start_sec=140.0, end_sec=200.0),
            SeizureEvent(start_sec=500.0, end_sec=530.0),
        ]
    )
    assert len(merged) == 2
    assert (merged[0].start_sec, merged[0].end_sec) == (100.0, 200.0)


# ---------------------------------------------------------------------------
# Preprocessing & feature extraction
# ---------------------------------------------------------------------------
def test_forecast_preprocessing_and_feature_extraction() -> None:
    rng = np.random.default_rng(7)
    sfreq = 128.0
    t = np.arange(int(sfreq * 45)) / sfreq
    sig = np.vstack(
        [
            20.0 * np.sin(2 * np.pi * 10.0 * t) + rng.normal(0, 1.0, len(t)),
            15.0 * np.cos(2 * np.pi * 6.0 * t) + rng.normal(0, 1.0, len(t)),
        ]
    )
    cfg = ForecastPreprocessingConfig(window_seconds=30.0, step_seconds=15.0)
    prep = preprocess_for_forecasting(
        sig,
        sampling_frequency=sfreq,
        channel_names=["Fp1", "C3"],
        config=cfg,
    )
    assert len(prep["windows"]) == 2
    assert prep["signal_quality"]["is_valid"] is True

    feats = extract_forecast_features_from_window(prep["windows"][0], prep["sampling_frequency"])
    assert len(feats) == len(FORECAST_FEATURE_NAMES) == 18
    assert all(np.isfinite(feats))

    X = extract_forecast_feature_matrix(prep["windows"], prep["sampling_frequency"])
    assert X.shape == (2, 18)

    with pytest.raises(EEGValidationError):
        preprocess_for_forecasting(sig, sampling_frequency=None, channel_names=["Fp1", "C3"])


# ---------------------------------------------------------------------------
# Patient-wise training & model inference
# ---------------------------------------------------------------------------
def test_patient_wise_training_pipeline_on_temp_arrays(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # 4 distinct patients so patient-wise train/val/test split has zero overlap
    X_list, y_list, g_list = [], [], []
    for p_idx in range(4):
        n_per_class = 15
        X_neg = rng.normal(0.0, 1.0, size=(n_per_class, len(FORECAST_FEATURE_NAMES)))
        X_pos = rng.normal(1.5, 1.0, size=(n_per_class, len(FORECAST_FEATURE_NAMES)))
        X_list.extend([X_neg, X_pos])
        y_list.extend([np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)])
        g_list.extend([f"p{p_idx}"] * (2 * n_per_class))

    X = np.vstack(X_list).astype(np.float32)
    y = np.concatenate(y_list)
    groups = np.asarray(g_list)

    out_path = tmp_path / "forecast_model.pkl"
    res = train_and_evaluate_forecasting_models(X, y, groups, output_path=out_path)
    assert Path(res["model_path"]).is_file()
    bundle = res["bundle"]
    assert bundle["forecast_horizon"] == 120
    assert bundle["feature_names"] == list(FORECAST_FEATURE_NAMES)
    assert "roc_auc" in bundle["test_metrics"]
    assert "false_alarms_per_hour" in bundle["test_metrics"]


def test_missing_forecast_model_and_loaded_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_path = tmp_path / "missing_forecast.pkl"
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(missing_path))

    status = get_forecast_model_status()
    assert status == {
        "forecast_available": False,
        "status": "model_not_trained",
        "message": "A validated forecasting model is not available.",
        "model_path": str(missing_path),
        "forecast_horizon_minutes": 120,
    }

    sig = np.sin(np.linspace(0, 20 * np.pi, 128 * 35)).reshape(1, -1)
    res_missing = run_forecast_from_signal_matrix(sig, sampling_frequency=128.0, channel_names=["Fp1"])
    assert res_missing["forecast_available"] is False
    assert res_missing["forecast_status"] == "MODEL_UNAVAILABLE"

    # Save a temporary test bundle to verify ELEVATED_RISK / LOWER_RISK / UNCERTAIN
    bundle_path = tmp_path / "seizure_forecasting_model.pkl"
    joblib.dump(
        {
            "model": _DummyForecastModel(0.85),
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
        bundle_path,
    )
    res_ok = run_forecast_from_signal_matrix(
        sig,
        sampling_frequency=128.0,
        channel_names=["Fp1"],
        model_path=bundle_path,
    )
    assert res_ok["forecast_available"] is True
    assert res_ok["forecast_status"] == "ELEVATED_RISK"
    assert res_ok["forecast_horizon_minutes"] == 120
    assert res_ok["model_score"] == 0.85

    # Flat signal triggers UNCERTAIN
    flat_sig = np.zeros((1, 128 * 35))
    res_flat = run_forecast_from_signal_matrix(
        flat_sig,
        sampling_frequency=128.0,
        channel_names=["Fp1"],
        model_path=bundle_path,
    )
    assert res_flat["forecast_status"] == "UNCERTAIN"


# ---------------------------------------------------------------------------
# FastAPI /forecast/* endpoints & Supabase integration
# ---------------------------------------------------------------------------
def test_forecast_endpoints_and_alert_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeSupabaseClient()
    fake_client.tables["patients"] = []
    fake_client.tables["seizure_forecasts"] = []
    fake_repo = SupabaseRepository(client=fake_client)
    fake_repo.create_patient(
        {"id": "chb01", "patient_code": "chb01", "full_name": "CHB01", "owner_user_id": "demo"}
    )
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(tmp_path / "nope.pkl"))
    app.dependency_overrides[get_repository] = lambda: fake_repo

    try:
        with TestClient(app) as client:
            ms = client.get("/forecast/model-status")
            assert ms.status_code == 200
            assert ms.json()["forecast_available"] is False
            assert ms.json()["status"] == "model_not_trained"

            pred_missing = client.post(
                "/forecast/predict",
                json={"signal": [0.1] * (128 * 35), "sampling_frequency": 128.0},
            )
            assert pred_missing.status_code == 200
            assert pred_missing.json()["forecast_status"] == "MODEL_UNAVAILABLE"

            # Now configure a temporary test forecasting bundle
            bundle_path = tmp_path / "seizure_forecasting_model.pkl"
            joblib.dump(
                {
                    "model": _DummyForecastModel(0.88),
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
                bundle_path,
            )
            monkeypatch.setenv("FORECAST_MODEL_PATH", str(bundle_path))

            # Build a 35-second valid CSV in memory
            t = np.arange(128 * 35) / 128.0
            csv_lines = ["time_sec,Fp1,C3"] + [
                f"{ti:.4f},{20.0*np.sin(2*np.pi*10*ti):.4f},{15.0*np.cos(2*np.pi*6*ti):.4f}"
                for ti in t
            ]
            csv_bytes = "\n".join(csv_lines).encode("utf-8")

            up_pred = client.post(
                "/forecast/upload-and-predict",
                files={"file": ("long_eeg.csv", csv_bytes, "text/csv")},
                data={"sampling_frequency": "128", "time_column": "time_sec", "patient_id": "chb01"},
            )
            assert up_pred.status_code == 200
            body = up_pred.json()
            assert body["forecast_available"] is True
            assert body["forecast_status"] == "ELEVATED_RISK"
            assert body["forecast_horizon_minutes"] == 120
            assert body["alert_created"] is True
            assert body["external_notification_sent"] is False
            fid = body["forecast_id"]
            assert fid is not None

            hist = client.get("/forecast/history")
            assert hist.status_code == 200
            assert hist.json()["count"] == 1

            detail = client.get(f"/forecast/{fid}")
            assert detail.status_code == 200
            assert detail.json()["forecast"]["id"] == fid

            alerts = client.get("/alerts/")
            assert alerts.status_code == 200
            assert alerts.json()["count"] == 1
            assert alerts.json()["alerts"][0]["forecast_id"] == fid
    finally:
        app.dependency_overrides.clear()
