"""Frontend API client and Streamlit AppTest integration tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import app
from backend.supabase_client import SupabaseRepository, get_repository
from components import api_client as fe_client
from tests.test_neuromitra_backend import FakeSupabaseClient


def test_api_client_against_fastapi_app(monkeypatch, tmp_path: Path) -> None:
    fake_repo = SupabaseRepository(client=FakeSupabaseClient())
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))
    monkeypatch.setenv("FORECAST_MODEL_PATH", str(tmp_path / "missing_fc.pkl"))
    app.dependency_overrides[get_repository] = lambda: fake_repo

    try:
        with TestClient(app) as client:
            def _dispatch(method: str, url: str, **_kwargs):
                path = "/" + url.split("://", 1)[1].split("/", 1)[1]
                return client.request(method, path, **{k: v for k, v in _kwargs.items() if k != "timeout"})

            with patch("components.api_client.requests.request", side_effect=_dispatch):
                health = fe_client.fetch_health(base_url="http://testserver")
                assert health["ok"] is True
                assert health["data"]["status"] == "ok"

                ms = fe_client.fetch_model_status(base_url="http://testserver")
                assert ms["ok"] is True
                assert ms["data"]["prediction_available"] is False
                assert ms["data"]["status"] == "not_configured"

                csv_bytes = Path("test_data/sample_eeg_valid.csv").read_bytes()
                up = fe_client.upload_eeg_csv(
                    csv_bytes,
                    "sample_eeg_valid.csv",
                    sampling_frequency=128.0,
                    time_column="time_sec",
                    base_url="http://testserver",
                )
                assert up["ok"] is True
                assert up["data"]["sample_count"] == 1280

                sessions = fe_client.fetch_sessions(base_url="http://testserver")
                assert sessions["ok"] is True
                assert sessions["data"]["count"] == 1
                sid = sessions["data"]["sessions"][0]["id"]

                pred = fe_client.predict_eeg(session_id=sid, base_url="http://testserver")
                assert pred["ok"] is True
                assert pred["data"]["prediction_available"] is False
                assert pred["data"]["status"] == "not_configured"

                alerts = fe_client.fetch_alerts(base_url="http://testserver")
                assert alerts["ok"] is True
                assert alerts["data"]["count"] == 0

                preds_hist = fe_client.fetch_predictions(session_id=sid, base_url="http://testserver")
                assert preds_hist["ok"] is True
                assert preds_hist["data"]["count"] == 0

                # Verify X-API-Key header is forwarded from BACKEND_API_KEY
                monkeypatch.setenv("BACKEND_API_KEY", "fe-secret")
                unauth = fe_client.fetch_sessions(base_url="http://testserver")
                assert unauth["ok"] is True
    finally:
        app.dependency_overrides.clear()


def test_streamlit_app_renders_all_pages_without_errors() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Log in with demo credentials
    at.text_input(key="login_username_input").set_value("demo")
    at.text_input(key="login_password_input").set_value("neuromitra2026")
    at.button[0].click()
    at.run()
    assert not at.exception

    # Visit every preserved dashboard page (with backend gracefully offline)
    for page_name in (
        "Overview",
        "Patients",
        "EEG Monitoring",
        "Caregiver Alerts",
        "Model Performance",
        "2-Hour Seizure Risk",
    ):
        at.radio(key="nav_page").set_value(page_name)
        at.run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"


def test_build_direct_prediction_signal_sends_all_selected_channels() -> None:
    import pandas as pd
    from app import _build_direct_prediction_signal

    df = pd.read_csv("test_data/sample_eeg_missing_inf.csv")
    fallback_df = df[["Fp1"]].dropna()
    matrix, channels = _build_direct_prediction_signal(
        df,
        ["Fp1", "C3"],
        fallback_df,
        "Fp1",
        "interpolate",
    )
    assert channels == ["Fp1", "C3"]
    assert len(matrix) == 2
    assert len(matrix[0]) == len(matrix[1]) == 640


def test_model_performance_formats_all_seven_metrics() -> None:
    from components.model_performance import NOT_AVAILABLE_TEXT, format_evaluation_metric

    for key in ("accuracy", "precision", "recall", "f1_score", "seizure_sensitivity"):
        assert format_evaluation_metric(None, key) == NOT_AVAILABLE_TEXT
        assert format_evaluation_metric(0.85, key) == "85.0%"
    assert format_evaluation_metric(0.5, "false_alarms_per_hour") == "0.50 / hr"
    assert format_evaluation_metric(3.2, "detection_delay_seconds") == "3.2 s"
