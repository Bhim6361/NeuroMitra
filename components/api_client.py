"""HTTP client connecting the NeuroMitra Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_api_base_url() -> str:
    """Return configured FastAPI base URL without trailing slash."""
    return os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).strip().rstrip("/") or DEFAULT_API_BASE_URL


def _request(
    method: str,
    path: str,
    *,
    base_url: str | None = None,
    timeout: float | tuple[float, float] = (1.5, 10.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute an HTTP request against FastAPI and return a uniform status envelope."""
    url = f"{(base_url or get_api_base_url()).rstrip('/')}{path}"
    headers = dict(kwargs.pop("headers", {}) or {})
    api_key = os.getenv("BACKEND_API_KEY", "").strip()
    if api_key and "X-API-Key" not in headers and "Authorization" not in headers:
        headers["X-API-Key"] = api_key
    if "X-User-Id" not in headers:
        try:
            import streamlit as st

            auth_user = st.session_state.get("auth_user")
            if isinstance(auth_user, str) and auth_user.strip():
                headers["X-User-Id"] = auth_user.strip()
        except Exception:  # noqa: BLE001
            pass
    try:
        resp = requests.request(method, url, timeout=timeout, headers=headers, **kwargs)
    except requests.exceptions.ConnectionError:
        return {
            "ok": False,
            "status_code": None,
            "data": None,
            "error": "Backend API is unreachable. Start FastAPI with uvicorn to enable live persistence and inference.",
        }
    except requests.exceptions.Timeout:
        return {
            "ok": False,
            "status_code": None,
            "data": None,
            "error": "Backend API request timed out.",
        }
    except requests.RequestException:
        return {
            "ok": False,
            "status_code": None,
            "data": None,
            "error": "Unexpected network error communicating with backend API.",
        }

    try:
        payload = resp.json()
    except ValueError:
        payload = None

    if 200 <= resp.status_code < 300:
        return {"ok": True, "status_code": resp.status_code, "data": payload, "error": None}

    detail = None
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message")
    return {
        "ok": False,
        "status_code": resp.status_code,
        "data": payload,
        "error": str(detail or f"Backend returned HTTP {resp.status_code}."),
    }


def fetch_health(base_url: str | None = None) -> dict[str, Any]:
    return _request("GET", "/health", base_url=base_url, timeout=(1.5, 3.0))


def fetch_model_status(base_url: str | None = None) -> dict[str, Any]:
    return _request("GET", "/model-status", base_url=base_url, timeout=(1.5, 5.0))


def upload_eeg_csv(
    file_bytes: bytes,
    filename: str,
    *,
    patient_id: str | None = None,
    sampling_frequency: float | None = None,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    missing_strategy: str = "interpolate",
    base_url: str | None = None,
) -> dict[str, Any]:
    form_data: dict[str, Any] = {"missing_strategy": missing_strategy}
    if patient_id:
        form_data["patient_id"] = patient_id
    if sampling_frequency is not None:
        form_data["sampling_frequency"] = str(sampling_frequency)
    if selected_channels:
        form_data["selected_channels"] = ",".join(selected_channels)
    if time_column:
        form_data["time_column"] = time_column

    files = {"file": (filename, file_bytes, "text/csv")}
    return _request(
        "POST",
        "/upload-eeg",
        base_url=base_url,
        timeout=(2.0, 30.0),
        data=form_data,
        files=files,
    )


def fetch_sessions(
    *,
    patient_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
    base_url: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if patient_id:
        params["patient_id"] = patient_id
    return _request(
        "GET",
        "/sessions/",
        base_url=base_url,
        timeout=(1.5, 8.0),
        params=params,
    )


def predict_eeg(
    *,
    session_id: str | None = None,
    patient_id: str | None = None,
    signal: list[list[float]] | list[float] | None = None,
    channel_names: list[str] | None = None,
    sampling_frequency: float | None = None,
    missing_strategy: str = "interpolate",
    create_alert_on_seizure: bool = True,
    base_url: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "missing_strategy": missing_strategy,
        "create_alert_on_seizure": create_alert_on_seizure,
    }
    if session_id is not None:
        body["session_id"] = session_id
    if patient_id is not None:
        body["patient_id"] = patient_id
    if signal is not None:
        body["signal"] = signal
    if channel_names is not None:
        body["channel_names"] = channel_names
    if sampling_frequency is not None:
        body["sampling_frequency"] = sampling_frequency

    return _request(
        "POST",
        "/predict",
        base_url=base_url,
        timeout=(2.0, 30.0),
        json=body,
    )


def fetch_predictions(
    *,
    session_id: str | None = None,
    prediction_label: str | None = None,
    limit: int = 50,
    base_url: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if session_id:
        params["session_id"] = session_id
    if prediction_label:
        params["prediction_label"] = prediction_label
    return _request("GET", "/predictions/", base_url=base_url, timeout=(1.5, 8.0), params=params)


def fetch_alerts(
    *,
    limit: int = 100,
    alert_status: str | None = None,
    include_demo: bool = True,
    base_url: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit, "include_demo": include_demo}
    if alert_status:
        params["alert_status"] = alert_status
    return _request("GET", "/alerts/", base_url=base_url, timeout=(1.5, 8.0), params=params)


def create_alert(
    *,
    prediction_id: str,
    session_id: str | None = None,
    alert_status: str = "Active",
    severity: str = "High",
    message: str | None = None,
    is_demo: bool = False,
    base_url: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "prediction_id": prediction_id,
        "alert_status": alert_status,
        "severity": severity,
        "is_demo": is_demo,
    }
    if session_id is not None:
        body["session_id"] = session_id
    if message is not None:
        body["message"] = message
    return _request("POST", "/alerts/", base_url=base_url, timeout=10.0, json=body)


def update_alert_status(
    alert_id: str,
    alert_status: str,
    *,
    base_url: str | None = None,
) -> dict[str, Any]:
    return _request(
        "PATCH",
        f"/alerts/{alert_id}",
        base_url=base_url,
        timeout=8.0,
        json={"alert_status": alert_status},
    )


def fetch_forecast_model_status(base_url: str | None = None) -> dict[str, Any]:
    return _request("GET", "/forecast/model-status", base_url=base_url, timeout=(1.5, 5.0))


def fetch_early_warning_model_status(base_url: str | None = None) -> dict[str, Any]:
    return _request("GET", "/early-warning/model-status", base_url=base_url, timeout=(1.5, 5.0))


def predict_early_seizure_edf(
    file_bytes: bytes,
    filename: str,
    *,
    base_url: str | None = None,
) -> dict[str, Any]:
    files = {"file": (filename, file_bytes, "application/octet-stream")}
    return _request(
        "POST",
        "/predict-early-seizure",
        base_url=base_url,
        timeout=(2.0, 60.0),
        files=files,
    )


def predict_forecast(
    *,
    session_id: str | None = None,
    patient_id: str | None = None,
    signal: list[list[float]] | list[float] | None = None,
    channel_names: list[str] | None = None,
    sampling_frequency: float | None = None,
    missing_strategy: str = "interpolate",
    create_alert_on_elevated_risk: bool = True,
    base_url: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "missing_strategy": missing_strategy,
        "create_alert_on_elevated_risk": create_alert_on_elevated_risk,
    }
    if session_id is not None:
        body["session_id"] = session_id
    if patient_id is not None:
        body["patient_id"] = patient_id
    if signal is not None:
        body["signal"] = signal
    if channel_names is not None:
        body["channel_names"] = channel_names
    if sampling_frequency is not None:
        body["sampling_frequency"] = sampling_frequency
    return _request("POST", "/forecast/predict", base_url=base_url, timeout=(2.0, 30.0), json=body)


def upload_and_predict_forecast(
    file_bytes: bytes,
    filename: str,
    *,
    sampling_frequency: float | None = None,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    missing_strategy: str = "interpolate",
    patient_id: str | None = None,
    create_alert_on_elevated_risk: bool = True,
    base_url: str | None = None,
) -> dict[str, Any]:
    form_data: dict[str, Any] = {
        "missing_strategy": missing_strategy,
        "create_alert_on_elevated_risk": str(create_alert_on_elevated_risk).lower(),
    }
    if sampling_frequency is not None:
        form_data["sampling_frequency"] = str(sampling_frequency)
    if selected_channels:
        form_data["selected_channels"] = ",".join(selected_channels)
    if time_column:
        form_data["time_column"] = time_column
    if patient_id:
        form_data["patient_id"] = patient_id

    files = {"file": (filename, file_bytes, "text/csv")}
    return _request(
        "POST",
        "/forecast/upload-and-predict",
        base_url=base_url,
        timeout=(2.0, 30.0),
        data=form_data,
        files=files,
    )


def fetch_forecast_history(
    *,
    session_id: str | None = None,
    patient_id: str | None = None,
    limit: int = 50,
    base_url: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if session_id:
        params["session_id"] = session_id
    if patient_id:
        params["patient_id"] = patient_id
    return _request("GET", "/forecast/history", base_url=base_url, timeout=(1.5, 8.0), params=params)


def create_patient(payload: dict[str, Any], *, base_url: str | None = None) -> dict[str, Any]:
    return _request("POST", "/patients/", base_url=base_url, timeout=(1.5, 10.0), json=payload)


def fetch_patients(*, limit: int = 100, base_url: str | None = None) -> dict[str, Any]:
    return _request("GET", "/patients/", base_url=base_url, timeout=(1.5, 8.0), params={"limit": limit})


def fetch_patient_detail(patient_id: str, *, base_url: str | None = None) -> dict[str, Any]:
    return _request("GET", f"/patients/{patient_id}", base_url=base_url, timeout=(1.5, 8.0))


def update_patient(
    patient_id: str,
    updates: dict[str, Any],
    *,
    base_url: str | None = None,
) -> dict[str, Any]:
    return _request("PUT", f"/patients/{patient_id}", base_url=base_url, timeout=(1.5, 10.0), json=updates)


def delete_patient(patient_id: str, *, base_url: str | None = None) -> dict[str, Any]:
    return _request("DELETE", f"/patients/{patient_id}", base_url=base_url, timeout=(1.5, 10.0))
