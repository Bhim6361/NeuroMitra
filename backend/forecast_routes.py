"""FastAPI routes for 2-hour-ahead seizure risk forecasting (research prototype)."""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field

from backend.security import AuthContext, assert_record_patient_access, verify_api_access
from backend.supabase_client import (
    SupabaseConfigurationError,
    SupabaseOperationError,
    SupabaseRepository,
    get_repository,
    is_supabase_configured,
    utc_date_and_time,
    utc_now_iso,
)
from ml.forecast_inference import (
    get_forecast_model_status,
    run_forecast_from_csv_bytes,
    run_forecast_from_signal_matrix,
)
from ml.preprocessing import EEGValidationError, parse_eeg_csv_bytes, preprocess_eeg_dataframe

logger = logging.getLogger("neuromitra.forecast")

router = APIRouter(prefix="/forecast", tags=["2-Hour Seizure Forecasting"])


def _get_max_upload_bytes() -> int:
    raw = os.getenv("MAX_UPLOAD_SIZE_MB", "25").strip()
    try:
        mb = float(raw)
        if mb <= 0:
            mb = 25.0
    except ValueError:
        mb = 25.0
    return int(mb * 1024 * 1024)


class ForecastPredictRequest(BaseModel):
    session_id: str | None = Field(default=None)
    patient_id: str | None = Field(default=None)
    signal: list[list[float]] | list[float] | None = Field(default=None)
    channel_names: list[str] | None = Field(default=None)
    sampling_frequency: float | None = Field(default=None, gt=0)
    missing_strategy: str = Field(default="interpolate")
    create_alert_on_elevated_risk: bool = Field(default=True)


@router.get("/model-status", summary="Check 2-hour forecasting model availability")
def forecast_model_status() -> dict[str, Any]:
    """Return whether a genuine trained 2-hour forecasting model is available."""
    return get_forecast_model_status()


def _persist_forecast_and_optional_alert(
    repo: SupabaseRepository,
    *,
    result: dict[str, Any],
    session_id: str | None,
    patient_id: str | None,
    create_alert_on_elevated_risk: bool,
) -> tuple[str | None, bool, str | None]:
    if not result.get("forecast_available"):
        return None, False, None

    can_persist = getattr(repo, "_client", None) is not None or is_supabase_configured()
    if not can_persist:
        return None, False, None

    sig_q = result.get("signal_quality") or {}
    sig_label = str(sig_q.get("quality", "UNCERTAIN"))
    forecast_id: str | None = None
    alert_created = False
    alert_id: str | None = None

    try:
        saved = repo.create_seizure_forecast(
            {
                "id": str(uuid.uuid4()),
                "session_id": session_id,
                "patient_id": patient_id,
                "forecast_status": result["forecast_status"],
                "risk_score": result.get("model_score"),
                "forecast_horizon_minutes": int(result.get("forecast_horizon_minutes", 120)),
                "model_version": result.get("model_version"),
                "signal_quality": sig_label,
                "created_at": result.get("timestamp") or utc_now_iso(),
            }
        )
        forecast_id = str(saved.get("id"))

        if (
            result.get("forecast_status") == "ELEVATED_RISK"
            and create_alert_on_elevated_risk
            and forecast_id
        ):
            existing = repo.get_caregiver_alert_by_forecast_id(forecast_id)
            if existing is None:
                ts = utc_now_iso()
                alert_date, alert_time = utc_date_and_time(ts)
                alert_rec = repo.create_caregiver_alert(
                    {
                        "forecast_id": forecast_id,
                        "prediction_id": None,
                        "session_id": session_id,
                        "patient_id": patient_id,
                        "prediction_label": "SEIZURE ALERT",
                        "alert_status": "Active",
                        "severity": "Moderate",
                        "is_demo": False,
                        "notification_type": "database_record",
                        "message": (
                            "Elevated 2-hour-ahead seizure risk forecast (research prototype). "
                            "Caregiver review recommended; no external SMS/email/call dispatched."
                        ),
                        "alert_date": alert_date,
                        "alert_time": alert_time,
                        "alert_timestamp": ts,
                    }
                )
                alert_created = True
                alert_id = str(alert_rec.get("id"))
            else:
                alert_id = str(existing.get("id"))
    except (SupabaseConfigurationError, SupabaseOperationError):
        logger.warning("Forecast completed but failed to persist to Supabase", exc_info=True)

    return forecast_id, alert_created, alert_id


@router.post(
    "/predict",
    summary="Run 2-hour-ahead seizure risk forecast on a session or EEG matrix",
)
def forecast_predict(
    payload: ForecastPredictRequest,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    if payload.session_id is None and payload.signal is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either 'session_id' or 'signal' to run forecasting.",
        )

    effective_patient_id = payload.patient_id
    if effective_patient_id:
        assert_record_patient_access(auth, repo, effective_patient_id)

    model_status = get_forecast_model_status()
    if not model_status.get("forecast_available"):
        return {
            **model_status,
            "forecast_status": "MODEL_UNAVAILABLE",
            "forecast_id": None,
            "session_id": payload.session_id,
            "model_score": None,
            "alert_created": False,
            "alert_id": None,
            "external_notification_sent": False,
        }

    if payload.signal is not None:
        try:
            arr = np.asarray(payload.signal, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Signal payload must contain numeric values only.",
            ) from exc
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Signal payload must be a 1D list or 2D [channels][samples] matrix.",
            )
        ch_names = payload.channel_names or [f"ch_{i}" for i in range(arr.shape[0])]
        if len(ch_names) != arr.shape[0]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="channel_names length does not match signal channel count.",
            )
        try:
            result = run_forecast_from_signal_matrix(
                arr,
                sampling_frequency=payload.sampling_frequency,
                channel_names=ch_names,
            )
        except EEGValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    else:
        assert payload.session_id is not None
        try:
            session = repo.get_eeg_session(payload.session_id)
            if session is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"EEG session '{payload.session_id}' not found.",
                )
            assert_record_patient_access(auth, repo, session.get("patient_id"))
            effective_patient_id = effective_patient_id or session.get("patient_id")
            raw_bytes = repo.download_file_from_storage(
                session["storage_path"],
                bucket=session.get("storage_bucket"),
            )
        except HTTPException:
            raise
        except SupabaseConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except SupabaseOperationError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        sfreq = payload.sampling_frequency or session.get("sampling_frequency")
        channels = session.get("channel_names") if isinstance(session.get("channel_names"), list) else None
        try:
            result = run_forecast_from_csv_bytes(
                raw_bytes,
                filename=session.get("file_name"),
                sampling_frequency=float(sfreq) if sfreq is not None else None,
                selected_channels=channels,
                missing_strategy=payload.missing_strategy,
            )
        except EEGValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    forecast_id, alert_created, alert_id = _persist_forecast_and_optional_alert(
        repo,
        result=result,
        session_id=payload.session_id,
        patient_id=effective_patient_id,
        create_alert_on_elevated_risk=payload.create_alert_on_elevated_risk,
    )
    return {
        "forecast_id": forecast_id,
        "session_id": payload.session_id,
        "alert_created": alert_created,
        "alert_id": alert_id,
        "external_notification_sent": False,
        **result,
    }


@router.post(
    "/upload-and-predict",
    summary="Upload an EEG CSV and run 2-hour seizure forecasting",
    dependencies=[Depends(verify_api_access)],
)
async def forecast_upload_and_predict(
    file: UploadFile = File(...),
    sampling_frequency: float | None = Form(default=None),
    selected_channels: str | None = Form(default=None),
    time_column: str | None = Form(default=None),
    missing_strategy: str = Form(default="interpolate"),
    patient_id: str | None = Form(default=None),
    create_alert_on_elevated_risk: bool = Form(default=True),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file extension. Only .csv files are accepted.",
        )

    max_bytes = _get_max_upload_bytes()
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded file exceeds maximum allowed size.",
        )

    channel_list = (
        [c.strip() for c in selected_channels.split(",") if c.strip()]
        if selected_channels and selected_channels.strip()
        else None
    )
    tcol = time_column.strip() if time_column and time_column.strip() else None

    try:
        df, _ = parse_eeg_csv_bytes(raw_bytes, filename=file.filename, max_bytes=max_bytes)
        preprocess_eeg_dataframe(
            df,
            selected_channels=channel_list,
            time_column=tcol,
            sampling_frequency=sampling_frequency,
            missing_strategy=missing_strategy,
        )
    except EEGValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    model_status = get_forecast_model_status()
    if not model_status.get("forecast_available"):
        return {
            **model_status,
            "forecast_status": "MODEL_UNAVAILABLE",
            "forecast_id": None,
            "model_score": None,
            "alert_created": False,
            "alert_id": None,
            "external_notification_sent": False,
        }

    try:
        result = run_forecast_from_csv_bytes(
            raw_bytes,
            filename=file.filename,
            sampling_frequency=sampling_frequency,
            selected_channels=channel_list,
            time_column=tcol,
            missing_strategy=missing_strategy,
        )
    except EEGValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    forecast_id, alert_created, alert_id = _persist_forecast_and_optional_alert(
        repo,
        result=result,
        session_id=None,
        patient_id=patient_id,
        create_alert_on_elevated_risk=create_alert_on_elevated_risk,
    )
    return {
        "forecast_id": forecast_id,
        "alert_created": alert_created,
        "alert_id": alert_id,
        "external_notification_sent": False,
        **result,
    }


@router.get(
    "/history",
    summary="Retrieve 2-hour seizure forecast history",
)
def forecast_history(
    session_id: str | None = Query(default=None),
    patient_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    try:
        if patient_id:
            assert_record_patient_access(auth, repo, patient_id)
        forecasts = repo.list_seizure_forecasts(session_id=session_id, patient_id=patient_id, limit=limit)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    return {"forecasts": forecasts, "count": len(forecasts)}


@router.get(
    "/{forecast_id}",
    summary="Retrieve a single 2-hour seizure forecast record",
)
def forecast_detail(
    forecast_id: str,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    try:
        forecast = repo.get_seizure_forecast(forecast_id)
        if forecast is not None:
            assert_record_patient_access(auth, repo, forecast.get("patient_id"))
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    if forecast is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Seizure forecast '{forecast_id}' not found.",
        )
    return {"forecast": forecast}
