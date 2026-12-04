"""NeuroMitra FastAPI application entrypoint."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.alert_routes import router as alert_router
from backend.early_warning_routes import early_warning_router
from backend.forecast_routes import router as forecast_router
from backend.patient_routes import router as patient_router
from backend.prediction import (
    inspect_model_bundle,
    predict_from_dataframe,
    predict_from_signal_matrix,
)
from backend.security import AuthContext, assert_record_patient_access, verify_api_access
from backend.session_routes import router as session_router
from backend.signal_quality import assess_signal_quality
from backend.supabase_client import (
    SupabaseConfigurationError,
    SupabaseOperationError,
    SupabaseRepository,
    get_repository,
    is_supabase_configured,
    utc_date_and_time,
    utc_now_iso,
)
from backend.upload import router as upload_router
from ml.preprocessing import EEGValidationError, parse_eeg_csv_bytes

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("neuromitra.api")


def _get_allowed_origins() -> list[str]:
    raw = os.getenv(
        "BACKEND_ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501,http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(
    title="NeuroMitra Backend API",
    version="1.0.0",
    description=(
        "FastAPI backend for EEG CSV validation, preprocessing, Supabase Storage/PostgreSQL "
        "persistence, real ML seizure detection inference, early-warning EDF analysis, "
        "and caregiver alert management."
    ),
)

BASE_DIR = Path(__file__).resolve().parent.parent
STITCH_UI_DIR = BASE_DIR / "stitch_ui"

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(patient_router)
app.include_router(upload_router)
app.include_router(session_router)
app.include_router(alert_router)
app.include_router(forecast_router)
app.include_router(early_warning_router)

if STITCH_UI_DIR.exists():
    app.mount("/stitch-assets", StaticFiles(directory=str(STITCH_UI_DIR)), name="stitch-assets")


class PredictRequest(BaseModel):
    session_id: str | None = Field(
        default=None,
        description="Existing uploaded EEG session ID stored in Supabase",
    )
    patient_id: str | None = Field(
        default=None,
        description="Optional patient UUID associated with this prediction",
    )
    signal: list[list[float]] | list[float] | None = Field(
        default=None,
        description="Raw EEG samples as [channels][samples] or 1D [samples]",
    )
    channel_names: list[str] | None = Field(
        default=None,
        description="Explicit channel names matching rows of signal",
    )
    sampling_frequency: float | None = Field(
        default=None,
        gt=0,
        description="Sampling frequency in Hz (never invented when omitted)",
    )
    missing_strategy: str = Field(default="interpolate")
    create_alert_on_seizure: bool = Field(
        default=True,
        description="Automatically persist a caregiver alert record when prediction is SEIZURE ALERT",
    )


@app.get("/", summary="NeuroMitra API root")
def root_info() -> dict[str, Any]:
    """Return service overview and available endpoint groups."""
    return {
        "status": "ok",
        "service": "NeuroMitra Backend API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "endpoints": [
            "/health",
            "/model-status",
            "/predict",
            "/predict-early-seizure",
            "/early-warning/model-status",
            "/forecast/model-status",
            "/forecast/predict",
            "/forecast/upload-and-predict",
            "/upload-eeg",
            "/sessions/",
            "/alerts/",
            "/patients/",
        ],
    }


@app.get("/health", summary="Backend service health check")
def health_check(repo: SupabaseRepository = Depends(get_repository)) -> dict[str, Any]:
    """Return API, database configuration, and ML model availability status."""
    _, model_status = inspect_model_bundle()
    db_status = repo.check_connection()
    return {
        "status": "ok",
        "service": "NeuroMitra Backend API",
        "timestamp": utc_now_iso(),
        "database": db_status,
        "model": {
            "prediction_available": model_status["prediction_available"],
            "status": model_status["status"],
        },
    }


@app.get("/model-status", summary="Inspect ML seizure detection and forecasting availability")
def model_status(repo: SupabaseRepository = Depends(get_repository)) -> dict[str, Any]:
    """Return real model availability and evaluation metrics (if stored in Supabase)."""
    _, status_payload = inspect_model_bundle()

    evaluation_metrics: dict[str, Any] | None = None
    if is_supabase_configured():
        try:
            evaluation_metrics = repo.get_latest_model_performance_metrics()
        except (SupabaseConfigurationError, SupabaseOperationError):
            logger.warning("Could not fetch model_performance_metrics during /model-status")

    return {
        **status_payload,
        "evaluation_metrics": evaluation_metrics,
    }


def _coerce_raw_signal_input(
    raw_signal: list[list[float]] | list[float],
    channel_names: list[str] | None,
) -> tuple[np.ndarray, list[str] | None]:
    """Validate raw JSON signal matrix shape and numeric values."""
    try:
        arr = np.asarray(raw_signal, dtype=np.float64)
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

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Signal payload cannot be empty.",
        )

    if channel_names is not None and len(channel_names) != arr.shape[0]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"channel_names length ({len(channel_names)}) does not match "
                f"signal channel count ({arr.shape[0]})."
            ),
        )

    return arr, channel_names


@app.post(
    "/predict",
    summary="Run seizure-detection inference on an EEG session or signal",
    tags=["Predictions"],
)
def predict_seizure(
    payload: PredictRequest,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    """Run real trained-model seizure detection; never generates fake predictions."""
    if payload.session_id is None and payload.signal is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either 'session_id' or 'signal' to run prediction.",
        )

    bundle, status_info = inspect_model_bundle()
    if bundle is None:
        return {
            "prediction_available": False,
            "status": status_info["status"],
            "session_id": payload.session_id,
            "prediction_id": None,
            "prediction_label": None,
            "confidence": None,
            "seizure_probability": None,
            "signal_quality_ok": None,
            "window_count": 0,
            "windows": [],
            "alert_created": False,
            "alert_id": None,
            "message": (
                status_info.get("error")
                or "Trained seizure detection model is not configured."
            ),
            "model_info": status_info,
        }

    session_id = payload.session_id
    patient_id = payload.patient_id
    if patient_id:
        assert_record_patient_access(auth, repo, patient_id)

    if payload.signal is not None:
        signal_matrix, ch_names = _coerce_raw_signal_input(payload.signal, payload.channel_names)
        if not np.all(np.isfinite(signal_matrix)):
            quality = {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "issues": ["Non-finite (NaN/Inf) signal values detected"],
            }
        elif payload.sampling_frequency is not None:
            per_ch_issues: list[str] = []
            for idx in range(signal_matrix.shape[0]):
                q = assess_signal_quality(signal_matrix[idx], sampling_rate=payload.sampling_frequency)
                per_ch_issues.extend(q.get("issues", []))
            quality = {
                "quality": "UNCERTAIN" if per_ch_issues else "VALID_FOR_FURTHER_CHECK",
                "is_valid": len(per_ch_issues) == 0,
                "issues": per_ch_issues,
            }
        else:
            quality = None

        result = predict_from_signal_matrix(
            signal_matrix,
            sampling_frequency=payload.sampling_frequency,
            channel_names=ch_names,
            signal_quality=quality,
        )
    else:
        assert session_id is not None
        try:
            session = repo.get_eeg_session(session_id)
            if session is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"EEG session '{session_id}' not found.",
                )
            assert_record_patient_access(auth, repo, session.get("patient_id"))
            patient_id = patient_id or session.get("patient_id")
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
            df, _ = parse_eeg_csv_bytes(raw_bytes, filename=session.get("file_name"))
            result = predict_from_dataframe(
                df,
                selected_channels=channels,
                sampling_frequency=float(sfreq) if sfreq is not None else None,
                missing_strategy=payload.missing_strategy,
            )
        except EEGValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    prediction_id: str | None = None
    prediction_timestamp = utc_now_iso()
    model_version = status_info.get("model_version")
    alert_created = False
    alert_id: str | None = None

    if result.get("prediction_available") and result.get("prediction_label") is not None:
        can_persist = getattr(repo, "_client", None) is not None or is_supabase_configured()
        if can_persist:
            sig_ok = bool(result.get("signal_quality_ok", False))
            sig_quality_label = "VALID_FOR_FURTHER_CHECK" if sig_ok else "UNCERTAIN"
            try:
                pred_record = repo.create_prediction_record(
                    {
                        "id": str(uuid.uuid4()),
                        "session_id": session_id,
                        "patient_id": patient_id,
                        "prediction_label": result["prediction_label"],
                        "confidence": result.get("confidence"),
                        "seizure_probability": result.get("seizure_probability"),
                        "signal_quality": sig_quality_label,
                        "signal_quality_ok": sig_ok,
                        "window_count": int(result.get("window_count", 0)),
                        "model_version": model_version,
                        "model_status": result.get("status", "completed"),
                        "prediction_timestamp": prediction_timestamp,
                        "details": {
                            "message": result.get("message"),
                            "channel_names": result.get("channel_names"),
                        },
                    }
                )
                prediction_id = str(pred_record.get("id"))

                if (
                    result["prediction_label"] == "SEIZURE ALERT"
                    and payload.create_alert_on_seizure
                    and prediction_id
                ):
                    existing_alert = repo.get_caregiver_alert_by_prediction_id(prediction_id)
                    if existing_alert is None:
                        alert_ts = utc_now_iso()
                        alert_date, alert_time = utc_date_and_time(alert_ts)
                        alert_rec = repo.create_caregiver_alert(
                            {
                                "prediction_id": prediction_id,
                                "session_id": session_id,
                                "patient_id": patient_id,
                                "prediction_label": "SEIZURE ALERT",
                                "alert_status": "Active",
                                "severity": "High",
                                "is_demo": False,
                                "message": (
                                    "Potential seizure activity detected by model inference. "
                                    "Caregiver review required (no external emergency dispatch)."
                                ),
                                "alert_date": alert_date,
                                "alert_time": alert_time,
                                "alert_timestamp": alert_ts,
                            }
                        )
                        alert_created = True
                        alert_id = str(alert_rec.get("id"))
                    else:
                        alert_id = str(existing_alert.get("id"))
            except (SupabaseConfigurationError, SupabaseOperationError):
                logger.warning("Prediction completed but failed to persist to Supabase", exc_info=True)

    return {
        "session_id": session_id,
        "prediction_id": prediction_id,
        "model_version": model_version,
        "prediction_timestamp": prediction_timestamp,
        "alert_created": alert_created,
        "alert_id": alert_id,
        **result,
    }


@app.get(
    "/predictions/",
    summary="List stored prediction history",
    tags=["Predictions"],
)
def list_predictions(
    session_id: str | None = Query(default=None),
    patient_id: str | None = Query(default=None),
    prediction_label: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    """Retrieve stored prediction history records ordered by most recent first."""
    try:
        if patient_id:
            assert_record_patient_access(auth, repo, patient_id)
        predictions = repo.list_predictions(
            session_id=session_id,
            patient_id=patient_id,
            prediction_label=prediction_label,
            limit=limit,
        )
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"predictions": predictions, "count": len(predictions)}


@app.get(
    "/predictions/{prediction_id}",
    summary="Get a single prediction history record",
    tags=["Predictions"],
)
def get_prediction(
    prediction_id: str,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    """Retrieve a single persisted prediction record by ID."""
    try:
        prediction = repo.get_prediction_record(prediction_id)
        if prediction is not None:
            assert_record_patient_access(auth, repo, prediction.get("patient_id"))
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction '{prediction_id}' not found.",
        )

    return {"prediction": prediction}


@app.get("/api/health", summary="Health alias for Stitch UI")
def api_health_alias(repo: SupabaseRepository = Depends(get_repository)) -> dict[str, Any]:
    """Alias for /health used by static frontend prototypes."""
    return health_check(repo=repo)
