"""FastAPI routes for caregiver alerts tied strictly to actual SEIZURE ALERT predictions."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.security import AuthContext, assert_record_patient_access, can_access_patient, verify_api_access
from backend.supabase_client import (
    SupabaseConfigurationError,
    SupabaseOperationError,
    SupabaseRepository,
    get_repository,
    utc_date_and_time,
    utc_now_iso,
)

router = APIRouter(
    prefix="/alerts",
    tags=["Caregiver Alerts"],
    dependencies=[Depends(verify_api_access)],
)

AlertStatusType = Literal["Active", "Acknowledged", "Resolved"]
AlertSeverityType = Literal["High", "Moderate", "Low"]


class CreateAlertRequest(BaseModel):
    prediction_id: str = Field(..., min_length=1, description="ID of an existing SEIZURE ALERT prediction")
    session_id: str | None = Field(default=None)
    alert_status: AlertStatusType = Field(default="Active")
    severity: AlertSeverityType = Field(default="High")
    message: str | None = Field(default=None, max_length=500)
    is_demo: bool = Field(
        default=False,
        description="Must be True for simulated/demo alerts; False for real model-backed alerts",
    )
    alert_timestamp: str | None = Field(default=None)


class UpdateAlertStatusRequest(BaseModel):
    alert_status: AlertStatusType


class AlertListResponse(BaseModel):
    alerts: list[dict[str, Any]]
    count: int


@router.get("/", response_model=AlertListResponse, summary="Retrieve caregiver alert history")
def list_alerts(
    patient_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    alert_status: AlertStatusType | None = Query(default=None),
    include_demo: bool = Query(default=True),
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> AlertListResponse:
    """Retrieve persisted caregiver alerts from Supabase PostgreSQL."""
    try:
        if patient_id:
            assert_record_patient_access(auth, repo, patient_id)
        alerts = repo.list_caregiver_alerts(
            patient_id=patient_id,
            limit=limit,
            alert_status=alert_status,
            include_demo=include_demo,
        )
        if auth.role != "admin":
            patient_cache: dict[str, dict[str, Any] | None] = {}
            visible: list[dict[str, Any]] = []
            for al in alerts:
                pid = al.get("patient_id")
                if not pid:
                    if auth.role != "patient":
                        visible.append(al)
                    continue
                if pid not in patient_cache:
                    patient_cache[pid] = repo.get_patient(pid)
                pat = patient_cache[pid]
                if pat is not None and can_access_patient(auth, pat):
                    visible.append(al)
            alerts = visible
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return AlertListResponse(alerts=alerts, count=len(alerts))


@router.post("/", status_code=status.HTTP_201_CREATED, summary="Create a caregiver alert for a SEIZURE ALERT prediction")
def create_alert(
    payload: CreateAlertRequest,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    """Create a caregiver alert only when backed by an actual SEIZURE ALERT prediction."""
    try:
        prediction = repo.get_prediction_record(payload.prediction_id)
        existing_alert = repo.get_caregiver_alert_by_prediction_id(payload.prediction_id)
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction record not found. Caregiver alerts require an existing SEIZURE ALERT prediction.",
        )

    assert_record_patient_access(auth, repo, prediction.get("patient_id"))

    if existing_alert is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A caregiver alert already exists for this prediction.",
        )

    pred_label = str(prediction.get("prediction_label", "")).strip().upper()
    if pred_label != "SEIZURE ALERT":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Cannot create caregiver alert for prediction with label '{pred_label or 'UNKNOWN'}'. "
                "Alerts are only created for actual SEIZURE ALERT predictions."
            ),
        )

    timestamp = payload.alert_timestamp or utc_now_iso()
    alert_date, alert_time = utc_date_and_time(timestamp)
    default_msg = (
        "Simulated demo alert for UI testing (no external notification sent)."
        if payload.is_demo
        else "Potential seizure activity detected by model inference. Caregiver review required (no external emergency dispatch)."
    )

    alert_record = {
        "prediction_id": payload.prediction_id,
        "session_id": payload.session_id or prediction.get("session_id"),
        "patient_id": prediction.get("patient_id"),
        "prediction_label": "SEIZURE ALERT",
        "alert_status": payload.alert_status,
        "severity": payload.severity,
        "is_demo": payload.is_demo,
        "notification_type": "database_record",
        "message": (payload.message or default_msg).strip(),
        "alert_date": alert_date,
        "alert_time": alert_time,
        "alert_timestamp": timestamp,
    }

    try:
        created = repo.create_caregiver_alert(alert_record)
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"alert": created, "external_notification_sent": False}


@router.patch("/{alert_id}", summary="Update caregiver alert status")
def update_alert_status(
    alert_id: str,
    payload: UpdateAlertStatusRequest,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    """Update alert status (Active, Acknowledged, Resolved)."""
    try:
        existing = repo.get_caregiver_alert(alert_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Caregiver alert '{alert_id}' not found.",
            )
        assert_record_patient_access(auth, repo, existing.get("patient_id"))
        updated = repo.update_caregiver_alert_status(alert_id, payload.alert_status)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"alert": updated}
