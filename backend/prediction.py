"""Model status, auth, patient/caregiver, EEG analysis, and alert API endpoints for NeuroMitra."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from backend.database import (
    acknowledge_alert,
    authenticate_user,
    create_alert,
    create_caregiver,
    create_patient,
    get_all_settings,
    get_caregivers_for_patient,
    get_prediction_segments,
    link_patient_caregiver,
    list_alerts,
    list_analysis_records,
    list_caregivers,
    list_eeg_uploads,
    list_patients,
    register_user,
    save_analysis_record,
    save_eeg_upload,
    update_patient,
    update_segment_human_review,
    update_settings,
)
from backend.notifications import (
    dispatch_caregiver_notification,
    get_notification_capabilities,
)
from backend.supabase_client import is_supabase_configured
from ml.eeg_processor import (
    CATEGORY_SEIZURE,
    CATEGORY_UNCERTAIN,
    get_model_info,
    load_cached_evaluation_report,
    parse_eeg_file,
    prepare_signal_matrix,
    run_eeg_analysis,
)

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "data" / "uploads"


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str
    full_name: str
    role: str = "Clinician"
    email: str = ""


class PatientCreateRequest(BaseModel):
    patient_code: str
    full_name: str
    age: int | None = None
    sex: str = "Unspecified"
    diagnosis_notes: str = ""
    baseline_sfreq: float = 256.0
    owner_username: str = "demo"


class PatientUpdateRequest(BaseModel):
    full_name: str
    age: int | None = None
    sex: str = "Unspecified"
    diagnosis_notes: str = ""
    baseline_sfreq: float = 256.0


class CaregiverCreateRequest(BaseModel):
    full_name: str
    relationship: str = "Family Caregiver"
    phone: str = ""
    email: str = ""
    whatsapp: str = ""
    preferred_channel: str = "Local Demo Log"
    patient_id: int | None = None
    is_primary: bool = True


class LinkCaregiverRequest(BaseModel):
    caregiver_id: int
    is_primary: bool = True


class SegmentReviewRequest(BaseModel):
    decision: str
    note: str = ""


class AlertCreateRequest(BaseModel):
    patient_id: int | None = None
    segment_label: str = "Manual Trigger"
    category: str = CATEGORY_SEIZURE
    severity: str = "High"
    message: str = "Caregiver check-in requested."
    channel: str = "Local Demo Log"


class AlertAckRequest(BaseModel):
    acknowledged_by: str = "Caregiver"
    note: str = ""


class SettingsUpdateRequest(BaseModel):
    updates: dict[str, str]


@router.get("/model-status")
def model_status() -> dict[str, Any]:
    """Preserve existing /model-status route with accurate model availability."""
    info = get_model_info()
    if info["model_available"]:
        return {
            "model_available": True,
            "status": "ready",
            "mode": info["mode"],
            "model_name": info["model_name"],
            "window_seconds": info["window_seconds"],
            "sampling_frequency": info["sampling_frequency"],
            "features": info["feature_names"],
        }
    return {
        "model_available": False,
        "status": "not_trained",
        "mode": info["mode"],
        "model_name": info["model_name"],
        "message": info["message"],
    }


@router.get("/api/capabilities")
def api_capabilities() -> dict[str, Any]:
    return {
        "model": get_model_info(),
        "notifications": get_notification_capabilities(),
        "supabase_configured": is_supabase_configured(),
    }


@router.get("/api/evaluation")
def evaluation_summary() -> dict[str, Any]:
    """Return cached patient-wise evaluation metrics if available."""
    report = load_cached_evaluation_report()
    if report is None:
        return {"available": False, "message": "No cached evaluation report found."}
    return {"available": True, **report}


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@router.post("/api/auth/login")
def api_login(body: LoginRequest) -> dict[str, Any]:
    ok, user, msg = authenticate_user(body.username, body.password)
    if not ok or user is None:
        raise HTTPException(status_code=401, detail=msg)
    return {"status": "ok", "user": user}


@router.post("/api/auth/register")
def api_register(body: RegisterRequest) -> dict[str, Any]:
    ok, msg = register_user(
        username=body.username,
        password=body.password,
        full_name=body.full_name,
        role=body.role,
        email=body.email,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"status": "ok", "message": msg}


# ---------------------------------------------------------------------------
# Patients & Caregivers
# ---------------------------------------------------------------------------

@router.get("/api/patients")
def api_list_patients() -> list[dict[str, Any]]:
    return list_patients()


@router.post("/api/patients")
def api_create_patient(body: PatientCreateRequest) -> dict[str, Any]:
    ok, pid, msg = create_patient(
        patient_code=body.patient_code,
        full_name=body.full_name,
        age=body.age,
        sex=body.sex,
        diagnosis_notes=body.diagnosis_notes,
        baseline_sfreq=body.baseline_sfreq,
        owner_username=body.owner_username,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"status": "ok", "patient_id": pid, "message": msg}


@router.put("/api/patients/{patient_id}")
def api_update_patient(patient_id: int, body: PatientUpdateRequest) -> dict[str, Any]:
    update_patient(
        patient_id=patient_id,
        full_name=body.full_name,
        age=body.age,
        sex=body.sex,
        diagnosis_notes=body.diagnosis_notes,
        baseline_sfreq=body.baseline_sfreq,
    )
    return {"status": "ok", "patient_id": patient_id}


@router.get("/api/caregivers")
def api_list_caregivers() -> list[dict[str, Any]]:
    return list_caregivers()


@router.post("/api/caregivers")
def api_create_caregiver(body: CaregiverCreateRequest) -> dict[str, Any]:
    ok, cid, msg = create_caregiver(
        full_name=body.full_name,
        relationship=body.relationship,
        phone=body.phone,
        email=body.email,
        whatsapp=body.whatsapp,
        preferred_channel=body.preferred_channel,
    )
    if not ok or cid is None:
        raise HTTPException(status_code=400, detail=msg)
    if body.patient_id is not None:
        link_patient_caregiver(body.patient_id, cid, is_primary=body.is_primary)
    return {"status": "ok", "caregiver_id": cid, "message": msg}


@router.get("/api/patients/{patient_id}/caregivers")
def api_patient_caregivers(patient_id: int) -> list[dict[str, Any]]:
    return get_caregivers_for_patient(patient_id)


@router.post("/api/patients/{patient_id}/caregivers")
def api_link_caregiver(patient_id: int, body: LinkCaregiverRequest) -> dict[str, Any]:
    link_patient_caregiver(patient_id, body.caregiver_id, is_primary=body.is_primary)
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# EEG Inspection & Analysis
# ---------------------------------------------------------------------------

@router.post("/api/inspect-eeg")
async def inspect_eeg(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")
    raw_bytes = await file.read()
    parsed, err = parse_eeg_file(file.filename, raw_bytes)
    if err is not None or parsed is None:
        raise HTTPException(status_code=400, detail=err or "Invalid EEG file")
    df = parsed["dataframe"]
    return {
        "filename": file.filename,
        "format": parsed["format"],
        "channels": parsed["eeg_channels"],
        "time_column": parsed["time_column"],
        "inferred_sfreq": parsed["inferred_sfreq"],
        "num_samples": parsed["num_samples"],
        "total_missing": parsed["total_missing"],
        "column_report": parsed["column_report"],
        "preview_rows": df.head(5).fillna("").to_dict(orient="records"),
    }


@router.post("/api/analyze")
async def analyze_eeg(
    file: UploadFile = File(...),
    patient_id: int | None = Form(default=None),
    sampling_rate: float | None = Form(default=None),
    channels: str | None = Form(default=None),
    missing_strategy: str = Form(default="linear"),
    bandpass_low: float | None = Form(default=None),
    bandpass_high: float | None = Form(default=None),
    notch_hz: float | None = Form(default=None),
    threshold: float | None = Form(default=None),
    created_by: str = Form(default="api"),
) -> dict[str, Any]:
    """Validate, preprocess, segment, run AI/demo inference, and persist analysis + alerts."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    settings = get_all_settings()
    default_sr = float(settings.get("default_sampling_rate", "256"))
    parsed, err = parse_eeg_file(file.filename, raw_bytes, default_sfreq=default_sr)
    if err is not None or parsed is None:
        raise HTTPException(status_code=400, detail=err or "Invalid EEG file")

    df = parsed["dataframe"]
    avail_channels = parsed["eeg_channels"]
    if channels:
        requested = [c.strip() for c in channels.split(",") if c.strip() in avail_channels]
        selected = requested or avail_channels
    else:
        selected = avail_channels[: min(6, len(avail_channels))]

    eff_sfreq = float(sampling_rate or parsed["inferred_sfreq"])
    matrix, used_channels, missing_cnt = prepare_signal_matrix(
        df, selected, missing_strategy=missing_strategy
    )

    eff_threshold = float(threshold if threshold is not None else settings.get("seizure_threshold", "0.50"))
    uncertain_margin = float(settings.get("uncertain_margin", "0.10"))
    low_hz = float(bandpass_low if bandpass_low is not None else settings.get("bandpass_low_hz", "0.5"))
    high_hz = float(bandpass_high if bandpass_high is not None else settings.get("bandpass_high_hz", "45.0"))
    eff_notch = float(notch_hz if notch_hz is not None else settings.get("notch_hz", "50.0"))

    result = run_eeg_analysis(
        matrix,
        eff_sfreq,
        threshold_override=eff_threshold,
        uncertain_margin=uncertain_margin,
        bandpass=(low_hz, high_hz),
        notch_freq=eff_notch if eff_notch > 0 else None,
    )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    local_path = UPLOADS_DIR / f"{uuid.uuid4().hex}_{safe_name}"
    local_path.write_bytes(raw_bytes)

    upload_id = save_eeg_upload(
        patient_id=patient_id,
        filename=safe_name,
        file_format=parsed["format"],
        storage_path=str(local_path),
        sampling_rate=eff_sfreq,
        channels=avail_channels,
        selected_channels=used_channels,
        num_samples=parsed["num_samples"],
        missing_count=missing_cnt,
        missing_strategy=missing_strategy,
        uploaded_by=created_by,
    )

    analysis_id = save_analysis_record(
        upload_id=upload_id,
        patient_id=patient_id,
        model_mode=result["model_mode"],
        model_name=result["model_name"],
        overall_status=result["overall_status"],
        overall_probability=result["overall_probability"],
        quality_score=result["quality_score"],
        total_windows=result["total_windows"],
        normal_windows=result["normal_windows"],
        seizure_windows=result["seizure_windows"],
        uncertain_windows=result["uncertain_windows"],
        preprocessing_config=result["preprocessing"],
        summary_text=result["summary_text"],
        segments=result["segments"],
        created_by=created_by,
    )

    saved_segs = get_prediction_segments(analysis_id)
    for seg, db_seg in zip(result["segments"], saved_segs):
        seg["id"] = db_seg["id"]
        seg["human_review_status"] = db_seg["human_review_status"]

    alert_id = None
    if result["overall_status"] in (CATEGORY_SEIZURE, CATEGORY_UNCERTAIN):
        severity = "High" if result["overall_status"] == CATEGORY_SEIZURE else "Moderate"
        channel = "Local Demo Log"
        recipient = ""
        if patient_id is not None:
            caregivers = get_caregivers_for_patient(patient_id)
            if caregivers:
                channel = caregivers[0].get("preferred_channel", "Local Demo Log")
                recipient = caregivers[0].get("email") or caregivers[0].get("phone") or caregivers[0].get("whatsapp") or ""
        notif = dispatch_caregiver_notification(
            channel=channel,
            recipient=recipient,
            subject=f"NeuroMitra {result['overall_status']} Alert",
            message=result["summary_text"],
        )
        alert_id = create_alert(
            patient_id=patient_id,
            analysis_id=analysis_id,
            segment_label=f"{safe_name} ({result['total_windows']} win)",
            category=result["overall_status"],
            severity=severity,
            message=result["summary_text"],
            notification_channel=notif["channel"],
            notification_status=notif["status"],
        )

    # Downsample processed signal to max ~600 points per channel for crisp SVG/Canvas rendering
    proc = result["processed_signal"]
    step = max(1, proc.shape[1] // 600)
    idx = np.arange(0, proc.shape[1], step)
    waveform_preview = {
        "times": [round(float(i / eff_sfreq), 3) for i in idx],
        "channels": [
            {
                "name": ch_name,
                "samples": [round(float(v), 3) for v in proc[ch_i, idx]],
            }
            for ch_i, ch_name in enumerate(used_channels)
        ],
    }

    return {
        "upload_id": upload_id,
        "analysis_id": analysis_id,
        "alert_id": alert_id,
        "filename": safe_name,
        "sampling_rate": eff_sfreq,
        "channels": used_channels,
        "model_mode": result["model_mode"],
        "model_name": result["model_name"],
        "model_available": result["model_available"],
        "model_message": result["model_message"],
        "threshold": result["threshold"],
        "overall_status": result["overall_status"],
        "overall_probability": result["overall_probability"],
        "quality_score": result["quality_score"],
        "total_windows": result["total_windows"],
        "normal_windows": result["normal_windows"],
        "seizure_windows": result["seizure_windows"],
        "uncertain_windows": result["uncertain_windows"],
        "preprocessing": result["preprocessing"],
        "summary_text": result["summary_text"],
        "segments": result["segments"],
        "waveform_preview": waveform_preview,
    }


@router.get("/api/uploads")
def api_list_uploads(patient_id: int | None = None) -> list[dict[str, Any]]:
    return list_eeg_uploads(patient_id=patient_id)


@router.get("/api/analyses")
def api_list_analyses(patient_id: int | None = None) -> list[dict[str, Any]]:
    return list_analysis_records(patient_id=patient_id)


@router.get("/api/analyses/{analysis_id}/segments")
def api_analysis_segments(analysis_id: int) -> list[dict[str, Any]]:
    return get_prediction_segments(analysis_id)


@router.post("/api/segments/{prediction_id}/review")
def api_review_segment(prediction_id: int, body: SegmentReviewRequest) -> dict[str, Any]:
    update_segment_human_review(prediction_id, body.decision, body.note)
    return {"status": "ok", "prediction_id": prediction_id, "decision": body.decision}


# ---------------------------------------------------------------------------
# Alerts & Settings
# ---------------------------------------------------------------------------

@router.get("/api/alerts")
def api_list_alerts(patient_id: int | None = None) -> list[dict[str, Any]]:
    return list_alerts(patient_id=patient_id)


@router.post("/api/alerts")
def api_create_alert(body: AlertCreateRequest) -> dict[str, Any]:
    recipient = ""
    if body.patient_id is not None:
        cgs = get_caregivers_for_patient(body.patient_id)
        if cgs:
            recipient = cgs[0].get("email") or cgs[0].get("phone") or cgs[0].get("whatsapp") or ""
    notif = dispatch_caregiver_notification(
        channel=body.channel,
        recipient=recipient,
        subject=f"NeuroMitra {body.category}",
        message=body.message,
    )
    aid = create_alert(
        patient_id=body.patient_id,
        segment_label=body.segment_label,
        category=body.category,
        severity=body.severity,
        message=body.message,
        notification_channel=notif["channel"],
        notification_status=notif["status"],
    )
    return {"status": "ok", "alert_id": aid, "notification": notif}


@router.post("/api/alerts/{alert_id}/acknowledge")
def api_acknowledge_alert(alert_id: int, body: AlertAckRequest) -> dict[str, Any]:
    ok = acknowledge_alert(alert_id, body.acknowledged_by, body.note)
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": "acknowledged", "alert_id": alert_id}


@router.get("/api/settings")
def api_get_settings() -> dict[str, str]:
    return get_all_settings()


@router.put("/api/settings")
def api_update_settings(body: SettingsUpdateRequest) -> dict[str, str]:
    update_settings(body.updates)
    return get_all_settings()


