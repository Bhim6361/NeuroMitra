"""EEG CSV upload, validation, preprocessing, and Supabase persistence router."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel

from backend.security import AuthContext, assert_patient_access, verify_api_access
from backend.supabase_client import (
    SupabaseConfigurationError,
    SupabaseOperationError,
    SupabaseRepository,
    get_repository,
    get_storage_bucket,
    utc_now_iso,
)
from ml.preprocessing import (
    EEGValidationError,
    parse_eeg_csv_bytes,
    preprocess_eeg_dataframe,
)

router = APIRouter(tags=["EEG Upload"], dependencies=[Depends(verify_api_access)])

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _get_max_upload_bytes() -> int:
    raw = os.getenv("MAX_UPLOAD_SIZE_MB", "25").strip()
    try:
        mb = float(raw)
        if mb <= 0:
            mb = 25.0
    except ValueError:
        mb = 25.0
    return int(mb * 1024 * 1024)


def _sanitize_filename(filename: str | None) -> str:
    base = Path(filename or "eeg_upload.csv").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "eeg_upload.csv"
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    return cleaned


class UploadEEGResponse(BaseModel):
    session_id: str
    patient_id: str | None = None
    file_name: str
    sample_count: int
    channel_count: int
    channel_names: list[str]
    sampling_frequency: float | None
    duration_seconds: float | None
    signal_quality: dict[str, Any]
    cleaning_stats: dict[str, Any]
    storage_bucket: str
    storage_path: str
    upload_status: str
    created_at: str


@router.post(
    "/upload-eeg",
    response_model=UploadEEGResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and preprocess an EEG CSV file",
)
async def upload_eeg(
    file: UploadFile = File(..., description="EEG signal CSV file"),
    sampling_frequency: float | None = Form(
        default=None,
        description="Sampling frequency in Hz (optional; never invented if omitted)",
    ),
    selected_channels: str | None = Form(
        default=None,
        description="Optional comma-separated channel column names",
    ),
    time_column: str | None = Form(
        default=None,
        description="Optional time/sample-index column name to exclude from EEG channels",
    ),
    missing_strategy: str = Form(
        default="interpolate",
        description="Missing/infinite value strategy: interpolate, drop, ffill, or reject",
    ),
    patient_id: str | None = Form(
        default=None,
        description="Optional registered patient UUID to associate with this EEG session",
    ),
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> UploadEEGResponse:
    """Validate an uploaded CSV EEG file, preprocess it, store in Supabase Storage & DB."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file extension. Only .csv files are accepted.",
        )

    max_bytes = _get_max_upload_bytes()
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.",
        )

    channel_list: list[str] | None = None
    if selected_channels and selected_channels.strip():
        channel_list = [ch.strip() for ch in selected_channels.split(",") if ch.strip()]

    try:
        df, _file_meta = parse_eeg_csv_bytes(
            raw_bytes,
            filename=file.filename,
            max_bytes=max_bytes,
        )
        preprocessed = preprocess_eeg_dataframe(
            df,
            selected_channels=channel_list,
            time_column=time_column.strip() if time_column and time_column.strip() else None,
            sampling_frequency=sampling_frequency,
            missing_strategy=missing_strategy,
        )
    except EEGValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    cleaned_patient_id = patient_id.strip() if patient_id and patient_id.strip() else None
    if cleaned_patient_id is not None:
        try:
            patient = repo.get_patient(cleaned_patient_id)
        except SupabaseConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except SupabaseOperationError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        if patient is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient '{cleaned_patient_id}' not found.",
            )
        assert_patient_access(auth, patient)

    session_id = str(uuid.uuid4())
    safe_name = _sanitize_filename(file.filename)
    storage_bucket = get_storage_bucket()
    storage_path = f"sessions/{session_id}/{safe_name}"
    created_at = utc_now_iso()

    uploaded_to_storage = False
    try:
        repo.upload_file_to_storage(
            storage_path=storage_path,
            file_bytes=raw_bytes,
            content_type="text/csv",
            bucket=storage_bucket,
        )
        uploaded_to_storage = True
        session_record = {
            "id": session_id,
            "patient_id": cleaned_patient_id,
            "file_name": safe_name,
            "storage_bucket": storage_bucket,
            "storage_path": storage_path,
            "file_size_bytes": len(raw_bytes),
            "sample_count": preprocessed.sample_count,
            "channel_count": preprocessed.channel_count,
            "channel_names": preprocessed.channel_names,
            "sampling_frequency": preprocessed.sampling_frequency,
            "duration_seconds": preprocessed.duration_seconds,
            "signal_quality": preprocessed.signal_quality.get("quality", "UNCERTAIN"),
            "signal_quality_details": {
                "is_valid": preprocessed.signal_quality.get("is_valid", False),
                "issues": preprocessed.signal_quality.get("issues", []),
                "cleaning_stats": preprocessed.cleaning_stats,
            },
            "upload_status": "uploaded",
            "created_at": created_at,
        }
        saved = repo.create_eeg_session(session_record)
    except SupabaseConfigurationError as exc:
        if uploaded_to_storage:
            try:
                repo.delete_file_from_storage(storage_path, bucket=storage_bucket, ignore_missing=True)
            except Exception:  # noqa: BLE001
                pass
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        if uploaded_to_storage:
            try:
                repo.delete_file_from_storage(storage_path, bucket=storage_bucket, ignore_missing=True)
            except Exception:  # noqa: BLE001
                pass
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        if uploaded_to_storage:
            try:
                repo.delete_file_from_storage(storage_path, bucket=storage_bucket, ignore_missing=True)
            except Exception:  # noqa: BLE001
                pass
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to persist uploaded EEG session.",
        ) from exc

    return UploadEEGResponse(
        session_id=str(saved.get("id", session_id)),
        patient_id=saved.get("patient_id") or cleaned_patient_id,
        file_name=str(saved.get("file_name", safe_name)),
        sample_count=preprocessed.sample_count,
        channel_count=preprocessed.channel_count,
        channel_names=preprocessed.channel_names,
        sampling_frequency=preprocessed.sampling_frequency,
        duration_seconds=preprocessed.duration_seconds,
        signal_quality={
            "quality": preprocessed.signal_quality.get("quality"),
            "is_valid": preprocessed.signal_quality.get("is_valid"),
            "issues": preprocessed.signal_quality.get("issues", []),
            "sampling_frequency_provided": preprocessed.signal_quality.get("sampling_frequency_provided"),
        },
        cleaning_stats=preprocessed.cleaning_stats,
        storage_bucket=storage_bucket,
        storage_path=storage_path,
        upload_status=str(saved.get("upload_status", "uploaded")),
        created_at=str(saved.get("created_at", created_at)),
    )
