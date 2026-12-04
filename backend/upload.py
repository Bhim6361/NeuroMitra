"""EEG upload endpoint supporting local persistent storage, validation, and optional Supabase."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.database import save_eeg_upload
from backend.supabase_client import supabase
from ml.eeg_processor import parse_eeg_file

router = APIRouter()
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "data" / "uploads"


@router.post("/upload-eeg")
async def upload_eeg(
    file: UploadFile = File(...),
    patient_id: int | None = Form(default=None),
    sampling_rate: float | None = Form(default=None),
    uploaded_by: str = Form(default="api"),
):
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file selected")

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        parsed, err = parse_eeg_file(
            file.filename,
            contents,
            default_sfreq=float(sampling_rate or 256.0),
        )
        if err is not None or parsed is None:
            raise HTTPException(status_code=400, detail=err or "Invalid EEG file")

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename).name
        storage_filename = f"{uuid.uuid4().hex}_{safe_name}"
        local_path = UPLOADS_DIR / storage_filename
        local_path.write_bytes(contents)

        # Optional Supabase cloud storage upload when configured
        cloud_path = None
        if supabase is not None:
            try:
                supabase.storage.from_("eeg-files").upload(
                    path=storage_filename,
                    file=contents,
                    file_options={"content-type": file.content_type or "application/octet-stream"},
                )
                cloud_path = storage_filename
            except Exception:
                cloud_path = None

        eff_sfreq = float(sampling_rate or parsed["inferred_sfreq"])
        upload_id = save_eeg_upload(
            patient_id=patient_id,
            filename=safe_name,
            file_format=parsed["format"],
            storage_path=str(local_path),
            sampling_rate=eff_sfreq,
            channels=parsed["eeg_channels"],
            selected_channels=parsed["eeg_channels"],
            num_samples=parsed["num_samples"],
            missing_count=parsed["total_missing"],
            missing_strategy="linear",
            uploaded_by=uploaded_by,
        )

        return {
            "message": "EEG file validated and uploaded successfully",
            "upload_id": upload_id,
            "file_name": safe_name,
            "file_format": parsed["format"],
            "storage_path": str(local_path),
            "supabase_path": cloud_path,
            "sampling_rate": eff_sfreq,
            "channels": parsed["eeg_channels"],
            "num_samples": parsed["num_samples"],
            "missing_values": parsed["total_missing"],
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

