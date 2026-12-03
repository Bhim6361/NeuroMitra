import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException
from backend.supabase_client import supabase

router = APIRouter()

@router.post("/upload-eeg")
async def upload_eeg(file: UploadFile = File(...)):
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file selected")

        contents = await file.read()

        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        file_name = file.filename
        storage_path = f"{uuid.uuid4()}_{file_name}"

        result = supabase.storage.from_("eeg-files").upload(
            path=storage_path,
            file=contents,
            file_options={"content-type": file.content_type or "application/octet-stream"}
        )

        return {
            "message": "EEG file uploaded successfully",
            "file_name": file_name,
            "storage_path": storage_path
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
