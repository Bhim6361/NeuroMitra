"""FastAPI CRUD and profile history routes for Patient Management."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.security import (
    AuthContext,
    assert_patient_access,
    can_access_patient,
    verify_api_access,
)
from backend.supabase_client import (
    SupabaseConfigurationError,
    SupabaseOperationError,
    SupabaseRepository,
    get_repository,
)

router = APIRouter(prefix="/patients", tags=["Patients"])


class PatientCreateRequest(BaseModel):
    patient_code: str = Field(..., min_length=1, max_length=64)
    full_name: str = Field(..., min_length=1, max_length=120)
    age: int | None = Field(default=None, ge=0, le=130)
    gender: str | None = Field(default=None, max_length=40)
    contact_number: str | None = Field(default=None, max_length=40)
    medical_history: str | None = Field(default=None, max_length=2000)
    seizure_history: str | None = Field(default=None, max_length=2000)
    caregiver_name: str | None = Field(default=None, max_length=120)
    caregiver_contact: str | None = Field(default=None, max_length=40)


class PatientUpdateRequest(BaseModel):
    patient_code: str | None = Field(default=None, min_length=1, max_length=64)
    full_name: str | None = Field(default=None, min_length=1, max_length=120)
    age: int | None = Field(default=None, ge=0, le=130)
    gender: str | None = Field(default=None, max_length=40)
    contact_number: str | None = Field(default=None, max_length=40)
    medical_history: str | None = Field(default=None, max_length=2000)
    seizure_history: str | None = Field(default=None, max_length=2000)
    caregiver_name: str | None = Field(default=None, max_length=120)
    caregiver_contact: str | None = Field(default=None, max_length=40)


@router.post("/", status_code=status.HTTP_201_CREATED, summary="Register a new patient")
def create_patient(
    payload: PatientCreateRequest,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    code = payload.patient_code.strip()
    name = payload.full_name.strip()
    if not code or not name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="patient_code and full_name cannot be blank.",
        )

    try:
        existing = repo.get_patient_by_code(code)
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Patient code '{code}' is already registered.",
            )
        record = {
            "owner_user_id": auth.user_id,
            "patient_code": code,
            "full_name": name,
            "age": payload.age,
            "gender": payload.gender.strip() if payload.gender else None,
            "contact_number": payload.contact_number.strip() if payload.contact_number else None,
            "medical_history": payload.medical_history.strip() if payload.medical_history else None,
            "seizure_history": payload.seizure_history.strip() if payload.seizure_history else None,
            "caregiver_name": payload.caregiver_name.strip() if payload.caregiver_name else None,
            "caregiver_contact": payload.caregiver_contact.strip() if payload.caregiver_contact else None,
        }
        created = repo.create_patient(record)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"patient": created}


@router.get("/", summary="List authorized patients")
def list_patients(
    limit: int = Query(default=100, ge=1, le=500),
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    try:
        patients = repo.list_patients(limit=limit)
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    visible = [p for p in patients if can_access_patient(auth, p)]
    return {"patients": visible, "count": len(visible)}


@router.get("/{patient_id}", summary="Get patient profile and associated EEG records")
def get_patient(
    patient_id: str,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    try:
        patient = repo.get_patient(patient_id)
        if patient is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient '{patient_id}' not found.",
            )
        assert_patient_access(auth, patient)
        sessions = repo.list_eeg_sessions(patient_id=patient_id, limit=100)
        predictions = repo.list_predictions(patient_id=patient_id, limit=100)
        forecasts = repo.list_seizure_forecasts(patient_id=patient_id, limit=100)
        alerts = repo.list_caregiver_alerts(patient_id=patient_id, limit=100)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {
        "patient": patient,
        "eeg_sessions": sessions,
        "prediction_history": predictions,
        "seizure_forecasts": forecasts,
        "caregiver_alerts": alerts,
    }


@router.put("/{patient_id}", summary="Update a patient profile")
def update_patient(
    patient_id: str,
    payload: PatientUpdateRequest,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    try:
        existing = repo.get_patient(patient_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient '{patient_id}' not found.",
            )
        assert_patient_access(auth, existing)

        updates = payload.model_dump(exclude_unset=True)
        for str_field in (
            "patient_code",
            "full_name",
            "gender",
            "contact_number",
            "medical_history",
            "seizure_history",
            "caregiver_name",
            "caregiver_contact",
        ):
            if str_field in updates and isinstance(updates[str_field], str):
                updates[str_field] = updates[str_field].strip()

        if "patient_code" in updates and not updates["patient_code"]:
            raise HTTPException(status_code=400, detail="patient_code cannot be blank.")
        if "full_name" in updates and not updates["full_name"]:
            raise HTTPException(status_code=400, detail="full_name cannot be blank.")

        if "patient_code" in updates and updates["patient_code"] != existing.get("patient_code"):
            dup = repo.get_patient_by_code(updates["patient_code"])
            if dup is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Patient code '{updates['patient_code']}' is already registered.",
                )

        updated = repo.update_patient(patient_id, updates)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"patient": updated}


@router.delete("/{patient_id}", summary="Delete a patient profile")
def delete_patient(
    patient_id: str,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    try:
        existing = repo.get_patient(patient_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient '{patient_id}' not found.",
            )
        assert_patient_access(auth, existing)
        deleted = repo.delete_patient(patient_id)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"deleted": deleted, "patient_id": patient_id}
