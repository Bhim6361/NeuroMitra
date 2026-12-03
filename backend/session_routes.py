"""FastAPI routes for EEG session metadata retrieval and management."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from backend.security import AuthContext, assert_record_patient_access, can_access_patient, verify_api_access
from backend.supabase_client import (
    SupabaseConfigurationError,
    SupabaseOperationError,
    SupabaseRepository,
    get_repository,
)

router = APIRouter(
    prefix="/sessions",
    tags=["EEG Sessions"],
    dependencies=[Depends(verify_api_access)],
)


class SessionListResponse(BaseModel):
    sessions: list[dict[str, Any]]
    count: int


class SessionDetailResponse(BaseModel):
    session: dict[str, Any]
    predictions: list[dict[str, Any]]


@router.get("/", response_model=SessionListResponse, summary="List uploaded EEG sessions")
def list_sessions(
    patient_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> SessionListResponse:
    """Retrieve uploaded EEG session records ordered by most recent first."""
    try:
        if patient_id:
            assert_record_patient_access(auth, repo, patient_id)
        sessions = repo.list_eeg_sessions(patient_id=patient_id, limit=limit, offset=offset)
        if auth.role != "admin":
            patient_cache: dict[str, dict[str, Any] | None] = {}
            filtered: list[dict[str, Any]] = []
            for sess in sessions:
                pid = sess.get("patient_id")
                if not pid:
                    if auth.role != "patient":
                        filtered.append(sess)
                    continue
                if pid not in patient_cache:
                    patient_cache[pid] = repo.get_patient(pid)
                pat = patient_cache[pid]
                if pat is not None and can_access_patient(auth, pat):
                    filtered.append(sess)
            sessions = filtered
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return SessionListResponse(sessions=sessions, count=len(sessions))


@router.get("/{session_id}", response_model=SessionDetailResponse, summary="Get a single EEG session")
def get_session(
    session_id: str,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> SessionDetailResponse:
    """Retrieve metadata and prediction history for a specific EEG session."""
    try:
        session = repo.get_eeg_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"EEG session '{session_id}' not found.",
            )
        assert_record_patient_access(auth, repo, session.get("patient_id"))
        predictions = repo.list_predictions(session_id=session_id, limit=50)
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return SessionDetailResponse(session=session, predictions=predictions)


@router.delete("/{session_id}", status_code=status.HTTP_200_OK, summary="Delete an EEG session record")
def delete_session(
    session_id: str,
    auth: AuthContext = Depends(verify_api_access),
    repo: SupabaseRepository = Depends(get_repository),
) -> dict[str, Any]:
    """Delete an EEG session metadata record from PostgreSQL."""
    try:
        existing = repo.get_eeg_session(session_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"EEG session '{session_id}' not found.",
            )
        assert_record_patient_access(auth, repo, existing.get("patient_id"))
        deleted = repo.delete_eeg_session(session_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"EEG session '{session_id}' not found.",
            )
    except HTTPException:
        raise
    except SupabaseConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SupabaseOperationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    return {"deleted": True, "session_id": session_id}
