"""API authentication and patient-level authorization helpers for NeuroMitra FastAPI."""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass
from typing import Any

from fastapi import Header, HTTPException, status

VALID_ROLES = {"admin", "clinician", "patient", "user"}


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    role: str = "clinician"


def is_api_auth_required() -> bool:
    """Return True if API key authentication should be enforced."""
    api_key = os.getenv("BACKEND_API_KEY", "").strip()
    require_flag = os.getenv("REQUIRE_API_AUTH", "false").strip().lower() in {"1", "true", "yes"}
    return bool(api_key) or require_flag


def verify_api_access(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
) -> AuthContext:
    """Enforce API key authentication and extract caller identity for patient-level authorization."""
    expected_key = os.getenv("BACKEND_API_KEY", "").strip()
    require_flag = os.getenv("REQUIRE_API_AUTH", "false").strip().lower() in {"1", "true", "yes"}

    if not expected_key:
        if require_flag:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="API authentication is required but BACKEND_API_KEY is not configured.",
            )
    else:
        provided_key = (x_api_key or "").strip()
        if not provided_key and authorization:
            parts = authorization.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                provided_key = parts[1].strip()

        if not provided_key or not hmac.compare_digest(provided_key, expected_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    cleaned_user = (x_user_id or "").strip() or "demo"
    cleaned_role = (x_user_role or "").strip().lower() or "clinician"
    if cleaned_role not in VALID_ROLES:
        cleaned_role = "user"
    return AuthContext(user_id=cleaned_user, role=cleaned_role)


def can_access_patient(auth: AuthContext, patient: dict[str, Any]) -> bool:
    """Return True if the authenticated caller is authorized to access this patient record."""
    if auth.role == "admin":
        return True
    owner = patient.get("owner_user_id")
    if auth.role == "patient":
        return owner == auth.user_id or str(patient.get("id")) == auth.user_id
    # Clinician/user can access patients they own (or legacy unowned records)
    return owner is None or owner == auth.user_id


def assert_patient_access(auth: AuthContext, patient: dict[str, Any]) -> None:
    """Raise HTTP 403 Forbidden if caller is not authorized for the patient record."""
    if not can_access_patient(auth, patient):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to access this patient's medical records.",
        )


def assert_record_patient_access(
    auth: AuthContext,
    repo: Any,
    patient_id: str | None,
) -> dict[str, Any] | None:
    """Verify patient existence and caller authorization when a record is linked to a patient_id."""
    if not patient_id:
        return None
    patient = repo.get_patient(patient_id)
    if patient is None:
        if auth.role == "patient":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You are not authorized to access this record.",
            )
        return None
    assert_patient_access(auth, patient)
    return patient
