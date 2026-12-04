"""Supabase Storage and PostgreSQL CRUD wrapper for NeuroMitra."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("neuromitra.supabase")

PLACEHOLDER_URLS = {"", "https://your-project-id.supabase.co"}
PLACEHOLDER_KEYS = {"", "your-supabase-service-role-or-anon-key"}

TABLE_PATIENTS = "patients"
TABLE_EEG_SESSIONS = "eeg_sessions"
TABLE_PREDICTION_HISTORY = "prediction_history"
TABLE_CAREGIVER_ALERTS = "caregiver_alerts"
TABLE_MODEL_METRICS = "model_performance_metrics"
TABLE_SEIZURE_FORECASTS = "seizure_forecasts"


class SupabaseConfigurationError(RuntimeError):
    """Raised when Supabase URL/key environment variables are missing or placeholders."""


class SupabaseOperationError(RuntimeError):
    """Raised when a Supabase storage or database operation fails (sanitized message)."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_date_and_time(iso_ts: str | None = None) -> tuple[str, str]:
    """Return (YYYY-MM-DD, HH:MM:SS) in UTC for a given ISO timestamp or current time."""
    if iso_ts:
        try:
            dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00")).astimezone(timezone.utc)
            return dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")
        except ValueError:
            pass
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")


def get_storage_bucket() -> str:
    return os.getenv("SUPABASE_STORAGE_BUCKET", "eeg-uploads").strip() or "eeg-uploads"


def is_supabase_configured() -> bool:
    """Return True if non-placeholder Supabase credentials are present in environment."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_KEY", "").strip()
    if url in PLACEHOLDER_URLS or key in PLACEHOLDER_KEYS:
        return False
    return url.startswith(("https://", "http://")) and len(key) > 10


class SupabaseRepository:
    """Repository encapsulating Supabase Storage and PostgreSQL table operations."""

    def __init__(self, client: Any | None = None) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is not None:
            return self._client

        if not is_supabase_configured():
            raise SupabaseConfigurationError(
                "Supabase is not configured. Set SUPABASE_URL and SUPABASE_KEY in your environment."
            )

        url = os.getenv("SUPABASE_URL", "").strip()
        key = os.getenv("SUPABASE_KEY", "").strip()
        try:
            from supabase import create_client

            self._client = create_client(url, key)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize Supabase client")
            raise SupabaseOperationError("Unable to initialize database client.") from exc
        return self._client

    def check_connection(self) -> dict[str, Any]:
        """Check whether Supabase is configured and reachable without exposing credentials."""
        if self._client is None and not is_supabase_configured():
            return {"configured": False, "reachable": False, "status": "not_configured"}
        try:
            self.client.table(TABLE_EEG_SESSIONS).select("id").limit(1).execute()
            return {"configured": True, "reachable": True, "status": "connected"}
        except SupabaseConfigurationError:
            return {"configured": False, "reachable": False, "status": "not_configured"}
        except Exception:  # noqa: BLE001
            logger.warning("Supabase health check query failed", exc_info=True)
            return {"configured": True, "reachable": False, "status": "unreachable"}

    # ------------------------------------------------------------------
    # Storage operations
    # ------------------------------------------------------------------
    def upload_file_to_storage(
        self,
        storage_path: str,
        file_bytes: bytes,
        *,
        content_type: str = "text/csv",
        bucket: str | None = None,
    ) -> dict[str, Any]:
        """Upload raw EEG file bytes to Supabase Storage."""
        target_bucket = bucket or get_storage_bucket()
        try:
            self.client.storage.from_(target_bucket).upload(
                path=storage_path,
                file=file_bytes,
                file_options={"content-type": content_type, "upsert": "false"},
            )
            return {"bucket": target_bucket, "storage_path": storage_path}
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Supabase Storage upload failed for path=%s", storage_path)
            raise SupabaseOperationError("Failed to upload EEG file to storage.") from exc

    def download_file_from_storage(
        self,
        storage_path: str,
        *,
        bucket: str | None = None,
    ) -> bytes:
        """Download raw EEG file bytes from Supabase Storage."""
        target_bucket = bucket or get_storage_bucket()
        try:
            data = self.client.storage.from_(target_bucket).download(storage_path)
            if not isinstance(data, (bytes, bytearray)):
                raise SupabaseOperationError("Unexpected storage download payload.")
            return bytes(data)
        except SupabaseConfigurationError:
            raise
        except SupabaseOperationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Supabase Storage download failed for path=%s", storage_path)
            raise SupabaseOperationError("Failed to download EEG file from storage.") from exc

    def delete_file_from_storage(
        self,
        storage_path: str,
        *,
        bucket: str | None = None,
        ignore_missing: bool = False,
    ) -> bool:
        """Delete an EEG file from Supabase Storage, handling missing files safely."""
        if not storage_path:
            return False
        target_bucket = bucket or get_storage_bucket()
        try:
            result = self.client.storage.from_(target_bucket).remove([storage_path])
            if isinstance(result, list):
                return len(result) > 0
            return True
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if ignore_missing and ("not found" in msg or "404" in msg or "does not exist" in msg):
                logger.info("Storage file already missing during cleanup: path=%s", storage_path)
                return False
            logger.warning("Supabase Storage delete failed for path=%s", storage_path, exc_info=True)
            if ignore_missing:
                return False
            raise SupabaseOperationError("Failed to delete EEG file from storage.") from exc

    # ------------------------------------------------------------------
    # patients CRUD
    # ------------------------------------------------------------------
    def create_patient(self, patient_data: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": patient_data.get("id") or str(uuid.uuid4()),
            "created_at": patient_data.get("created_at") or utc_now_iso(),
            **patient_data,
        }
        try:
            resp = self.client.table(TABLE_PATIENTS).insert(record).execute()
            rows = getattr(resp, "data", None) or [record]
            return rows[0]
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to insert patients record")
            raise SupabaseOperationError("Failed to register patient.") from exc

    def list_patients(self, *, limit: int = 100) -> list[dict[str, Any]]:
        try:
            resp = (
                self.client.table(TABLE_PATIENTS)
                .select("*")
                .order("created_at", desc=True)
                .limit(limit)
                .execute()
            )
            return list(getattr(resp, "data", None) or [])
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to list patients")
            raise SupabaseOperationError("Failed to retrieve patients.") from exc

    def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_PATIENTS)
                .select("*")
                .eq("id", patient_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch patient id=%s", patient_id)
            raise SupabaseOperationError("Failed to retrieve patient.") from exc

    def get_patient_by_code(self, patient_code: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_PATIENTS)
                .select("*")
                .eq("patient_code", patient_code)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to lookup patient_code=%s", patient_code)
            raise SupabaseOperationError("Failed to check patient code.") from exc

    def update_patient(self, patient_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        if not updates:
            return self.get_patient(patient_id)
        try:
            resp = (
                self.client.table(TABLE_PATIENTS)
                .update(updates)
                .eq("id", patient_id)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to update patient id=%s", patient_id)
            raise SupabaseOperationError("Failed to update patient.") from exc

    def delete_patient(self, patient_id: str) -> bool:
        try:
            resp = self.client.table(TABLE_PATIENTS).delete().eq("id", patient_id).execute()
            rows = getattr(resp, "data", None) or []
            return len(rows) > 0
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to delete patient id=%s", patient_id)
            raise SupabaseOperationError("Failed to delete patient.") from exc

    # ------------------------------------------------------------------
    # eeg_sessions CRUD
    # ------------------------------------------------------------------
    def create_eeg_session(self, session_data: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": session_data.get("id") or str(uuid.uuid4()),
            "created_at": session_data.get("created_at") or utc_now_iso(),
            **session_data,
        }
        try:
            resp = self.client.table(TABLE_EEG_SESSIONS).insert(record).execute()
            rows = getattr(resp, "data", None) or [record]
            return rows[0]
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to insert eeg_sessions record")
            raise SupabaseOperationError("Failed to save EEG session metadata.") from exc

    def list_eeg_sessions(
        self,
        *,
        patient_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        try:
            query = self.client.table(TABLE_EEG_SESSIONS).select("*")
            if patient_id:
                query = query.eq("patient_id", patient_id)
            resp = (
                query.order("created_at", desc=True)
                .range(offset, offset + max(0, limit - 1))
                .execute()
            )
            return list(getattr(resp, "data", None) or [])
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to list eeg_sessions")
            raise SupabaseOperationError("Failed to retrieve EEG sessions.") from exc

    def get_eeg_session(self, session_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_EEG_SESSIONS)
                .select("*")
                .eq("id", session_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch eeg_session id=%s", session_id)
            raise SupabaseOperationError("Failed to retrieve EEG session.") from exc

    def update_eeg_session(self, session_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        if not updates:
            return self.get_eeg_session(session_id)
        try:
            resp = (
                self.client.table(TABLE_EEG_SESSIONS)
                .update(updates)
                .eq("id", session_id)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to update eeg_session id=%s", session_id)
            raise SupabaseOperationError("Failed to update EEG session.") from exc

    def delete_eeg_session(self, session_id: str) -> bool:
        """Delete an EEG session metadata row and best-effort remove its Storage file."""
        existing = self.get_eeg_session(session_id)
        if existing is None:
            return False

        try:
            resp = self.client.table(TABLE_EEG_SESSIONS).delete().eq("id", session_id).execute()
            rows = getattr(resp, "data", None) or []
            deleted = len(rows) > 0
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to delete eeg_session id=%s", session_id)
            raise SupabaseOperationError("Failed to delete EEG session.") from exc

        if not deleted:
            return False

        storage_path = existing.get("storage_path")
        if isinstance(storage_path, str) and storage_path.strip():
            storage_bucket = existing.get("storage_bucket")
            try:
                self.delete_file_from_storage(
                    storage_path,
                    bucket=storage_bucket if isinstance(storage_bucket, str) else None,
                    ignore_missing=True,
                )
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Session %s deleted from DB, but failed to remove storage file %s",
                    session_id,
                    storage_path,
                    exc_info=True,
                )

        return True

    # ------------------------------------------------------------------
    # prediction_history CRUD
    # ------------------------------------------------------------------
    def create_prediction_record(self, prediction_data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        record = {
            "id": prediction_data.get("id") or str(uuid.uuid4()),
            "prediction_timestamp": prediction_data.get("prediction_timestamp") or now,
            "created_at": prediction_data.get("created_at") or now,
            **prediction_data,
        }
        try:
            resp = self.client.table(TABLE_PREDICTION_HISTORY).insert(record).execute()
            rows = getattr(resp, "data", None) or [record]
            return rows[0]
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to insert prediction_history record")
            raise SupabaseOperationError("Failed to save prediction history.") from exc

    def get_prediction_record(self, prediction_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_PREDICTION_HISTORY)
                .select("*")
                .eq("id", prediction_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch prediction_history id=%s", prediction_id)
            raise SupabaseOperationError("Failed to retrieve prediction record.") from exc

    def list_predictions(
        self,
        *,
        session_id: str | None = None,
        patient_id: str | None = None,
        prediction_label: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        try:
            query = self.client.table(TABLE_PREDICTION_HISTORY).select("*")
            if session_id:
                query = query.eq("session_id", session_id)
            if patient_id:
                query = query.eq("patient_id", patient_id)
            if prediction_label:
                query = query.eq("prediction_label", prediction_label)
            resp = query.order("created_at", desc=True).limit(limit).execute()
            return list(getattr(resp, "data", None) or [])
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to list prediction_history")
            raise SupabaseOperationError("Failed to retrieve prediction history.") from exc

    # ------------------------------------------------------------------
    # caregiver_alerts CRUD
    # ------------------------------------------------------------------
    def get_caregiver_alert_by_prediction_id(self, prediction_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_CAREGIVER_ALERTS)
                .select("*")
                .eq("prediction_id", prediction_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to lookup caregiver_alert by prediction_id=%s", prediction_id)
            raise SupabaseOperationError("Failed to check existing caregiver alerts.") from exc

    def create_caregiver_alert(self, alert_data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        ts = alert_data.get("alert_timestamp") or now
        alert_date, alert_time = utc_date_and_time(ts)
        record = {
            "id": alert_data.get("id") or str(uuid.uuid4()),
            "alert_date": alert_data.get("alert_date") or alert_date,
            "alert_time": alert_data.get("alert_time") or alert_time,
            "alert_timestamp": ts,
            "created_at": alert_data.get("created_at") or now,
            **alert_data,
        }
        try:
            resp = self.client.table(TABLE_CAREGIVER_ALERTS).insert(record).execute()
            rows = getattr(resp, "data", None) or [record]
            return rows[0]
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to insert caregiver_alerts record")
            raise SupabaseOperationError("Failed to create caregiver alert.") from exc

    def list_caregiver_alerts(
        self,
        *,
        patient_id: str | None = None,
        limit: int = 100,
        alert_status: str | None = None,
        include_demo: bool = True,
    ) -> list[dict[str, Any]]:
        try:
            query = self.client.table(TABLE_CAREGIVER_ALERTS).select("*")
            if patient_id:
                query = query.eq("patient_id", patient_id)
            if alert_status:
                query = query.eq("alert_status", alert_status)
            if not include_demo:
                query = query.eq("is_demo", False)
            resp = query.order("alert_timestamp", desc=True).limit(limit).execute()
            return list(getattr(resp, "data", None) or [])
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to list caregiver_alerts")
            raise SupabaseOperationError("Failed to retrieve caregiver alerts.") from exc

    def get_caregiver_alert(self, alert_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_CAREGIVER_ALERTS)
                .select("*")
                .eq("id", alert_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch caregiver_alert id=%s", alert_id)
            raise SupabaseOperationError("Failed to retrieve caregiver alert.") from exc

    def update_caregiver_alert_status(
        self,
        alert_id: str,
        alert_status: str,
    ) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_CAREGIVER_ALERTS)
                .update({"alert_status": alert_status})
                .eq("id", alert_id)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to update caregiver_alert id=%s", alert_id)
            raise SupabaseOperationError("Failed to update caregiver alert.") from exc

    def get_caregiver_alert_by_forecast_id(self, forecast_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_CAREGIVER_ALERTS)
                .select("*")
                .eq("forecast_id", forecast_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to lookup caregiver_alert by forecast_id=%s", forecast_id)
            raise SupabaseOperationError("Failed to check existing forecast caregiver alerts.") from exc

    # ------------------------------------------------------------------
    # seizure_forecasts CRUD
    # ------------------------------------------------------------------
    def create_seizure_forecast(self, forecast_data: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": forecast_data.get("id") or str(uuid.uuid4()),
            "created_at": forecast_data.get("created_at") or utc_now_iso(),
            **forecast_data,
        }
        try:
            resp = self.client.table(TABLE_SEIZURE_FORECASTS).insert(record).execute()
            rows = getattr(resp, "data", None) or [record]
            return rows[0]
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to insert seizure_forecasts record")
            raise SupabaseOperationError("Failed to save seizure forecast.") from exc

    def get_seizure_forecast(self, forecast_id: str) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_SEIZURE_FORECASTS)
                .select("*")
                .eq("id", forecast_id)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch seizure_forecast id=%s", forecast_id)
            raise SupabaseOperationError("Failed to retrieve seizure forecast.") from exc

    def list_seizure_forecasts(
        self,
        *,
        session_id: str | None = None,
        patient_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        try:
            query = self.client.table(TABLE_SEIZURE_FORECASTS).select("*")
            if session_id:
                query = query.eq("session_id", session_id)
            if patient_id:
                query = query.eq("patient_id", patient_id)
            resp = query.order("created_at", desc=True).limit(limit).execute()
            return list(getattr(resp, "data", None) or [])
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to list seizure_forecasts")
            raise SupabaseOperationError("Failed to retrieve seizure forecast history.") from exc

    # ------------------------------------------------------------------
    # model_performance_metrics CRUD
    # ------------------------------------------------------------------
    def create_model_performance_metric(self, metrics_data: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": metrics_data.get("id") or str(uuid.uuid4()),
            "created_at": metrics_data.get("created_at") or utc_now_iso(),
            **metrics_data,
        }
        try:
            resp = self.client.table(TABLE_MODEL_METRICS).insert(record).execute()
            rows = getattr(resp, "data", None) or [record]
            return rows[0]
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to insert model_performance_metrics")
            raise SupabaseOperationError("Failed to save model performance metrics.") from exc

    def get_latest_model_performance_metrics(self) -> dict[str, Any] | None:
        try:
            resp = (
                self.client.table(TABLE_MODEL_METRICS)
                .select("*")
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            return rows[0] if rows else None
        except SupabaseConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to fetch model_performance_metrics")
            raise SupabaseOperationError("Failed to retrieve model performance metrics.") from exc


_default_repository: SupabaseRepository | None = None


def get_repository() -> SupabaseRepository:
    """FastAPI dependency returning the singleton SupabaseRepository."""
    global _default_repository
    if _default_repository is None:
        _default_repository = SupabaseRepository()
    return _default_repository
