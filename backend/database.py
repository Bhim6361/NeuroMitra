"""Persistent SQLite database layer and password security for NeuroMitra."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "neuromitra.db"
PBKDF2_ITERATIONS = 200_000
REGISTERABLE_ROLES = {"Caregiver", "Researcher"}


def get_db_path() -> Path:
    """Resolve the database path from NEUROMITRA_DB_PATH or default."""
    raw = os.getenv("NEUROMITRA_DB_PATH", "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (BASE_DIR / p)
    return DEFAULT_DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        expected = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            iterations,
        )
        return hmac.compare_digest(expected.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory and foreign keys enabled."""
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> Path:
    """Create tables if needed and seed baseline demo user/patient/caregiver."""
    target = db_path or get_db_path()
    with get_connection(target) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Clinician',
                email TEXT DEFAULT '',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_code TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                age INTEGER,
                sex TEXT DEFAULT 'Unspecified',
                diagnosis_notes TEXT DEFAULT '',
                baseline_sfreq REAL DEFAULT 256.0,
                owner_username TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS caregivers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                relationship TEXT DEFAULT 'Family Caregiver',
                phone TEXT DEFAULT '',
                email TEXT DEFAULT '',
                whatsapp TEXT DEFAULT '',
                preferred_channel TEXT DEFAULT 'Local Demo Log',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patient_caregivers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                caregiver_id INTEGER NOT NULL,
                is_primary INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(patient_id, caregiver_id),
                FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE,
                FOREIGN KEY (caregiver_id) REFERENCES caregivers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS eeg_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER,
                filename TEXT NOT NULL,
                file_format TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                sampling_rate REAL NOT NULL,
                channels_json TEXT NOT NULL,
                selected_channels_json TEXT NOT NULL,
                num_samples INTEGER NOT NULL,
                missing_count INTEGER NOT NULL DEFAULT 0,
                missing_strategy TEXT NOT NULL DEFAULT 'linear',
                uploaded_by TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                upload_id INTEGER,
                patient_id INTEGER,
                model_mode TEXT NOT NULL,
                model_name TEXT NOT NULL,
                overall_status TEXT NOT NULL,
                overall_probability REAL,
                quality_score REAL NOT NULL,
                total_windows INTEGER NOT NULL,
                normal_windows INTEGER NOT NULL DEFAULT 0,
                seizure_windows INTEGER NOT NULL DEFAULT 0,
                uncertain_windows INTEGER NOT NULL DEFAULT 0,
                preprocessing_json TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                created_by TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (upload_id) REFERENCES eeg_uploads(id) ON DELETE SET NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS prediction_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                segment_index INTEGER NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                category TEXT NOT NULL,
                probability REAL,
                quality_score REAL NOT NULL,
                quality_issues_json TEXT NOT NULL,
                features_json TEXT NOT NULL,
                human_review_status TEXT DEFAULT 'Pending',
                human_review_note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES analysis_records(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER,
                analysis_id INTEGER,
                prediction_id INTEGER,
                segment_label TEXT NOT NULL,
                category TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Active',
                notification_channel TEXT NOT NULL DEFAULT 'Local Demo Log',
                notification_status TEXT NOT NULL DEFAULT 'Local Demonstration Mode',
                probability REAL,
                quality_score REAL,
                event_details TEXT NOT NULL DEFAULT '',
                source_key TEXT,
                acknowledged_by TEXT DEFAULT '',
                acknowledged_at TEXT DEFAULT '',
                acknowledgement_note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE SET NULL,
                FOREIGN KEY (analysis_id) REFERENCES analysis_records(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )

        alert_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(alerts)").fetchall()
        }
        for column, definition in (
            ("probability", "REAL"),
            ("quality_score", "REAL"),
            ("event_details", "TEXT NOT NULL DEFAULT ''"),
            ("source_key", "TEXT"),
        ):
            if column not in alert_columns:
                conn.execute(f"ALTER TABLE alerts ADD COLUMN {column} {definition}")
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_source_key
            ON alerts(source_key) WHERE source_key IS NOT NULL AND source_key <> ''
            """
        )

        # Local demo access is opt-out; deployments should disable it and provision an Admin.
        demo_mode = os.getenv("NEUROMITRA_DEMO_MODE", "true").strip().lower() in {
            "1", "true", "yes", "on"
        }
        demo_user = conn.execute(
            "SELECT id FROM users WHERE username = ?", ("demo",)
        ).fetchone()
        if demo_mode and demo_user is None:
            conn.execute(
                """
                INSERT INTO users (username, full_name, role, email, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "demo",
                    "Demo Clinician",
                    "Admin",
                    "demo@neuromitra.local",
                    hash_password("neuromitra2026"),
                    _utc_now(),
                ),
            )

        admin_username = os.getenv("NEUROMITRA_ADMIN_USERNAME", "").strip()
        admin_password = os.getenv("NEUROMITRA_ADMIN_PASSWORD", "")
        if bool(admin_username) != bool(admin_password):
            raise ValueError(
                "Set both NEUROMITRA_ADMIN_USERNAME and NEUROMITRA_ADMIN_PASSWORD to bootstrap an Admin."
            )
        if admin_username:
            if len(admin_password) < 12:
                raise ValueError("NEUROMITRA_ADMIN_PASSWORD must contain at least 12 characters.")
            admin_user = conn.execute(
                "SELECT id FROM users WHERE username = ?", (admin_username,)
            ).fetchone()
            if admin_user is None:
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, role, email, password_hash, created_at)
                    VALUES (?, ?, 'Admin', '', ?, ?)
                    """,
                    (
                        admin_username,
                        admin_username,
                        hash_password(admin_password),
                        _utc_now(),
                    ),
                )
            else:
                conn.execute(
                    "UPDATE users SET role = 'Admin' WHERE username = ?",
                    (admin_username,),
                )

        # Seed initial patient & caregiver if none exist
        p_count = conn.execute("SELECT COUNT(*) AS cnt FROM patients").fetchone()["cnt"]
        if p_count == 0:
            cur = conn.execute(
                """
                INSERT INTO patients (patient_code, full_name, age, sex, diagnosis_notes, baseline_sfreq, owner_username, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "CHB01",
                    "Demo Patient (chb01)",
                    11,
                    "Female",
                    "Reference demonstration profile aligned with CHB-MIT monitoring template.",
                    256.0,
                    "demo",
                    _utc_now(),
                ),
            )
            patient_id = cur.lastrowid
            c_cur = conn.execute(
                """
                INSERT INTO caregivers (full_name, relationship, phone, email, whatsapp, preferred_channel, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "Primary Caregiver (Demo)",
                    "Parent / Guardian",
                    "+1-555-0100",
                    "caregiver@neuromitra.local",
                    "+1-555-0100",
                    "Local Demo Log",
                    _utc_now(),
                ),
            )
            caregiver_id = c_cur.lastrowid
            conn.execute(
                """
                INSERT INTO patient_caregivers (patient_id, caregiver_id, is_primary, created_at)
                VALUES (?, ?, 1, ?)
                """,
                (patient_id, caregiver_id, _utc_now()),
            )

        # Seed default threshold/sampling settings
        defaults = {
            "seizure_threshold": "0.50",
            "uncertain_margin": "0.10",
            "default_sampling_rate": "256",
            "bandpass_low_hz": "0.5",
            "bandpass_high_hz": "45.0",
            "notch_hz": "50.0",
        }
        for k, v in defaults.items():
            conn.execute(
                """
                INSERT OR IGNORE INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                """,
                (k, v, _utc_now()),
            )
    return target


# ---------------------------------------------------------------------------
# User Authentication
# ---------------------------------------------------------------------------

def register_user(
    username: str,
    password: str,
    full_name: str,
    role: str = "Clinician",
    email: str = "",
    db_path: Path | None = None,
) -> tuple[bool, str]:
    """Register a new user with a salted PBKDF2 password hash."""
    cleaned_user = username.strip()
    if len(cleaned_user) < 3:
        return False, "Username must be at least 3 characters long."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not full_name.strip():
        return False, "Full name is required."
    if role not in REGISTERABLE_ROLES:
        return False, "Choose the Caregiver or Researcher role. Admin accounts must be provisioned."

    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE lower(username) = lower(?)",
            (cleaned_user,),
        ).fetchone()
        if existing is not None:
            return False, f"Username '{cleaned_user}' is already registered."

        conn.execute(
            """
            INSERT INTO users (username, full_name, role, email, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                cleaned_user,
                full_name.strip(),
                role,
                email.strip(),
                hash_password(password),
                _utc_now(),
            ),
        )
    return True, f"Account '{cleaned_user}' created successfully."


def authenticate_user(
    username: str,
    password: str,
    db_path: Path | None = None,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Authenticate username/password against the database."""
    cleaned_user = username.strip()
    if not cleaned_user or not password:
        return False, None, "Please enter both username and password."

    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, full_name, role, email, password_hash, created_at FROM users WHERE username = ?",
            (cleaned_user,),
        ).fetchone()

    if row is None or not verify_password(password, row["password_hash"]):
        return False, None, "Invalid username or password."

    user_dict = {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": {
            "Clinician (Demo)": "Admin",
            "Clinician": "Researcher",
        }.get(row["role"], row["role"]),
        "email": row["email"],
        "created_at": row["created_at"],
    }
    return True, user_dict, "Authenticated"


# ---------------------------------------------------------------------------
# Patients & Caregivers
# ---------------------------------------------------------------------------

def list_patients(db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM patients ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def create_patient(
    patient_code: str,
    full_name: str,
    age: int | None,
    sex: str,
    diagnosis_notes: str,
    baseline_sfreq: float = 256.0,
    owner_username: str = "",
    db_path: Path | None = None,
) -> tuple[bool, int | None, str]:
    code = patient_code.strip().upper()
    if not code or not full_name.strip():
        return False, None, "Patient ID/code and full name are required."

    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM patients WHERE upper(patient_code) = ?", (code,)
        ).fetchone()
        if existing is not None:
            return False, None, f"Patient code '{code}' already exists."

        cur = conn.execute(
            """
            INSERT INTO patients (patient_code, full_name, age, sex, diagnosis_notes, baseline_sfreq, owner_username, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                code,
                full_name.strip(),
                age,
                sex,
                diagnosis_notes.strip(),
                float(baseline_sfreq),
                owner_username,
                _utc_now(),
            ),
        )
        return True, cur.lastrowid, f"Patient '{code}' registered."


def update_patient(
    patient_id: int,
    full_name: str,
    age: int | None,
    sex: str,
    diagnosis_notes: str,
    baseline_sfreq: float,
    db_path: Path | None = None,
) -> bool:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE patients
            SET full_name = ?, age = ?, sex = ?, diagnosis_notes = ?, baseline_sfreq = ?
            WHERE id = ?
            """,
            (full_name.strip(), age, sex, diagnosis_notes.strip(), float(baseline_sfreq), patient_id),
        )
    return True


def list_caregivers(db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM caregivers ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def create_caregiver(
    full_name: str,
    relationship: str,
    phone: str,
    email: str,
    whatsapp: str,
    preferred_channel: str,
    db_path: Path | None = None,
) -> tuple[bool, int | None, str]:
    if not full_name.strip():
        return False, None, "Caregiver name is required."
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO caregivers (full_name, relationship, phone, email, whatsapp, preferred_channel, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                full_name.strip(),
                relationship.strip() or "Caregiver",
                phone.strip(),
                email.strip(),
                whatsapp.strip(),
                preferred_channel,
                _utc_now(),
            ),
        )
        return True, cur.lastrowid, f"Caregiver '{full_name.strip()}' registered."


def link_patient_caregiver(
    patient_id: int,
    caregiver_id: int,
    is_primary: bool = True,
    db_path: Path | None = None,
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if is_primary:
            conn.execute(
                "UPDATE patient_caregivers SET is_primary = 0 WHERE patient_id = ?",
                (patient_id,),
            )
        conn.execute(
            """
            INSERT INTO patient_caregivers (patient_id, caregiver_id, is_primary, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(patient_id, caregiver_id) DO UPDATE SET is_primary = excluded.is_primary
            """,
            (patient_id, caregiver_id, 1 if is_primary else 0, _utc_now()),
        )


def get_caregivers_for_patient(patient_id: int, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.*, pc.is_primary
            FROM caregivers c
            JOIN patient_caregivers pc ON pc.caregiver_id = c.id
            WHERE pc.patient_id = ?
            ORDER BY pc.is_primary DESC, c.id ASC
            """,
            (patient_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# EEG Uploads, Analysis Records, Segment Predictions
# ---------------------------------------------------------------------------

def save_eeg_upload(
    *,
    patient_id: int | None,
    filename: str,
    file_format: str,
    storage_path: str,
    sampling_rate: float,
    channels: list[str],
    selected_channels: list[str],
    num_samples: int,
    missing_count: int,
    missing_strategy: str,
    uploaded_by: str,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO eeg_uploads (
                patient_id, filename, file_format, storage_path, sampling_rate,
                channels_json, selected_channels_json, num_samples, missing_count,
                missing_strategy, uploaded_by, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                filename,
                file_format,
                storage_path,
                float(sampling_rate),
                json.dumps(channels),
                json.dumps(selected_channels),
                int(num_samples),
                int(missing_count),
                missing_strategy,
                uploaded_by,
                _utc_now(),
            ),
        )
        return int(cur.lastrowid)


def list_eeg_uploads(patient_id: int | None = None, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if patient_id is not None:
            rows = conn.execute(
                """
                SELECT u.*, p.patient_code, p.full_name AS patient_name
                FROM eeg_uploads u
                LEFT JOIN patients p ON p.id = u.patient_id
                WHERE u.patient_id = ?
                ORDER BY u.id DESC
                """,
                (patient_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT u.*, p.patient_code, p.full_name AS patient_name
                FROM eeg_uploads u
                LEFT JOIN patients p ON p.id = u.patient_id
                ORDER BY u.id DESC
                """
            ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["channels"] = json.loads(item["channels_json"])
        item["selected_channels"] = json.loads(item["selected_channels_json"])
        result.append(item)
    return result


def save_analysis_record(
    *,
    upload_id: int | None,
    patient_id: int | None,
    model_mode: str,
    model_name: str,
    overall_status: str,
    overall_probability: float | None,
    quality_score: float,
    total_windows: int,
    normal_windows: int,
    seizure_windows: int,
    uncertain_windows: int,
    preprocessing_config: dict[str, Any],
    summary_text: str,
    segments: list[dict[str, Any]],
    created_by: str,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    now = _utc_now()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_records (
                upload_id, patient_id, model_mode, model_name, overall_status,
                overall_probability, quality_score, total_windows, normal_windows,
                seizure_windows, uncertain_windows, preprocessing_json, summary_text,
                created_by, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                upload_id,
                patient_id,
                model_mode,
                model_name,
                overall_status,
                overall_probability,
                float(quality_score),
                int(total_windows),
                int(normal_windows),
                int(seizure_windows),
                int(uncertain_windows),
                json.dumps(preprocessing_config),
                summary_text,
                created_by,
                now,
            ),
        )
        analysis_id = int(cur.lastrowid)

        for seg in segments:
            conn.execute(
                """
                INSERT INTO prediction_results (
                    analysis_id, segment_index, start_sec, end_sec, category,
                    probability, quality_score, quality_issues_json, features_json,
                    human_review_status, human_review_note, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    int(seg["segment_index"]),
                    float(seg["start_sec"]),
                    float(seg["end_sec"]),
                    seg["category"],
                    seg.get("probability"),
                    float(seg["quality_score"]),
                    json.dumps(seg.get("quality_issues", [])),
                    json.dumps(seg.get("features", {})),
                    "Pending" if seg["category"] == "UNCERTAIN" else "Auto",
                    "",
                    now,
                ),
            )
    return analysis_id


def list_analysis_records(patient_id: int | None = None, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if patient_id is not None:
            rows = conn.execute(
                """
                SELECT a.*, p.patient_code, p.full_name AS patient_name, u.filename
                FROM analysis_records a
                LEFT JOIN patients p ON p.id = a.patient_id
                LEFT JOIN eeg_uploads u ON u.id = a.upload_id
                WHERE a.patient_id = ?
                ORDER BY a.id DESC
                """,
                (patient_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT a.*, p.patient_code, p.full_name AS patient_name, u.filename
                FROM analysis_records a
                LEFT JOIN patients p ON p.id = a.patient_id
                LEFT JOIN eeg_uploads u ON u.id = a.upload_id
                ORDER BY a.id DESC
                """
            ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["preprocessing"] = json.loads(item["preprocessing_json"])
        out.append(item)
    return out


def get_prediction_segments(analysis_id: int, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM prediction_results
            WHERE analysis_id = ?
            ORDER BY segment_index ASC
            """,
            (analysis_id,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["quality_issues"] = json.loads(item["quality_issues_json"])
        item["features"] = json.loads(item["features_json"])
        out.append(item)
    return out


def update_segment_human_review(
    prediction_id: int,
    new_category: str,
    review_note: str = "",
    db_path: Path | None = None,
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE prediction_results
            SET human_review_status = ?, human_review_note = ?
            WHERE id = ?
            """,
            (new_category, review_note.strip(), prediction_id),
        )


# ---------------------------------------------------------------------------
# Alerts & Notification Persistence
# ---------------------------------------------------------------------------

def create_alert(
    *,
    patient_id: int | None,
    analysis_id: int | None = None,
    prediction_id: int | None = None,
    segment_label: str,
    category: str,
    severity: str,
    message: str,
    notification_channel: str,
    notification_status: str,
    probability: float | None = None,
    quality_score: float | None = None,
    event_details: str = "",
    source_key: str | None = None,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        values = (
            patient_id,
            analysis_id,
            prediction_id,
            segment_label,
            category,
            severity,
            message,
            notification_channel,
            notification_status,
            probability,
            quality_score,
            event_details,
            source_key,
            _utc_now(),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO alerts (
                patient_id, analysis_id, prediction_id, segment_label, category,
                severity, message, status, notification_channel, notification_status,
                probability, quality_score, event_details, source_key, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'Active', ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        if source_key:
            row = conn.execute(
                "SELECT id FROM alerts WHERE source_key = ?", (source_key,)
            ).fetchone()
            if row is None:
                raise RuntimeError("Alert insert was skipped without a matching source key.")
            return int(row["id"])
        row = conn.execute("SELECT last_insert_rowid() AS id").fetchone()
        return int(row["id"])


def list_alerts(patient_id: int | None = None, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if patient_id is not None:
            rows = conn.execute(
                """
                SELECT al.*, p.patient_code, p.full_name AS patient_name
                FROM alerts al
                LEFT JOIN patients p ON p.id = al.patient_id
                WHERE al.patient_id = ?
                ORDER BY al.id DESC
                """,
                (patient_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT al.*, p.patient_code, p.full_name AS patient_name
                FROM alerts al
                LEFT JOIN patients p ON p.id = al.patient_id
                ORDER BY al.id DESC
                """
            ).fetchall()
    return [dict(r) for r in rows]


def acknowledge_alert(
    alert_id: int,
    acknowledged_by: str,
    note: str = "",
    db_path: Path | None = None,
) -> bool:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE alerts
            SET status = 'Acknowledged',
                acknowledged_by = ?,
                acknowledged_at = ?,
                acknowledgement_note = ?
            WHERE id = ?
            """,
            (acknowledged_by, _utc_now(), note.strip(), alert_id),
        )
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def get_all_settings(db_path: Path | None = None) -> dict[str, str]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    return {r["key"]: r["value"] for r in rows}


def update_settings(updates: dict[str, str], db_path: Path | None = None) -> None:
    init_db(db_path)
    now = _utc_now()
    with get_connection(db_path) as conn:
        for k, v in updates.items():
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (str(k), str(v), now),
            )
