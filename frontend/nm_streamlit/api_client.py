"""FastAPI REST client layer for the NeuroMitra Streamlit frontend.

All endpoint paths and expected response keys are centralized in
``API_ENDPOINTS`` and ``RESPONSE_SCHEMA_PLACEHOLDERS`` so they can be
adjusted in one place once the backend team finalizes the FastAPI contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import requests

DEFAULT_API_BASE_URL = "http://localhost:8000"

# =============================================================================
# [BACKEND PLACEHOLDERS] — Provided by Backend / ML Team
# Do not invent backend endpoints; update these paths when FastAPI routes are ready.
# =============================================================================
API_ENDPOINTS: dict[str, str] = {
    "health": "/api/health",
    "analyze": "/api/analyze",
    "predict": "/api/predict",
    "metrics": "/api/metrics",
    "alerts": "/api/alerts",
    "review_alert": "/api/alerts/{alert_id}/review",
    "two_hour_risk": "/api/risk-forecast",
}

RESPONSE_SCHEMA_PLACEHOLDERS: dict[str, str] = {
    "recording_id": "recording_id",
    "filename": "filename",
    "patient_id": "patient_id",
    "sampling_rate_hz": "sampling_rate_hz",
    "duration_sec": "duration_sec",
    "channels": "channels",
    "segments": "segments",
    "metrics": "metrics",
    "status": "status",
    "confidence": "confidence",
    "signal_quality_pass": "signal_quality_pass",
    "quality_status": "quality_status",
    "description": "description",
    "highlight_range": "highlight_range",
    "signals": "signals",
    "model_predictions": "model_predictions",
    # 2-hour forecast fields (must come from a validated forecasting model)
    "risk_score": "risk_score",
    "risk_status": "status",
    "prediction_timestamp": "prediction_timestamp",
    "eeg_timestamp": "eeg_timestamp",
    "is_validated_model": "is_validated_model",
}


class BackendApiError(Exception):
    """Raised when the FastAPI backend returns an HTTP or network error."""

    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class HealthStatus:
    connected: bool
    message: str
    service: str = "offline"
    models: list[str] | None = None


def _clean_base_url(base_url: str) -> str:
    return (base_url or DEFAULT_API_BASE_URL).strip().rstrip("/")


def normalize_classification(raw_status: Any) -> str:
    upper = str(raw_status or "UNCERTAIN").strip().upper()
    if any(tok in upper for tok in ("SEIZURE", "ICTAL", "ALERT")) or upper == "1":
        return "SEIZURE ALERT"
    if any(tok in upper for tok in ("NORMAL", "INTERICTAL", "NON_SEIZURE")) or upper == "0":
        return "NORMAL"
    return "UNCERTAIN"


def format_confidence_percent(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num <= 1.0:
        num *= 100.0
    return round(num, 1)


def _request_json(
    method: str,
    base_url: str,
    path: str,
    *,
    timeout: float = 10.0,
    **kwargs: Any,
) -> Any:
    url = f"{_clean_base_url(base_url)}{path}"
    try:
        resp = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise BackendApiError(f"Network error reaching {url}: {exc}") from exc

    content_type = resp.headers.get("content-type", "")
    payload: Any
    if "application/json" in content_type:
        payload = resp.json()
    else:
        payload = resp.text

    if not resp.ok:
        detail = (
            payload.get("detail") or payload.get("message")
            if isinstance(payload, dict)
            else str(payload)
        )
        raise BackendApiError(
            f"HTTP {resp.status_code}: {detail or resp.reason}",
            status_code=resp.status_code,
        )
    return payload


def check_health(base_url: str) -> HealthStatus:
    try:
        data = _request_json("GET", base_url, API_ENDPOINTS["health"], timeout=3.5)
        service = data.get("service", "FastAPI") if isinstance(data, dict) else "FastAPI"
        status = data.get("status", "ok") if isinstance(data, dict) else "ok"
        models = data.get("models") if isinstance(data, dict) else None
        return HealthStatus(
            connected=True,
            message=f"Connected ({service} · {status})",
            service=str(service),
            models=models if isinstance(models, list) else None,
        )
    except BackendApiError as exc:
        return HealthStatus(connected=False, message=str(exc))


def _normalize_segment(
    raw: dict[str, Any],
    idx: int,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    f = RESPONSE_SCHEMA_PLACEHOLDERS
    sr = int(raw.get(f["sampling_rate_hz"]) or defaults["sampling_rate_hz"] or 256)
    channels_raw = raw.get(f["channels"]) or defaults["channels"]

    raw_signals = raw.get(f["signals"])
    if raw_signals is None:
        raw_signals = raw.get("eeg_data")

    signals: list[list[float]] = []
    channel_names: list[str] = list(channels_raw)

    if isinstance(raw_signals, dict):
        channel_names = [str(k) for k, v in raw_signals.items() if isinstance(v, list)]
        signals = [[float(x) for x in raw_signals[k]] for k in channel_names]
    elif isinstance(raw_signals, list) and len(raw_signals) > 0:
        if isinstance(raw_signals[0], list):
            signals = [[float(x) for x in ch] for ch in raw_signals]
        else:
            signals = [[float(x) for x in raw_signals]]

    sample_count = len(signals[0]) if signals else 0
    inferred_dur = (sample_count / sr) if sample_count > 0 else 10.0
    start_sec = float(raw.get("start_sec", idx * 10.0))
    duration_sec = float(
        raw.get(f["duration_sec"])
        or defaults.get("duration_sec")
        or inferred_dur
        or 10.0
    )
    end_sec = float(raw.get("end_sec", start_sec + duration_sec))

    preds: dict[str, dict[str, Any]] = {}
    raw_preds = raw.get(f["model_predictions"])
    if isinstance(raw_preds, dict):
        for model_key in ("cnn", "rf"):
            if model_key in raw_preds and isinstance(raw_preds[model_key], dict):
                preds[model_key] = {
                    "classification": normalize_classification(
                        raw_preds[model_key].get(f["status"])
                    ),
                    "confidence": format_confidence_percent(
                        raw_preds[model_key].get(f["confidence"])
                    ),
                }

    active_model = str(raw.get("model") or defaults["active_model"])
    fallback_cls = normalize_classification(
        raw.get(f["status"]) or raw.get("prediction") or raw.get("label")
    )
    fallback_conf = format_confidence_percent(
        raw.get(f["confidence"]) or raw.get("probability") or raw.get("score")
    )
    if active_model not in preds and fallback_conf is not None:
        preds[active_model] = {
            "classification": fallback_cls,
            "confidence": fallback_conf,
        }

    gate_label = "N/A"
    sq = raw.get(f["signal_quality_pass"])
    if isinstance(sq, (int, float)):
        pct = sq * 100.0 if sq <= 1.0 else float(sq)
        tag = raw.get(f["quality_status"]) or ("Pass" if pct >= 70 else "Low")
        gate_label = f"{pct:.1f}% {tag}"
    elif raw.get(f["quality_status"]):
        gate_label = str(raw[f["quality_status"]])

    hl = raw.get(f["highlight_range"])
    highlight_windows: list[dict[str, Any]] = []
    if isinstance(hl, list) and len(hl) == 2:
        hl_type = "seizure" if fallback_cls == "SEIZURE ALERT" else "uncertain"
        highlight_windows = [
            {
                "startSec": float(hl[0]),
                "endSec": float(hl[1]),
                "type": hl_type,
                "label": fallback_cls,
            }
        ]

    ch_objs = [
        {
            "name": channel_names[i] if i < len(channel_names) else f"Ch {i + 1}",
            "samples": ch_samples,
        }
        for i, ch_samples in enumerate(signals)
    ]

    def _fmt_mmss(sec: float) -> str:
        m = int(sec // 60)
        s = int(sec % 60)
        return f"{m:02d}:{s:02d}"

    return {
        "id": str(raw.get("segment_id") or f"seg_{idx + 1}"),
        "name": str(raw.get("label") or f"Segment #{idx + 1:02d}"),
        "classification": fallback_cls,
        "desc": str(
            raw.get(f["description"])
            or f"Backend inference completed for segment {idx + 1}."
        ),
        "confidence_by_model": {
            k: v["confidence"] for k, v in preds.items() if v["confidence"] is not None
        },
        "classification_by_model": {
            k: v["classification"] for k, v in preds.items()
        },
        "gate_label": gate_label,
        "window_label": str(
            raw.get("window_label") or f"{_fmt_mmss(start_sec)}–{_fmt_mmss(end_sec)}s"
        ),
        "primary_action": (
            "Notify Caregiver"
            if fallback_cls == "SEIZURE ALERT"
            else (
                "Request Human Review"
                if fallback_cls == "UNCERTAIN"
                else "Test Caregiver Alert"
            )
        ),
        "signal": {
            "samplingRate": sr,
            "durationSec": max(duration_sec, 1.0),
            "highlightWindows": highlight_windows,
            "channels": ch_objs,
        },
    }


def analyze_eeg_file(
    base_url: str,
    file_name: str,
    file_bytes: bytes,
    model_key: str,
    patient_id: str = "",
) -> dict[str, Any]:
    data_fields = {"model": model_key}
    if patient_id.strip():
        data_fields["patient_id"] = patient_id.strip()

    raw = _request_json(
        "POST",
        base_url,
        API_ENDPOINTS["analyze"],
        timeout=60.0,
        files={"file": (file_name, file_bytes)},
        data=data_fields,
    )
    if not isinstance(raw, dict):
        raise BackendApiError("Unexpected non-JSON response from /api/analyze.")

    defaults = {
        "sampling_rate_hz": int(raw.get("sampling_rate_hz") or 256),
        "duration_sec": float(raw.get("duration_sec") or 0.0),
        "channels": raw.get("channels") or ["Fp1-F7", "F7-T7", "T7-P7", "P7-O1"],
        "active_model": raw.get("active_model") or model_key,
    }
    raw_segments = raw.get("segments")
    if not isinstance(raw_segments, list) or len(raw_segments) == 0:
        raw_segments = [raw]

    segments = [
        _normalize_segment(seg, i, defaults) for i, seg in enumerate(raw_segments)
    ]
    return {
        "recording_id": str(raw.get("recording_id") or "rec_live"),
        "filename": str(raw.get("filename") or file_name),
        "patient_id": str(raw.get("patient_id") or patient_id or "Unknown"),
        "eeg_timestamp": raw.get("eeg_timestamp"),
        "segments": segments,
        "metrics": raw.get("metrics"),
    }


def predict_segment_model(
    base_url: str,
    recording_id: str,
    segment_id: str,
    model_key: str,
) -> dict[str, Any]:
    raw = _request_json(
        "POST",
        base_url,
        API_ENDPOINTS["predict"],
        timeout=20.0,
        json={
            "recording_id": recording_id,
            "segment_id": segment_id,
            "model": model_key,
        },
    )
    if not isinstance(raw, dict):
        raise BackendApiError("Unexpected response from /api/predict.")
    return {
        "classification": normalize_classification(
            raw.get("status") or raw.get("prediction")
        ),
        "confidence": format_confidence_percent(
            raw.get("confidence") or raw.get("probability")
        ),
        "description": raw.get("description"),
        "metrics": raw.get("metrics"),
    }


def fetch_metrics(base_url: str) -> dict[str, Any] | None:
    try:
        data = _request_json("GET", base_url, API_ENDPOINTS["metrics"], timeout=4.0)
        if isinstance(data, dict) and ("cnn" in data or "rf" in data):
            return data
    except BackendApiError:
        return None
    return None


def fetch_alerts(base_url: str) -> list[dict[str, Any]] | None:
    try:
        data = _request_json("GET", base_url, API_ENDPOINTS["alerts"], timeout=4.0)
        items = data.get("alerts") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return None
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            conf_val = format_confidence_percent(item.get("confidence"))
            normalized.append(
                {
                    "id": f"api-{item.get('id', idx)}",
                    "backend_id": item.get("id") or item.get("alert_id"),
                    "timestamp": str(item.get("timestamp") or "--:--:--")[-8:],
                    "segment_name": str(
                        item.get("segment_name") or item.get("segment_id") or "EEG Segment"
                    ),
                    "source": str(
                        item.get("filename") or item.get("recording_id") or "Backend API"
                    ),
                    "model_label": (
                        "Random Forest"
                        if item.get("model") == "rf"
                        else "Compact CNN"
                    ),
                    "confidence": f"{conf_val:.1f}%" if conf_val is not None else "—",
                    "classification": normalize_classification(item.get("status")),
                    "dispatch_status": str(
                        item.get("message") or item.get("action") or "Logged"
                    ),
                    "review_status": str(
                        item.get("review_status") or "Pending Review"
                    ),
                    "review_note": str(item.get("review_note") or ""),
                }
            )
        return normalized
    except BackendApiError:
        return None


def dispatch_alert(base_url: str, payload: dict[str, Any]) -> Any:
    return _request_json(
        "POST",
        base_url,
        API_ENDPOINTS["alerts"],
        timeout=6.0,
        json=payload,
    )


def submit_alert_review(
    base_url: str,
    alert_id: Any,
    review_status: str,
    review_note: str = "",
) -> Any:
    path = API_ENDPOINTS["review_alert"].format(alert_id=alert_id)
    return _request_json(
        "PATCH",
        base_url,
        path,
        timeout=6.0,
        json={"review_status": review_status, "review_note": review_note},
    )


def fetch_two_hour_risk(
    base_url: str,
    patient_id: str = "",
    model_key: str = "cnn",
) -> dict[str, Any]:
    """Fetch 2-hour seizure risk from a validated backend forecasting model.

    Medical Safety Rule:
    Unless the backend explicitly returns ``is_validated_model: true`` alongside a
    valid forecast payload, this returns ``state = 'unavailable'`` and displays
    ``"Unavailable"``. Current-window classifier outputs are NEVER reused as
    2-hour risk predictions.
    """
    params = {"model": model_key}
    if patient_id.strip():
        params["patient_id"] = patient_id.strip()

    raw = _request_json(
        "GET",
        base_url,
        API_ENDPOINTS["two_hour_risk"],
        timeout=6.0,
        params=params,
    )
    if not isinstance(raw, dict):
        return {
            "state": "unavailable",
            "status_label": "Unavailable",
            "risk_score": None,
            "prediction_timestamp": None,
            "eeg_timestamp": None,
            "reason": "Forecast endpoint returned an invalid payload.",
        }

    if raw.get(RESPONSE_SCHEMA_PLACEHOLDERS["is_validated_model"]) is not True:
        return {
            "state": "unavailable",
            "status_label": "Unavailable",
            "risk_score": None,
            "prediction_timestamp": raw.get("prediction_timestamp"),
            "eeg_timestamp": raw.get("eeg_timestamp"),
            "reason": (
                "No validated 2-hour forecasting model is registered on the backend yet. "
                "Current-window seizure classification is not used for 2-hour forecasting."
            ),
        }

    score = format_confidence_percent(raw.get(RESPONSE_SCHEMA_PLACEHOLDERS["risk_score"]))
    return {
        "state": "ready",
        "status_label": str(
            raw.get(RESPONSE_SCHEMA_PLACEHOLDERS["risk_status"]) or "Available"
        ),
        "risk_score": score,
        "prediction_timestamp": raw.get(
            RESPONSE_SCHEMA_PLACEHOLDERS["prediction_timestamp"]
        ),
        "eeg_timestamp": raw.get(RESPONSE_SCHEMA_PLACEHOLDERS["eeg_timestamp"]),
        "reason": str(raw.get("summary") or "Validated 2-hour forecasting model output."),
    }
