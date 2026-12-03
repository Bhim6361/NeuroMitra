"""Session state management and data selectors for NeuroMitra Streamlit."""

from __future__ import annotations

from datetime import datetime
from typing import Any
import streamlit as st

from nm_streamlit.api_client import DEFAULT_API_BASE_URL
from nm_streamlit.demo_data import DEMO_INITIAL_ALERTS, DEMO_MODELS, DEMO_SEGMENTS


def init_session_state() -> None:
    """Initialize all NeuroMitra session state keys once per user session."""
    defaults: dict[str, Any] = {
        "nm_api_base_url": DEFAULT_API_BASE_URL,
        "nm_backend_connected": False,
        "nm_backend_status_msg": "Demo Mode · Backend not connected",
        "nm_data_mode": "demo",  # 'demo' | 'backend'
        "nm_active_model": "cnn",  # 'cnn' | 'rf'
        "nm_demo_segment_key": "seizure",  # 'normal' | 'seizure' | 'uncertain'
        "nm_patient_id": "chb01",
        "nm_backend_recording": None,
        "nm_backend_segment_idx": 0,
        "nm_backend_metrics": None,
        "nm_alerts": [dict(a) for a in DEMO_INITIAL_ALERTS],
        "nm_alert_filter": "All",
        "nm_review_note_target": None,
        "nm_last_api_error": None,
        # 2-Hour Seizure Risk state (strictly Unavailable until validated model exists)
        "nm_two_hour_risk": {
            "state": "unavailable",  # 'unavailable' | 'loading' | 'error' | 'ready'
            "status_label": "Unavailable",
            "risk_score": None,
            "prediction_timestamp": None,
            "eeg_timestamp": None,
            "reason": (
                "No validated 2-hour forecasting model has been provided by the ML team yet. "
                "The current-window seizure classifier is not used for 2-hour forecasting."
            ),
        },
        "nm_playback_playhead": 4.2,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_active_segment() -> dict[str, Any]:
    """Return the active EEG segment (backend recording or clearly labeled demo)."""
    rec = st.session_state.nm_backend_recording
    if st.session_state.nm_data_mode == "backend" and rec and rec.get("segments"):
        idx = int(st.session_state.nm_backend_segment_idx)
        segs = rec["segments"]
        seg = segs[idx] if 0 <= idx < len(segs) else segs[0]
        model_key = st.session_state.nm_active_model
        conf = seg.get("confidence_by_model", {}).get(model_key)
        cls = seg.get("classification_by_model", {}).get(
            model_key, seg["classification"]
        )
        return {
            **seg,
            "classification": cls,
            "confidence": conf,
            "is_demo": False,
            "source_label": rec.get("filename", "Backend Recording"),
            "patient_id": rec.get("patient_id", st.session_state.nm_patient_id),
        }

    demo_key = st.session_state.nm_demo_segment_key
    seg = DEMO_SEGMENTS.get(demo_key, DEMO_SEGMENTS["seizure"])
    model_key = st.session_state.nm_active_model
    conf = seg["confidence_by_model"][model_key]
    return {
        **seg,
        "confidence": conf,
        "is_demo": True,
        "source_label": "Demo Preset (Simulated EEG)",
        "patient_id": "chb01",
    }


def get_active_metrics() -> dict[str, Any]:
    """Return model evaluation metrics for the active model."""
    model_key = st.session_state.nm_active_model
    base = DEMO_MODELS[model_key]
    backend_m = st.session_state.nm_backend_metrics
    if isinstance(backend_m, dict) and isinstance(backend_m.get(model_key), dict):
        bm = backend_m[model_key]
        far = bm.get("false_alarm_rate")
        return {
            "is_demo": False,
            "label": base["label"],
            "tag": "Backend eval",
            "sensitivity": float(bm.get("sensitivity", base["sensitivity"])),
            "sens_sub": str(bm.get("note") or base["sens_sub"]),
            "pass_rate": float(bm.get("clean_signal_pass_rate", base["pass_rate"])),
            "far_sub": f"{far} false alarms / hr" if far is not None else base["far_sub"],
            "delay_sec": float(bm.get("detection_delay_sec", base["delay_sec"])),
            "delay_pill": "Model eval" if model_key == "cnn" else "Baseline",
            "uncertain_rate": float(bm.get("uncertain_rate", base["uncertain_rate"])),
        }

    return {
        "is_demo": True,
        **base,
    }


def append_alert(
    segment: dict[str, Any],
    action_text: str,
    review_status: str = "Pending Review",
    backend_id: Any = None,
) -> None:
    """Prepend a new caregiver alert or review request to session history."""
    model_label = DEMO_MODELS[st.session_state.nm_active_model]["label"]
    conf = segment.get("confidence")
    conf_str = f"{conf:.1f}%" if isinstance(conf, (int, float)) else "—"
    entry = {
        "id": f"alert-{int(datetime.now().timestamp() * 1000)}",
        "backend_id": backend_id,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "segment_name": segment["name"],
        "source": segment.get("source_label", "Demo Preset"),
        "model_label": model_label,
        "confidence": conf_str,
        "classification": segment["classification"],
        "dispatch_status": action_text,
        "review_status": review_status,
        "review_note": "",
    }
    st.session_state.nm_alerts.insert(0, entry)


def update_alert_review(
    alert_id: str,
    new_status: str,
    note: str | None = None,
) -> dict[str, Any] | None:
    """Update human-in-the-loop review status and optional note on an alert."""
    for item in st.session_state.nm_alerts:
        if item["id"] == alert_id:
            item["review_status"] = new_status
            if note is not None and note.strip():
                item["review_note"] = note.strip()
            return item
    return None
