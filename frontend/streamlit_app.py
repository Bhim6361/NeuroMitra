"""NeuroMitra Command Center — Streamlit Entry Point."""

from __future__ import annotations

import streamlit as st

from nm_streamlit.api_client import (
    BackendApiError,
    check_health,
    fetch_alerts,
    fetch_metrics,
    predict_segment_model,
)
from nm_streamlit.demo_data import DEMO_MODELS
from nm_streamlit.state import get_active_segment, init_session_state
from nm_streamlit.styles import inject_neuromitra_styles
from nm_streamlit.ui_components import render_footer, render_top_header_bar

st.set_page_config(
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
inject_neuromitra_styles()

# Define multipage navigation preserving all 5 dashboard views
pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview",
        icon=":material/grid_view:",
        default=True,
        help="Unified NeuroMitra Command Center with live classification, EEG replay, and KPI cards.",
    ),
    st.Page(
        "app_pages/eeg_monitoring.py",
        title="EEG Monitoring",
        icon=":material/show_chart:",
        help="Multi-channel EEG waveform viewer, channel statistics, and recording upload.",
    ),
    st.Page(
        "app_pages/caregiver_alerts.py",
        title="Caregiver Alerts",
        icon=":material/medical_services:",
        help="Dispatch caregiver alerts, review flagged segments, and export alert history.",
    ),
    st.Page(
        "app_pages/model_performance.py",
        title="Model Performance",
        icon=":material/bar_chart:",
        help="Compare Compact CNN and Random Forest sensitivity, false alarms, and detection delay.",
    ),
    st.Page(
        "app_pages/seizure_risk.py",
        title="2-Hour Seizure Risk",
        icon=":material/schedule:",
        help="Experimental 2-hour forecasting view; displays Unavailable until a validated model is provided.",
    ),
]

current_page = st.navigation(pages, position="sidebar")

# Shared Sidebar: Model selection + FastAPI Backend Connection
with st.sidebar:
    st.markdown("### NeuroMitra Controls")

    model_options = {"Compact CNN": "cnn", "Random Forest": "rf"}
    current_label = DEMO_MODELS[st.session_state.nm_active_model]["label"]
    chosen_model_label = st.segmented_control(
        "Active AI Model",
        options=list(model_options.keys()),
        default=current_label,
        key="sidebar_model_selector",
        width="stretch",
    )
    if chosen_model_label and model_options[chosen_model_label] != st.session_state.nm_active_model:
        new_model = model_options[chosen_model_label]
        st.session_state.nm_last_api_error = None
        if st.session_state.nm_data_mode == "backend" and st.session_state.nm_backend_recording:
            rec = st.session_state.nm_backend_recording
            seg = rec["segments"][st.session_state.nm_backend_segment_idx]
            if new_model not in seg.get("confidence_by_model", {}):
                if not st.session_state.nm_backend_connected:
                    st.session_state.nm_last_api_error = (
                        "Backend offline — cannot switch model on uploaded recording."
                    )
                else:
                    try:
                        pred = predict_segment_model(
                            st.session_state.nm_api_base_url,
                            rec["recording_id"],
                            seg["id"],
                            new_model,
                        )
                        if pred["confidence"] is not None:
                            seg["confidence_by_model"][new_model] = pred["confidence"]
                        seg.setdefault("classification_by_model", {})[new_model] = pred["classification"]
                        if pred.get("description"):
                            seg["desc"] = pred["description"]
                        if pred.get("metrics"):
                            st.session_state.nm_backend_metrics = pred["metrics"]
                        st.session_state.nm_active_model = new_model
                    except BackendApiError as exc:
                        st.session_state.nm_last_api_error = f"Model switch failed: {exc}"
            else:
                st.session_state.nm_active_model = new_model
        else:
            st.session_state.nm_active_model = new_model
        st.rerun()

    st.divider()
    st.markdown("### FastAPI Backend")
    api_url = st.text_input(
        "Backend Base URL",
        value=st.session_state.nm_api_base_url,
        key="sidebar_api_url_input",
    )
    st.session_state.nm_api_base_url = api_url.strip().rstrip("/") or "http://localhost:8000"

    if st.button(
        "Test Backend Connection",
        key="sidebar_test_api",
        icon=":material/sync:",
        width="stretch",
    ):
        health = check_health(st.session_state.nm_api_base_url)
        st.session_state.nm_backend_connected = health.connected
        st.session_state.nm_backend_status_msg = health.message
        if health.connected:
            m = fetch_metrics(st.session_state.nm_api_base_url)
            if m:
                st.session_state.nm_backend_metrics = m
            alerts = fetch_alerts(st.session_state.nm_api_base_url)
            if alerts is not None:
                st.session_state.nm_alerts = alerts
        st.rerun()

    if st.session_state.nm_backend_connected:
        st.success(st.session_state.nm_backend_status_msg, icon=":material/cloud_done:")
    else:
        st.warning(st.session_state.nm_backend_status_msg, icon=":material/science:")

    st.caption(
        "Demo Mode uses simulated CHB-MIT waveforms only when the FastAPI backend is offline."
    )

# Shared Top Pill Header + Active Page + Non-Diagnostic Footer
active_segment = get_active_segment()
active_model_label = DEMO_MODELS[st.session_state.nm_active_model]["label"]
render_top_header_bar(active_segment, active_model_label)

current_page.run()

st.space("small")
render_footer()
