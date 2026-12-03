"""2-Hour Seizure Risk page — strictly displays Unavailable until validated model exists."""

from __future__ import annotations

import streamlit as st

from nm_streamlit.api_client import (
    API_ENDPOINTS,
    BackendApiError,
    check_health,
    fetch_two_hour_risk,
)
from nm_streamlit.state import get_active_segment
from nm_streamlit.ui_components import render_two_hour_risk_card

segment = get_active_segment()
is_demo_data = bool(segment.get("is_demo", True))

st.html(
    """
    <div style="margin-bottom:0.5rem;">
      <h1 style="font-family:'Outfit',sans-serif;font-size:28px;line-height:34px;font-weight:700;margin:0;color:#1F1B18;">2-Hour Seizure Risk</h1>
      <p class="nm-muted" style="margin:2px 0 0 0;">Dedicated forecasting view — displays Unavailable until a validated 2-hour forecasting model is provided by the ML team.</p>
    </div>
    """
)

# Medical Safety Guardrail Callout
st.warning(
    "Current-window seizure classification (NORMAL / SEIZURE ALERT / UNCERTAIN) is NOT a validated 2-hour forecasting model. "
    "Until the ML team supplies a validated 2-hour forecasting model, evaluation metrics, and model artifacts, 2-hour seizure risk remains Unavailable and is never fabricated.",
    title="Critical Medical Safety Requirement",
    icon=":material/health_and_safety:",
)

render_two_hour_risk_card(
    st.session_state.nm_two_hour_risk,
    is_demo_data=is_demo_data,
)

st.space("small")

with st.container(border=True):
    st.subheader("Forecast Backend Check")
    st.caption(
        f"Configured placeholder endpoint: {st.session_state.nm_api_base_url}{API_ENDPOINTS['two_hour_risk']}"
    )

    if st.button(
        "Check Validated 2-Hour Forecast Endpoint",
        key="btn_check_two_hour_risk",
        icon=":material/refresh:",
    ):
        health = check_health(st.session_state.nm_api_base_url)
        st.session_state.nm_backend_connected = health.connected
        st.session_state.nm_backend_status_msg = health.message

        if not health.connected:
            st.session_state.nm_two_hour_risk = {
                "state": "unavailable",
                "status_label": "Unavailable",
                "risk_score": None,
                "prediction_timestamp": None,
                "eeg_timestamp": None,
                "reason": (
                    "Backend API is offline. 2-hour seizure risk remains Unavailable "
                    "and no mock forecast predictions are generated."
                ),
            }
            st.info("Backend offline — 2-hour seizure risk remains Unavailable.")
        else:
            with st.spinner("Checking backend for a validated 2-hour forecasting model..."):
                try:
                    result = fetch_two_hour_risk(
                        st.session_state.nm_api_base_url,
                        patient_id=st.session_state.nm_patient_id,
                        model_key=st.session_state.nm_active_model,
                    )
                    st.session_state.nm_two_hour_risk = result
                except BackendApiError as exc:
                    st.session_state.nm_two_hour_risk = {
                        "state": "error",
                        "status_label": "Unavailable",
                        "risk_score": None,
                        "prediction_timestamp": None,
                        "eeg_timestamp": None,
                        "reason": f"Forecast endpoint unavailable or returned an error ({exc}).",
                    }
        st.rerun()

    st.markdown(
        """
        **Requirements before this page displays a numeric 2-hour risk score:**
        1. Backend exposes a validated forecasting endpoint (currently placeholder `GET /api/risk-forecast`).
        2. Response explicitly confirms `is_validated_model: true` along with `risk_score`, `status`, `prediction_timestamp`, and `eeg_timestamp`.
        3. Evaluation metrics from the ML team are reviewed separately from current-window classification.
        """
    )
