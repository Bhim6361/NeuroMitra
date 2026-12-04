"""Overview page — Unified NeuroMitra Command Center."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nm_streamlit.api_client import BackendApiError, dispatch_alert
from nm_streamlit.demo_data import DEMO_MODELS, DEMO_SEGMENTS
from nm_streamlit.eeg_component import render_eeg_waveform_viewer
from nm_streamlit.state import (
    append_alert,
    get_active_metrics,
    get_active_segment,
)
from nm_streamlit.ui_components import (
    render_classification_hero_header,
    render_peak_cards,
    render_supporting_metric_cards,
    render_two_hour_risk_card,
)

segment = get_active_segment()
metrics = get_active_metrics()

# Command Center Title Row + Segment Selector
title_col, seg_col = st.columns([1.2, 1.0], vertical_alignment="center")
with title_col:
    st.html(
        """
        <div>
          <h1 style="font-family:'Outfit',sans-serif;font-size:32px;line-height:38px;font-weight:700;margin:0;color:#1F1B18;">Command Center</h1>
          <p class="nm-muted" style="margin:2px 0 0 0;">EEG seizure detection, signal-quality screening, and caregiver alerts.</p>
        </div>
        """
    )

with seg_col:
    if st.session_state.nm_data_mode == "backend" and st.session_state.nm_backend_recording:
        segs = st.session_state.nm_backend_recording["segments"]
        seg_labels = [s["name"] for s in segs]
        selected_idx = st.selectbox(
            "Backend recording segment",
            options=list(range(len(seg_labels))),
            format_func=lambda i: seg_labels[i],
            index=min(st.session_state.nm_backend_segment_idx, len(seg_labels) - 1),
            key="overview_backend_seg_select",
        )
        if selected_idx != st.session_state.nm_backend_segment_idx:
            st.session_state.nm_backend_segment_idx = selected_idx
            st.rerun()
        if st.button("Return to Demo Presets", key="overview_back_demo", icon=":material/restart_alt:"):
            st.session_state.nm_data_mode = "demo"
            st.rerun()
    else:
        preset_map = {"Normal": "normal", "Seizure": "seizure", "Uncertain": "uncertain"}
        rev_map = {v: k for k, v in preset_map.items()}
        chosen_label = st.segmented_control(
            "EEG segment preset (Demo Data)",
            options=list(preset_map.keys()),
            default=rev_map.get(st.session_state.nm_demo_segment_key, "Seizure"),
            key="overview_demo_seg_pills",
            width="stretch",
        )
        if chosen_label and preset_map[chosen_label] != st.session_state.nm_demo_segment_key:
            st.session_state.nm_demo_segment_key = preset_map[chosen_label]
            st.rerun()

if st.session_state.nm_last_api_error:
    st.warning(st.session_state.nm_last_api_error, icon=":material/warning:")

# Main 2-Column Bento Grid
left_col, right_col = st.columns([1.0, 1.0], gap="medium", vertical_alignment="top")

with left_col:
    render_classification_hero_header(segment)

    with st.container(horizontal=True):
        if st.button(
            segment["primary_action"],
            key="overview_primary_action",
            icon=":material/notifications_active:",
        ):
            backend_id = None
            if st.session_state.nm_backend_connected:
                try:
                    res = dispatch_alert(
                        st.session_state.nm_api_base_url,
                        {
                            "segment_id": segment["id"],
                            "segment_name": segment["name"],
                            "status": segment["classification"],
                            "confidence": segment.get("confidence"),
                            "model": st.session_state.nm_active_model,
                            "action_type": "CAREGIVER_ALERT",
                            "message": segment["primary_action"],
                        },
                    )
                    if isinstance(res, dict):
                        backend_id = res.get("id") or res.get("alert_id")
                except BackendApiError as exc:
                    st.warning(f"Saved locally only (API sync failed: {exc})")
            append_alert(segment, segment["primary_action"], "Pending Review", backend_id)
            st.success(f"{segment['primary_action']} logged for {segment['name']}.")

        if st.button(
            "Request Review",
            key="overview_request_review",
            icon=":material/rate_review:",
        ):
            append_alert(segment, "Queued for clinician review", "Needs Review")
            st.info(f"{segment['name']} queued in Caregiver Alerts.")

    render_eeg_waveform_viewer(segment, key="overview_eeg_viewer")

with right_col:
    sr = int(segment.get("signal", {}).get("samplingRate", 256))
    render_peak_cards(metrics, sampling_rate=sr)
    st.space("small")
    render_supporting_metric_cards(metrics)

# 2-Hour Seizure Risk Summary Card (strictly Unavailable until validated model exists)
render_two_hour_risk_card(
    st.session_state.nm_two_hour_risk,
    is_demo_data=bool(segment.get("is_demo", True)),
)

# Quick Caregiver Alert Log Preview
with st.expander(
    f"Caregiver Alert Log ({len(st.session_state.nm_alerts)} entries)",
    expanded=False,
):
    alert_df = pd.DataFrame(
        [
            {
                "Time": a["timestamp"],
                "Segment": a["segment_name"],
                "Source": a["source"],
                "Model": a["model_label"],
                "Status": a["classification"],
                "Review": a["review_status"],
            }
            for a in st.session_state.nm_alerts
        ]
    )
    st.dataframe(
        alert_df,
        width="stretch",
        hide_index=True,
        alt="Recent caregiver alerts and review statuses",
    )
