"""EEG Monitoring page — multi-channel replay, signal quality, and file upload."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nm_streamlit.api_client import (
    API_ENDPOINTS,
    BackendApiError,
    analyze_eeg_file,
    check_health,
)
from nm_streamlit.eeg_component import render_eeg_waveform_viewer
from nm_streamlit.state import append_alert, get_active_segment
from nm_streamlit.ui_components import render_classification_hero_header

segment = get_active_segment()

st.html(
    """
    <div style="margin-bottom:0.5rem;">
      <h1 style="font-family:'Outfit',sans-serif;font-size:28px;line-height:34px;font-weight:700;margin:0;color:#1F1B18;">EEG Monitoring</h1>
      <p class="nm-muted" style="margin:2px 0 0 0;">Inspect multi-channel scalp EEG waveforms, signal-quality gating, and upload recordings to FastAPI.</p>
    </div>
    """
)

render_classification_hero_header(segment)
render_eeg_waveform_viewer(segment, key="monitoring_eeg_viewer")

st.space("small")

# Channel Summary Table
channels = segment.get("signal", {}).get("channels", [])
if channels:
    ch_rows = []
    for ch in channels:
        samples = ch.get("samples", [])
        if samples:
            peak_uv = max(abs(float(x)) for x in samples)
            mean_uv = sum(float(x) for x in samples) / len(samples)
        else:
            peak_uv = 0.0
            mean_uv = 0.0
        ch_rows.append(
            {
                "Channel": ch.get("name", "Ch"),
                "Samples": len(samples),
                "Mean (uV)": round(mean_uv, 2),
                "Peak |Amp| (uV)": round(peak_uv, 2),
            }
        )
    st.dataframe(
        pd.DataFrame(ch_rows),
        width="stretch",
        hide_index=True,
        alt="Active EEG channel sample statistics",
    )

st.space("small")

# Upload EEG Recording Section
with st.container(border=True):
    st.subheader("Upload EEG Recording")
    st.caption(
        f"Target endpoint: {st.session_state.nm_api_base_url}{API_ENDPOINTS['analyze']} "
        "(supported formats: .edf, .csv, .npy, .json, .txt)"
    )

    up_col1, up_col2 = st.columns([1.4, 1.0], vertical_alignment="bottom")
    with up_col1:
        uploaded_file = st.file_uploader(
            "Select EEG recording file",
            type=["edf", "csv", "npy", "json", "txt"],
            key="eeg_monitoring_uploader",
        )
    with up_col2:
        patient_id = st.text_input(
            "Patient / Session ID",
            value=st.session_state.nm_patient_id,
            key="monitoring_patient_id_input",
        )
        st.session_state.nm_patient_id = patient_id

        analyze_clicked = st.button(
            "Analyze EEG with Backend",
            key="analyze_eeg_btn",
            icon=":material/play_circle:",
            width="stretch",
        )

    if analyze_clicked:
        if uploaded_file is None:
            st.warning("Select an EEG file (.edf, .csv, .npy, .json, .txt) first.")
        else:
            if not st.session_state.nm_backend_connected:
                health = check_health(st.session_state.nm_api_base_url)
                st.session_state.nm_backend_connected = health.connected
                st.session_state.nm_backend_status_msg = health.message

            if not st.session_state.nm_backend_connected:
                st.error(
                    f"Backend API is unreachable at {st.session_state.nm_api_base_url}. "
                    "Start the FastAPI server before analyzing uploaded EEG files. "
                    "Demo Mode never fabricates predictions for uploaded files."
                )
            else:
                with st.spinner(f"Analyzing {uploaded_file.name}..."):
                    try:
                        rec = analyze_eeg_file(
                            st.session_state.nm_api_base_url,
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            st.session_state.nm_active_model,
                            patient_id=patient_id,
                        )
                        st.session_state.nm_backend_recording = rec
                        st.session_state.nm_backend_segment_idx = 0
                        st.session_state.nm_data_mode = "backend"
                        if rec.get("metrics"):
                            st.session_state.nm_backend_metrics = rec["metrics"]
                        first_seg = rec["segments"][0]
                        if first_seg["classification"] == "SEIZURE ALERT":
                            append_alert(
                                {**first_seg, "source_label": rec["filename"]},
                                "Auto-flagged by backend inference",
                                "Pending Review",
                            )
                        st.success(
                            f"Analyzed {rec['filename']} ({len(rec['segments'])} segment(s))."
                        )
                        st.rerun()
                    except BackendApiError as exc:
                        st.error(f"EEG analysis failed: {exc}")
