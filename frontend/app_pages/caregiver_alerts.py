"""Caregiver Alerts page — dispatch notifications, review queue, and CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nm_streamlit.api_client import BackendApiError, dispatch_alert, submit_alert_review
from nm_streamlit.state import append_alert, get_active_segment, update_alert_review

segment = get_active_segment()

st.html(
    """
    <div style="margin-bottom:0.5rem;">
      <h1 style="font-family:'Outfit',sans-serif;font-size:28px;line-height:34px;font-weight:700;margin:0;color:#1F1B18;">Caregiver Alerts &amp; Human Review</h1>
      <p class="nm-muted" style="margin:2px 0 0 0;">Dispatch caregiver notifications and verify flagged or uncertain EEG segments.</p>
    </div>
    """
)

# Dispatch Action Bar
with st.container(border=True):
    st.markdown(f"**Active segment:** {segment['name']} (`{segment['classification']}`)")
    with st.container(horizontal=True):
        if st.button(
            segment["primary_action"],
            key="caregiver_primary_action",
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
                    st.warning(f"Logged locally only (API error: {exc})")
            append_alert(segment, segment["primary_action"], "Pending Review", backend_id)
            st.success(f"Logged: {segment['primary_action']}")
            st.rerun()

        if st.button(
            "Queue for Clinician Review",
            key="caregiver_queue_review",
            icon=":material/rate_review:",
        ):
            append_alert(segment, "Queued for clinician review", "Needs Review")
            st.info(f"Queued {segment['name']} for human review.")
            st.rerun()

# Filter & Export Controls
ctrl_col1, ctrl_col2 = st.columns([2, 1], vertical_alignment="center")
with ctrl_col1:
    selected_filter = st.segmented_control(
        "Filter alert history",
        options=["All", "Seizure", "Needs Review"],
        default=st.session_state.nm_alert_filter,
        key="caregiver_filter_control",
    )
    if selected_filter:
        st.session_state.nm_alert_filter = selected_filter

alerts = st.session_state.nm_alerts
if st.session_state.nm_alert_filter == "Seizure":
    filtered = [a for a in alerts if a["classification"] == "SEIZURE ALERT"]
elif st.session_state.nm_alert_filter == "Needs Review":
    filtered = [
        a for a in alerts if a["review_status"] in ("Pending Review", "Needs Review")
    ]
else:
    filtered = alerts

export_df = pd.DataFrame(alerts)
with ctrl_col2:
    st.download_button(
        "Export Alert Log (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="neuromitra_alert_log.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
        key="export_alerts_csv_btn",
    )

if not filtered:
    st.info("No caregiver alert entries match the current filter.")
else:
    display_df = pd.DataFrame(
        [
            {
                "Time": a["timestamp"],
                "Segment": a["segment_name"],
                "Source": a["source"],
                "Model": a["model_label"],
                "Confidence": a["confidence"],
                "Classification": a["classification"],
                "Action": a["dispatch_status"],
                "Review Status": a["review_status"],
                "Note": a.get("review_note", ""),
            }
            for a in filtered
        ]
    )
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        alt="Filtered caregiver alert log with review status and notes",
    )

    st.subheader("Human Review Action")
    alert_ids = [a["id"] for a in filtered]
    alert_labels = {
        a["id"]: f"{a['timestamp']} · {a['segment_name']} ({a['review_status']})"
        for a in filtered
    }
    target_id = st.selectbox(
        "Select alert entry to review",
        options=alert_ids,
        format_func=lambda aid: alert_labels[aid],
        key="review_target_select",
    )
    note_text = st.text_input(
        "Clinician / caregiver note (optional)",
        placeholder="e.g. Verified rhythmic spike-wave or electrode motion artifact",
        key="review_note_input",
    )

    with st.container(horizontal=True):
        if st.button("Confirm Seizure", key="btn_confirm_seizure", icon=":material/check_circle:"):
            updated = update_alert_review(target_id, "Confirmed Seizure", note_text)
            if updated and st.session_state.nm_backend_connected and updated.get("backend_id"):
                try:
                    submit_alert_review(
                        st.session_state.nm_api_base_url,
                        updated["backend_id"],
                        "Confirmed Seizure",
                        updated.get("review_note", ""),
                    )
                except BackendApiError as exc:
                    st.warning(f"Updated locally (API sync failed: {exc})")
            st.rerun()

        if st.button("Mark False Alarm", key="btn_false_alarm", icon=":material/cancel:"):
            updated = update_alert_review(target_id, "False Alarm", note_text)
            if updated and st.session_state.nm_backend_connected and updated.get("backend_id"):
                try:
                    submit_alert_review(
                        st.session_state.nm_api_base_url,
                        updated["backend_id"],
                        "False Alarm",
                        updated.get("review_note", ""),
                    )
                except BackendApiError as exc:
                    st.warning(f"Updated locally (API sync failed: {exc})")
            st.rerun()
