"""Secondary NeuroMitra dashboard pages: Signal Quality, Alerts & Caregiver, Data Pipeline, Settings."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.database import acknowledge_alert, list_alerts, list_patients
from components.ui_kit import (
    eeg_trace,
    event_log,
    get_theme_tokens,
    notification_card,
    status_badge,
)
from ml.eeg_processor import get_model_info
from mock_data import get_patients_catalog


# ---------------------------------------------------------------------------
# Page 6: Signal Quality & Uncertain Review
# ---------------------------------------------------------------------------

def render_signal_quality_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    t = get_theme_tokens(theme)
    segments = st.session_state.get("uncertain_segments", [])
    reviews: dict[str, str] = st.session_state.setdefault("uncertain_reviews", {})
    st.session_state.setdefault("selected_uncertain_id", segments[0]["segment_id"] if segments else None)

    reviewed_cnt = len(reviews)
    total_cnt = len(segments)

    h1, h2 = st.columns([2.5, 1.0], vertical_alignment="center")
    with h1:
        st.caption(
            "When EEG exhibits motion artefact, flat channels, clipping, or high-frequency noise, "
            "NeuroMitra routes the segment here for human review instead of guessing."
        )
    with h2:
        st.metric("Reviewed Items", f"{reviewed_cnt} / {total_cnt}", border=True)

    reason_filter = st.segmented_control(
        "Filter by reason category",
        options=["All", "Motion artefact", "Flat channel", "Clipping", "High-frequency noise"],
        default="All",
        key="uncertain_reason_filter",
    )

    visible = [
        s for s in segments
        if reason_filter in (None, "All") or s["reason"] == reason_filter
    ]

    gal_col, drawer_col = st.columns([1.35, 1.0], gap="medium")
    with gal_col:
        grid_cols = st.columns(2)
        for idx, seg in enumerate(visible):
            with grid_cols[idx % 2]:
                with st.container(border=True):
                    decision = reviews.get(seg["segment_id"])
                    badge_txt = f" · {decision}" if decision else ""
                    st.markdown(f"**{seg['recording_id']} · {seg['timestamp']}**")
                    st.caption(f"Reason: **{seg['reason']}**{badge_txt}")

                    thumb_fig = go.Figure(
                        go.Scatter(
                            y=seg["samples"][::2],
                            mode="lines",
                            line=dict(color=t["uncertain"], width=1.6),
                        )
                    )
                    thumb_fig.update_layout(
                        template="plotly_dark" if theme == "dark" else "plotly_white",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor=t["bg"],
                        height=110,
                        margin=dict(l=4, r=4, t=4, b=4),
                        xaxis=dict(visible=False),
                        yaxis=dict(visible=False),
                    )
                    st.plotly_chart(thumb_fig, width="stretch", key=f"thumb_{seg['segment_id']}")
                    st.caption(f"Quality: `{seg['quality_score']:.2f}` | p = `{seg['prob_seizure']:.2f}`")
                    if st.button("Inspect Segment", key=f"sel_{seg['segment_id']}", width="stretch"):
                        st.session_state["selected_uncertain_id"] = seg["segment_id"]
                        st.rerun()

    with drawer_col:
        chosen = next(
            (s for s in segments if s["segment_id"] == st.session_state.get("selected_uncertain_id")),
            segments[0] if segments else None,
        )
        if chosen:
            with st.container(border=True):
                status_badge("UNCERTAIN", theme=theme)
                st.subheader(f"Segment Review: {chosen['segment_id']}", icon=":material/flaky:")
                st.caption(
                    f"Patient: **{chosen['patient_id']}** · Recording: **{chosen['recording_id']}** "
                    f"· Channel: **{chosen['channel']}** · Time: **{chosen['timestamp']}**"
                )
                full_fig = eeg_trace(
                    np.asarray(chosen["samples"]),
                    [chosen["channel"]],
                    sfreq=64.0,
                    title=f"Full 4s Trace — {chosen['reason']}",
                    units=ctx["units"],
                    theme=theme,
                    height=220,
                )
                st.plotly_chart(full_fig, width="stretch")
                st.write(chosen["description"])
                st.metric("Signal Quality Score", f"{chosen['quality_score']:.2f}", border=True)

                b1, b2, b3 = st.columns(3)
                if b1.button("Mark as normal", type="primary", icon=":material/check_circle:", width="stretch", key="rev_normal"):
                    st.session_state["uncertain_reviews"][chosen["segment_id"]] = "Marked Normal"
                    st.toast(f"{chosen['segment_id']} marked as Normal (local session).", icon=":material/check_circle:")
                    st.rerun()
                if b2.button("Mark as seizure", icon=":material/warning:", width="stretch", key="rev_seizure"):
                    st.session_state["uncertain_reviews"][chosen["segment_id"]] = "Marked Seizure"
                    st.toast(f"{chosen['segment_id']} escalated as Seizure (local session).", icon=":material/warning:")
                    st.rerun()
                if b3.button("Skip", icon=":material/skip_next:", width="stretch", key="rev_skip"):
                    st.session_state["uncertain_reviews"][chosen["segment_id"]] = "Skipped"
                    st.toast(f"{chosen['segment_id']} skipped.", icon=":material/skip_next:")
                    st.rerun()
                    st.rerun()


# ---------------------------------------------------------------------------
# Page 7: Alerts & Caregiver (Desktop + Mobile View)
# ---------------------------------------------------------------------------

def render_alerts_caregiver_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    patient = ctx["patient"]
    session_alerts: list[dict[str, Any]] = st.session_state.setdefault("nm_alerts", [])
    patient_record = next(
        (
            item
            for item in list_patients()
            if item["patient_code"].lower() == patient["patient_id"].lower()
        ),
        None,
    )
    persisted = (
        list_alerts(patient_record["id"])
        if patient_record is not None
        else []
    )
    alerts: list[dict[str, Any]] = []
    persisted_ids = {row["id"] for row in persisted}
    for row in persisted:
        details = json.loads(row.get("event_details") or "{}")
        probability = row.get("probability")
        alerts.append(
            {
                "id": f"DB-{row['id']}",
                "db_id": row["id"],
                "patient": details.get("patient_id") or row.get("patient_code") or patient["patient_id"],
                "time": row["created_at"],
                "status": row["category"],
                "confidence": (
                    f"{details.get('probability_label', 'Score')} {probability:.3f}"
                    if probability is not None
                    else "Not available"
                ),
                "probability": probability,
                "quality_score": row.get("quality_score"),
                "ack_status": row["status"],
                "note": row["message"],
                "notification_status": row["notification_status"],
                "notification_channel": row["notification_channel"],
                "event_details": details,
                "is_simulated": bool(details.get("simulated_data", False)),
            }
        )
    alerts.extend(
        item
        for item in session_alerts
        if item.get("patient") == patient["patient_id"]
        and item.get("db_id") not in persisted_ids
    )

    st.info(
        "Simulated EEG alerts are stored in local SQLite. The notification channel shown below is "
        "**LOCAL DEMONSTRATION MODE** unless a separate real integration is explicitly configured. "
        "This prototype is not a clinical detection system.",
        icon=":material/info:",
    )

    view_mode = st.segmented_control(
        "Display Layout",
        options=["Desktop Caregiver View", "Mobile Caregiver View (390px)"],
        default="Desktop Caregiver View",
        key="caregiver_view_mode",
    )

    active_seizure = next(
        (
            a for a in alerts
            if a["ack_status"] == "Active" and "SEIZURE" in a["status"].upper()
        ),
        None,
    )

    if view_mode == "Mobile Caregiver View (390px)":
        with st.container(border=True):
            st.caption(f"NeuroMitra Mobile · {patient['patient_id']} · Caregiver")
            cur_status = active_seizure["status"] if active_seizure else "NORMAL"
            status_badge(cur_status, theme=theme, large=True)
            st.markdown("### Check on patient now" if active_seizure else "### Patient steady")
            if active_seizure:
                st.error(
                    f"SIMULATED ALERT · {active_seizure['patient']} · "
                    f"{active_seizure['time']}",
                    icon=":material/warning:",
                )
            st.metric(
                "Signal score" if active_seizure else "Monitoring Status",
                active_seizure.get("confidence", "All channels steady") if active_seizure else "No active seizure alert",
                border=True,
            )
            st.metric(
                "Signal quality",
                f"{active_seizure.get('quality_score'):.2f}"
                if active_seizure and active_seizure.get("quality_score") is not None
                else "Not available",
                border=True,
            )
            notification_card(
                "CAREGIVER NOTIFICATION",
                active_seizure["note"] if active_seizure else "No active seizure alerts right now.",
                severity=cur_status,
                timestamp=active_seizure["time"] if active_seizure else "Live",
                channel=(
                    active_seizure.get("notification_channel", "Local Demo Log")
                    if active_seizure
                    else "Local Demo Log"
                ),
                is_simulated=True,
                theme=theme,
            )
            if active_seizure:
                st.caption(
                    f"Delivery status: {active_seizure.get('notification_status', 'Simulated; no external message sent')}"
                )
                if st.button(
                    "Acknowledge Alert",
                    type="primary",
                    width="stretch",
                    key="mob_ack_btn",
                ):
                    if active_seizure.get("db_id") is not None:
                        ok = acknowledge_alert(
                            int(active_seizure["db_id"]),
                            st.session_state["auth_user"],
                            "Acknowledged in caregiver dashboard",
                        )
                        if not ok:
                            st.error("This alert could not be acknowledged.")
                            return
                    active_seizure["ack_status"] = "Acknowledged"
                    st.rerun()

            st.markdown("**Recent Events**")
            event_log(
                [
                    {
                        "time": a["time"],
                        "level": "ALERT" if "SEIZURE" in a["status"].upper() else "INFO",
                        "text": f"{a['patient']} · {a['status']} ({a['ack_status']})",
                    }
                    for a in alerts[:4]
                ],
                theme=theme,
            )
            if st.button(
                "Emergency Call Contact (Demo)",
                icon=":material/call:",
                width="stretch",
                key="mob_call_btn",
            ):
                st.toast(
                    f"DEMO ONLY: Would dial {patient['caregivers'][0]['phone']}.",
                    icon=":material/call:",
                )
        return

    if active_seizure:
        with st.container(border=True):
            st.error(
                f"ACTIVE SIMULATED ALERT · Patient {active_seizure['patient']} · "
                f"{active_seizure['time']}",
                icon=":material/warning:",
            )
            st.markdown(active_seizure["note"])
            a1, a2, a3 = st.columns(3)
            a1.metric("Score", active_seizure.get("confidence", "Not available"), border=True)
            a2.metric(
                "Signal quality",
                f"{active_seizure['quality_score']:.2f}"
                if active_seizure.get("quality_score") is not None
                else "Not available",
                border=True,
            )
            a3.metric("Alert status", active_seizure["ack_status"], border=True)
            st.caption(
                f"Notification delivery: {active_seizure.get('notification_status', 'Simulated; no external message sent')}"
            )
            if active_seizure.get("db_id") is not None and st.button(
                "Acknowledge Active Alert",
                type="primary",
                icon=":material/task_alt:",
                key="alerts_ack_active",
            ):
                ok = acknowledge_alert(
                    int(active_seizure["db_id"]),
                    st.session_state["auth_user"],
                    "Acknowledged in caregiver dashboard",
                )
                if not ok:
                    st.error("This alert could not be acknowledged.")
                else:
                    st.rerun()

    top_l, top_r = st.columns([1.8, 1.0], gap="medium")
    with top_l:
        with st.container(border=True):
            st.subheader("Alert History", icon=":material/history:")
            f1, f2 = st.columns(2)
            status_flt = f1.segmented_control(
                "Filter Status",
                options=["All", "Active", "Acknowledged"],
                default="All",
                key="al_stat_flt",
            )
            pat_flt = f2.selectbox(
                "Filter Patient",
                options=["All", "chb01", "chb02", "chb03", "chb05"],
                key="al_pat_flt",
            )

            search_query = ctx.get("search_query", "").lower()
            filtered = [
                alert
                for alert in alerts
                if (status_flt in (None, "All") or alert["ack_status"] == status_flt)
                and (pat_flt == "All" or alert["patient"].lower() == pat_flt.lower())
                and (
                    not search_query
                    or search_query in alert["patient"].lower()
                    or search_query in alert["status"].lower()
                    or search_query in alert["note"].lower()
                )
            ]
            display_rows = [
                {
                    "Alert ID": alert["id"],
                    "Patient ID": alert["patient"],
                    "Detection time": alert["time"],
                    "Event": alert["status"],
                    "Score": alert.get("confidence", "Not available"),
                    "Signal quality": (
                        f"{alert['quality_score']:.2f}"
                        if alert.get("quality_score") is not None
                        else "Not available"
                    ),
                    "Status": alert["ack_status"],
                    "Notification delivery": alert.get(
                        "notification_status", "Simulated; no external message sent"
                    ),
                }
                for alert in filtered
            ]
            st.dataframe(
                pd.DataFrame(display_rows),
                width="stretch",
                hide_index=True,
                alt="Alert history with patient, detection time, score, signal quality, status, and delivery result",
            )

            active_ids = [alert["id"] for alert in filtered if alert["ack_status"] == "Active"]
            if active_ids:
                a1, a2 = st.columns([2, 1], vertical_alignment="bottom")
                ack_id = a1.selectbox(
                    "Select Active Alert to Acknowledge",
                    options=active_ids,
                    key="al_ack_id",
                )
                if a2.button(
                    "Acknowledge Alert",
                    type="primary",
                    icon=":material/task_alt:",
                    width="stretch",
                ):
                    selected = next(alert for alert in alerts if alert["id"] == ack_id)
                    if selected.get("db_id") is not None:
                        ok = acknowledge_alert(
                            int(selected["db_id"]),
                            st.session_state["auth_user"],
                            "Acknowledged in caregiver dashboard",
                        )
                        if not ok:
                            st.error("This alert could not be acknowledged.")
                            return
                    selected["ack_status"] = "Acknowledged"
                    st.rerun()
            elif not alerts:
                st.caption("No alerts yet. Start the live EEG demo to create a test event.")

            if filtered:
                options = [alert["id"] for alert in filtered]
                preferred = st.session_state.get("selected_alert_event")
                selected_index = next(
                    (
                        i
                        for i, alert in enumerate(filtered)
                        if alert["id"] == preferred
                        or alert.get("db_id") == preferred
                    ),
                    0,
                )
                selected_id = st.selectbox(
                    "View event details",
                    options=options,
                    index=selected_index,
                    key="alert_event_selector",
                )
                selected_event = next(alert for alert in filtered if alert["id"] == selected_id)
                with st.expander("Selected event details", expanded=True):
                    st.write(selected_event["note"])
                    st.json(
                        selected_event.get("event_details")
                        or {
                            "patient_id": selected_event["patient"],
                            "detection_time": selected_event["time"],
                            "score": selected_event.get("confidence"),
                            "notification_status": selected_event.get("notification_status"),
                            "simulated_data": selected_event.get("is_simulated", True),
                        }
                    )

    with top_r:
        with st.container(border=True):
            st.subheader("Caregiver Contacts & Preferences", icon=":material/contact_phone:")
            st.dataframe(
                pd.DataFrame(patient["caregivers"]),
                width="stretch",
                hide_index=True,
                alt="Caregiver contact options for the selected demo patient",
            )
            st.toggle("Alert Sound (Demo)", value=True, key="pref_sound")
            st.toggle("Vibration (Demo)", value=True, key="pref_vibrate")
            st.text_input(
                "Quiet Hours",
                value="23:00 - 06:00 (High-severity bypasses)",
                key="pref_quiet",
            )

            if st.button(
                "Send Test Alert (Demo)",
                icon=":material/notifications_active:",
                width="stretch",
            ):
                new_id = f"DEMO-{202 + len(session_alerts)}"
                session_alerts.insert(
                    0,
                    {
                        "id": new_id,
                        "patient": patient["patient_id"],
                        "time": "Just now",
                        "status": "SEIZURE ALERT",
                        "confidence": "Demo score only",
                        "ack_status": "Active",
                        "note": "Manual test alert triggered from Caregiver panel",
                        "notification_status": "Local Demonstration Mode — no message sent",
                        "is_simulated": True,
                    },
                )
                st.toast(f"Simulated test alert {new_id} created.", icon=":material/notifications_active:")
                st.rerun()

        notification_card(
            "Phone Notification Preview",
            f"NeuroMitra simulated alert preview for {patient['patient_id']}.",
            severity="SEIZURE ALERT",
            timestamp="Preview",
            channel="Local Demo Log",
            is_simulated=True,
            theme=theme,
        )


# ---------------------------------------------------------------------------
# Page 8: Data & Pipeline
# ---------------------------------------------------------------------------

def render_data_pipeline_view(ctx: dict[str, Any]) -> None:
    catalog = get_patients_catalog()

    st.success(
        "Public de-identified EEG files. Local outputs only (CSV/JSON). No patient database.",
        title="Privacy & Data Handling Notice",
        icon=":material/shield:",
    )

    with st.container(border=True):
        st.subheader("Visual Processing Pipeline", icon=":material/account_tree:")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.info("**1. EEG Files**\n\nCHB-MIT `.edf` / `.csv`")
        p2.info("**2. Pre-process & Segment**\n\n0.5–40 Hz, Notch, 4s (50% overlap)")
        p3.info("**3. RF / CNN Prediction**\n\n21 features / 1D-CNN")
        p4.info("**4. Status Classification**\n\nNORMAL / SEIZURE / UNCERTAIN")
        p5.info("**5. Caregiver Alert**\n\nk-consecutive rule + push")

    with st.container(border=True):
        st.subheader("Signal Configuration", icon=":material/tune:")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Band-pass Filter", "0.5–40 Hz", border=True)
        c2.metric("Notch Filtering", "50 / 60 Hz", border=True)
        c3.metric("Window Length", "4 seconds", border=True)
        c4.metric("Window Overlap", "50% (2 s step)", border=True)

    with st.container(border=True):
        st.subheader("CHB-MIT Dataset Browser", icon=":material/dataset:")
        s1, s2 = st.columns([2, 1])
        q = s1.text_input("Search patient or recording name", placeholder="e.g. chb01 or chb02_16", key="dp_search")
        eff_q = q.strip() or ctx.get("search_query", "")
        pat_opt = s2.selectbox("Filter by Patient", options=["All"] + [p["patient_id"] for p in catalog], key="dp_pat_flt")

        rows = []
        for p in catalog:
            if pat_opt != "All" and p["patient_id"] != pat_opt:
                continue
            for r in p["recordings"]:
                if eff_q and eff_q.lower() not in p["patient_id"].lower() and eff_q.lower() not in r["id"].lower():
                    continue
                rows.append(
                    {
                        "Patient": p["patient_id"],
                        "Age / Sex": f"{p['age']}y {p['sex']}",
                        "Recording": r["id"],
                        "Seizures": r["seizures"],
                        "Duration (min)": round(r["duration_sec"] / 60, 1),
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 9: Settings & About
# ---------------------------------------------------------------------------

def render_settings_about_view(ctx: dict[str, Any]) -> None:
    model_info = get_model_info()

    col_set, col_about = st.columns([1.0, 1.15], gap="medium")
    with col_set:
        with st.container(border=True):
            st.subheader("Application Settings", icon=":material/settings:")
            st.session_state["setting_threshold"] = st.slider(
                "Probability Threshold",
                0.20,
                0.90,
                float(st.session_state.get("setting_threshold", 0.65)),
                0.05,
            )
            st.session_state["setting_k_rule"] = st.slider(
                "Consecutive-Window Alert Rule (k)",
                1,
                5,
                int(st.session_state.get("setting_k_rule", 3)),
            )
            win_opts = [2, 4, 8]
            cur_win = int(st.session_state.get("setting_window_len", 4))
            st.session_state["setting_window_len"] = st.selectbox(
                "Window Length (seconds)",
                options=win_opts,
                index=win_opts.index(cur_win) if cur_win in win_opts else 1,
            )
            theme_choice = st.radio(
                "Theme",
                options=["dark", "light"],
                format_func=lambda v: "Dark Navy (#0B1220)" if v == "dark" else "Light Glass (#F4FBF7)",
                index=0 if st.session_state.get("nm_theme", "dark") == "dark" else 1,
                horizontal=True,
            )
            if theme_choice != st.session_state.get("nm_theme", "dark"):
                st.session_state["nm_theme"] = theme_choice
                st.rerun()

            unit_opts = ["µV", "mV"]
            cur_unit = st.session_state.get("setting_units", "µV")
            st.session_state["setting_units"] = st.radio(
                "Signal Units",
                options=unit_opts,
                index=unit_opts.index(cur_unit) if cur_unit in unit_opts else 0,
                horizontal=True,
            )
            st.session_state["demo_mode_enabled"] = st.toggle(
                "Demo Mode",
                value=bool(st.session_state.get("demo_mode_enabled", True)),
            )

    with col_about:
        with st.container(border=True):
            st.subheader("About NeuroMitra", icon=":material/neurology:")
            st.markdown(
                """
                - **Project:** NeuroMitra
                - **Team:** TechNova
                - **Domain:** AI in Healthcare

                **Team Members**
                - Abhishek J
                - Aditya G
                - Anagha N. P.
                - Bhimashi M

                **Roadmap**
                - Prospective clinical validation.
                - Privacy and security improvements.
                - Fewer false alarms.
                - More patients and datasets.
                """
            )
            st.warning(
                "**Limitations:** NeuroMitra is a research and hackathon prototype. "
                "When `ml/seizure_model.pkl` is not loaded (`model_available = "
                f"{model_info['model_available']}`), outputs run in clearly labelled Demonstration Mode. "
                "It does not diagnose epilepsy or replace clinical judgement.",
                icon=":material/warning:",
            )
