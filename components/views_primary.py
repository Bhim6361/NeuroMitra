"""Primary NeuroMitra dashboard pages: Overview, Live Monitor, 2h Simulation, Performance, Insights."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.database import create_alert, list_patients
from backend.notifications import dispatch_caregiver_notification
from backend.signal_quality import assess_signal_quality
from components.model_performance import (
    extract_supplied_chart_df,
    format_evaluation_metric,
    parse_supplied_evaluation_json,
)
from components.ui_kit import (
    confusion_matrix,
    eeg_trace,
    empty_state,
    event_log,
    get_theme_tokens,
    metric_tile,
    notification_card,
    prob_chart,
    quality_meter,
    skeleton_loader,
    status_badge,
    timeline_strip,
)
from ml.eeg_processor import (
    CATEGORY_SEIZURE,
    get_model_info,
    parse_eeg_file,
    prepare_signal_matrix,
    preprocess_eeg_signal,
    run_eeg_analysis,
)
from ml.live_simulation import (
    LIVE_SCENARIOS,
    analyze_live_eeg_window,
    generate_live_eeg_window,
)
from mock_data import (
    SIX_CHANNELS,
    SIX_CHANNELS,
    evaluate_consecutive_alert,
    get_24h_timeline_blocks,
    get_cnn_training_curves,
    get_live_windows,
    get_lopo_evaluations,
    get_patients_catalog,
    get_rf_feature_importance,
    get_six_channel_eeg_window,
)


def _set_nav_page(target_page: str) -> None:
    """Callback safe for updating nav_page before sidebar radio instantiates."""
    st.session_state["nav_page"] = target_page


def _open_alert_event(alert_id: int) -> None:
    st.session_state["selected_alert_event"] = alert_id
    st.session_state["alert_event_selector"] = f"DB-{alert_id}"
    st.session_state["live_running"] = False
    st.session_state["nav_page"] = "Alerts & Caregiver"
    st.rerun()


# ---------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ---------------------------------------------------------------------------

def render_overview_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    patient = ctx["patient"]
    model_choice = ctx["model_choice"]
    is_demo = ctx["is_demo"]
    t = get_theme_tokens(theme)

    alerts = st.session_state.get("nm_alerts", [])
    active_alerts = [a for a in alerts if a["ack_status"] == "Active"]
    has_seizure_active = any("SEIZURE" in a["status"] for a in active_alerts)
    hero_status = "SEIZURE ALERT" if has_seizure_active else "NORMAL"
    hero_headline = (
        "Caregiver attention needed" if has_seizure_active else "All channels steady"
    )
    hero_desc = (
        "A simulated seizure-like EEG alert is in the local queue. Review its signal and event details; this is not a diagnosis."
        if has_seizure_active
        else "This overview contains illustrative demo data. Use the Live EEG Monitor for EEG-derived simulated screening; it is not clinical monitoring."
    )

    hero_col, qa_col = st.columns([2.0, 1.0], gap="medium")
    with hero_col:
        with st.container(border=True):
            top_left, top_right = st.columns([1.4, 1.0], vertical_alignment="center")
            with top_left:
                status_badge(hero_status, theme=theme, large=True)
                st.caption(
                    f"Patient **{patient['label']}** · Model: **{model_choice}** · Demonstration preview"
                )
                st.markdown(f"### {hero_headline}")
                st.write(hero_desc)
            with top_right:
                mini_mat, mini_ch = get_six_channel_eeg_window(
                    "seizure" if has_seizure_active else "normal",
                    sfreq=128.0,
                    duration_sec=6.0,
                )
                mini_fig = eeg_trace(
                    mini_mat[:1],
                    mini_ch[:1],
                    sfreq=128.0,
                    title="FP1-F7 Mini Live Trace (DEMO)",
                    units=ctx["units"],
                    theme=theme,
                    height=180,
                )
                st.plotly_chart(mini_fig, width="stretch")

            timeline_strip(
                get_24h_timeline_blocks(),
                theme=theme,
                caption=f"Last 24 hours status timeline ({patient['patient_id']}) — DEMO summary",
            )

    with qa_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Quick Actions", icon=":material/bolt:")
            st.caption("Jump straight to live playback, EEG replay, or uncertain human review.")
            st.button(
                "Start Live EEG Simulation",
                type="primary",
                icon=":material/play_circle:",
                width="stretch",
                key="qa_start_sim",
                on_click=_set_nav_page,
                args=("Live EEG Monitor",),
            )
            st.button(
                "Open 2h Playback Simulation",
                icon=":material/history:",
                width="stretch",
                key="qa_open_2h_sim",
                on_click=_set_nav_page,
                args=("2 Hours Before Detection",),
            )
            st.button(
                "Open EEG Replay",
                icon=":material/monitor_heart:",
                width="stretch",
                key="qa_open_replay",
                on_click=_set_nav_page,
                args=("Live EEG Monitor",),
            )
            pending_unc = len(st.session_state.get("uncertain_segments", [])) - len(
                st.session_state.get("uncertain_reviews", {})
            )
            st.button(
                f"Review Uncertain Segments ({max(0, pending_unc)})",
                icon=":material/flaky:",
                width="stretch",
                key="qa_review_uncertain",
                on_click=_set_nav_page,
                args=("Signal Quality Review",),
            )

    model_info = get_model_info()
    eval_data = get_lopo_evaluations()
    active_alert_count = sum(1 for alert in alerts if alert["ack_status"] == "Active")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        metric_tile(
            "Trained model",
            "Available" if model_info["model_available"] else "Not loaded",
            model_info["mode"],
            accent=t["normal"] if model_info["model_available"] else t["uncertain"],
            theme=theme,
        )
    with k2:
        metric_tile(
            "Configured threshold",
            f"{st.session_state['setting_threshold']:.2f}",
            "Application setting",
            accent=t["teal"],
            theme=theme,
        )
    with k3:
        metric_tile(
            "Consecutive-window rule",
            str(st.session_state["setting_k_rule"]),
            "Required qualifying windows",
            accent=t["blue"],
            theme=theme,
        )
    with k4:
        metric_tile(
            "Active alerts",
            str(active_alert_count),
            "Demo/session alert queue",
            accent=t["uncertain"],
            theme=theme,
        )
    with k5:
        metric_tile(
            "Available recordings",
            str(len(patient["recordings"])),
            f"{patient['patient_id']} catalog",
            accent=t["teal"],
            theme=theme,
        )

    # Bottom Row: Recent Alerts + RF vs CNN Comparison
    left_b, right_b = st.columns([1.15, 1.0], gap="medium")
    with left_b:
        with st.container(border=True):
            st.subheader("Recent Alerts (DEMO)", icon=":material/notifications_active:")
            sq = ctx.get("search_query", "").lower()
            visible_alerts = [
                a for a in alerts
                if not sq or sq in a["patient"].lower() or sq in a["status"].lower() or sq in a["note"].lower()
            ]
            ev_items = [
                {
                    "time": a["time"],
                    "level": "ALERT" if "SEIZURE" in a["status"] else "UNCERTAIN",
                    "text": f"{a['patient']} · {a['status']} ({a['confidence']}) — {a['ack_status']}",
                }
                for a in visible_alerts[:4]
            ]
            event_log(ev_items, theme=theme)

    with right_b:
        with st.container(border=True):
            st.subheader("Model & Evaluation Status", icon=":material/fact_check:")
            if not model_info["model_available"]:
                st.info(
                    "No trained inference model is loaded. Sensitivity, accuracy, false-alarm rate, "
                    "and detection-delay claims are unavailable from this demo."
                )
            else:
                st.success(f"Loaded model: {model_info['model_name']}")
            if eval_data["cached_real_eval"] and eval_data["cached_real_eval"].get("roc_auc"):
                st.caption(
                    f"Real cached RF GroupKFold ROC-AUC (18 patients, ml/eval_cached_output.txt): "
                    f"**{eval_data['cached_real_eval']['roc_auc']:.4f}**"
                )


# ---------------------------------------------------------------------------
# Page 2: Live EEG Monitor / Replay
# ---------------------------------------------------------------------------

def render_live_monitor_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    patient = ctx["patient"]
    model_choice = ctx["model_choice"]
    threshold = float(st.session_state.get("setting_threshold", 0.65))

    st.subheader("Live EEG Simulation", icon=":material/sensors:")
    st.info(
        "SIMULATED EEG DATA — the selected signal is generated locally for demonstration. "
        "When no trained model is loaded, the threshold is applied to an EEG-derived heuristic demo score, "
        "not a probability or clinical prediction.",
        icon=":material/science:",
    )
    st.session_state.setdefault("live_running", False)
    st.session_state.setdefault("live_tick", 0)
    st.session_state.setdefault("live_windows", [])
    st.session_state.setdefault("live_detection_latched", False)
    st.session_state.setdefault("live_run_id", uuid.uuid4().hex)

    sim_col, threshold_col, k_col, start_col, pause_col = st.columns(
        [1.35, 1.0, 1.0, 1.1, 0.85], vertical_alignment="bottom"
    )
    scenario = sim_col.selectbox(
        "Simulated signal",
        options=list(LIVE_SCENARIOS),
        key="live_sim_scenario",
    )
    model_info = get_model_info()
    threshold = threshold_col.slider(
        "Probability threshold" if model_info["model_available"] else "Activity-score threshold",
        0.20,
        0.90,
        step=0.05,
        key="setting_threshold",
    )
    k_rule = k_col.slider(
        "Consecutive windows", 1, 5, key="setting_k_rule"
    )

    if st.session_state.get("live_active_scenario") != scenario:
        st.session_state["live_active_scenario"] = scenario
        st.session_state["live_tick"] = 0
        st.session_state["live_windows"] = []
        st.session_state["live_detection_latched"] = False
        st.session_state["live_run_id"] = uuid.uuid4().hex

    if start_col.button(
        "Resume" if st.session_state["live_running"] else "Start Live EEG",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
        key="live_start_btn",
    ):
        if not st.session_state["live_running"]:
            st.session_state["live_running"] = True
            if not st.session_state["live_windows"]:
                st.session_state["live_run_id"] = uuid.uuid4().hex
        st.rerun()

    if pause_col.button(
        "Pause",
        icon=":material/pause:",
        width="stretch",
        key="live_pause_btn",
        disabled=not st.session_state["live_running"],
    ):
        st.session_state["live_running"] = False
        st.rerun()

    window_seconds = int(st.session_state.get("setting_window_len", 4))

    @st.fragment(run_every=1.0 if st.session_state["live_running"] else None)
    def _live_simulation_body() -> None:
        is_running = st.session_state["live_running"]
        if is_running or not st.session_state["live_windows"]:
            tick = int(st.session_state["live_tick"])
            signal = generate_live_eeg_window(
                scenario,
                tick,
                sfreq=128.0,
                duration_sec=window_seconds,
            )
            result = analyze_live_eeg_window(
                signal,
                sfreq=128.0,
                window_seconds=window_seconds,
                threshold=threshold,
            )
            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            probability = result["probability"]
            sample = {
                "window": tick + 1,
                "time": timestamp,
                "time_label": datetime.now().astimezone().strftime("%H:%M:%S"),
                "probability": float(probability or 0.0),
                "quality_score": result["quality_score"],
                "quality_ok": result["quality_ok"],
                "quality_issues": result["quality_issues"],
                "category": result["category"],
                "model_mode": result["model_mode"],
                "model_name": result["model_name"],
                "signal": signal,
            }
            if is_running:
                history = st.session_state["live_windows"]
                history.append(sample)
                st.session_state["live_windows"] = history[-60:]
                st.session_state["live_tick"] = tick + 1
            else:
                st.session_state["live_preview"] = sample
        else:
            sample = st.session_state["live_windows"][-1]
            signal = sample["signal"]

        history = st.session_state["live_windows"]
        active_alert = False
        consecutive_hits = 0
        if is_running and history:
            active_alert, consecutive_hits = evaluate_consecutive_alert(
                history,
                len(history) - 1,
                "probability",
                threshold,
                k_rule,
            )

        latest = history[-1] if history else st.session_state["live_preview"]
        if is_running and active_alert and not st.session_state["live_detection_latched"]:
            patient_record = next(
                (
                    item
                    for item in list_patients()
                    if item["patient_code"].lower() == patient["patient_id"].lower()
                ),
                None,
            )
            details = {
                "patient_id": patient["patient_id"],
                "detection_time": latest["time"],
                "probability_label": (
                    "Model probability"
                    if latest["model_mode"] == "trained"
                    else "Heuristic demonstration score"
                ),
                "threshold": threshold,
                "consecutive_windows": consecutive_hits,
                "required_windows": k_rule,
                "signal_quality": latest["quality_score"],
                "signal_quality_issues": latest["quality_issues"],
                "model_mode": latest["model_mode"],
                "model_name": latest["model_name"],
                "simulated_data": True,
            }
            message = (
                f"Simulated seizure-like EEG activity in {patient['patient_id']}: "
                f"score {latest['probability']:.3f}, signal quality "
                f"{latest['quality_score']:.2f}, confirmation "
                f"{consecutive_hits}/{k_rule} consecutive windows."
            )
            notification = dispatch_caregiver_notification(
                channel="Local Demo Log",
                recipient="",
                subject=f"NeuroMitra simulated alert — {patient['patient_id']}",
                message=message,
            )
            db_alert_id = create_alert(
                patient_id=patient_record["id"] if patient_record else None,
                segment_label=f"LIVE-{patient['patient_id']}-{latest['window']}",
                category=CATEGORY_SEIZURE,
                severity="High",
                message=message,
                notification_channel=notification["channel"],
                notification_status=notification["status"],
                probability=latest["probability"],
                quality_score=latest["quality_score"],
                event_details=json.dumps(details, sort_keys=True),
                source_key=(
                    f"live:{st.session_state.get('auth_user', 'user')}:"
                    f"{st.session_state['live_run_id']}:{latest['window']}"
                ),
            )
            live_alert = {
                "id": f"DB-{db_alert_id}",
                "db_id": db_alert_id,
                "patient": patient["patient_id"],
                "time": latest["time"],
                "status": "SEIZURE ALERT",
                "confidence": f"Demo score {latest['probability']:.1%}",
                "probability": latest["probability"],
                "quality_score": latest["quality_score"],
                "ack_status": "Active",
                "note": message,
                "notification_status": notification["status"],
                "event_details": details,
                "is_simulated": True,
            }
            st.session_state.setdefault("nm_alerts", []).insert(0, live_alert)
            st.session_state["live_latest_alert_id"] = db_alert_id
            st.session_state["live_detection_latched"] = True
        elif not active_alert:
            st.session_state["live_detection_latched"] = False

        if not latest["quality_ok"]:
            current_status = "UNCERTAIN"
        elif active_alert:
            current_status = "SEIZURE ALERT"
        elif latest["probability"] >= threshold:
            current_status = "THRESHOLD CROSSED — CONFIRMING"
        else:
            current_status = "NORMAL"

        state_col, score_col, quality_col, confirmation_col = st.columns(4)
        with state_col:
            with st.container(border=True):
                status_badge(current_status, theme=theme, large=True)
                st.caption("Live screening state · demo only")
        score_title = (
            "Model probability"
            if latest["model_mode"] == "trained"
            else "Heuristic demo score"
        )
        score_col.metric(
            score_title,
            f"{latest['probability']:.3f}",
            f"Threshold {threshold:.2f}",
            border=True,
        )
        quality_col.metric(
            "Signal quality",
            f"{latest['quality_score']:.2f}",
            "Usable" if latest["quality_ok"] else "Gated — review",
            border=True,
        )
        confirmation_col.metric(
            "Window confirmation",
            f"{consecutive_hits}/{k_rule}",
            f"Window {latest['window']}",
            border=True,
        )

        if not latest["quality_ok"]:
            st.warning(
                "No alert was raised: the current simulated EEG window failed the signal-quality gate. "
                + (", ".join(latest["quality_issues"]) or "Review signal quality."),
                icon=":material/signal_cellular_alt:",
            )
        elif active_alert:
            st.error(
                f"SIMULATED ALERT — {patient['patient_id']} · {consecutive_hits} consecutive "
                f"EEG windows met the configured score threshold. This is not a clinical diagnosis.",
                icon=":material/warning:",
            )
            st.caption(
                "Notification delivery: Local Demonstration Mode — no SMS or email was sent."
            )
            alert_id = st.session_state.get("live_latest_alert_id")
            if alert_id is not None:
                st.button(
                    "View alert event",
                    icon=":material/open_in_new:",
                    key="live_view_event",
                    on_click=_open_alert_event,
                    args=(alert_id,),
                )

        latest_signal = np.asarray(latest["signal"])
        eeg_column, probability_column = st.columns([1.7, 1.0], gap="medium")
        with eeg_column:
            fig = eeg_trace(
                latest_signal,
                SIX_CHANNELS,
                sfreq=128.0,
                title=f"Simulated EEG · {scenario} · Window {latest['window']}",
                units=ctx["units"],
                theme=theme,
                height=300,
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Continuously updating simulated six-channel EEG window",
            )
        with probability_column:
            history_df = pd.DataFrame(history)
            if not history_df.empty:
                chart_df = history_df.rename(columns={"probability": "cnn_prob"})
                st.plotly_chart(
                    prob_chart(
                        chart_df,
                        rf_col=None,
                        cnn_col="cnn_prob",
                        threshold=threshold,
                        title="EEG-derived score by window",
                        y_axis_title=(
                            "Probability"
                            if latest["model_mode"] == "trained"
                            else "Heuristic score (not probability)"
                        ),
                        theme=theme,
                        height=300,
                    ),
                    width="stretch",
                    alt="EEG-derived score per window compared with the configured alert threshold",
                )
            else:
                st.caption("Start the simulation to build a live score trend.")

        quality_columns = st.columns(3)
        for index, channel in enumerate(SIX_CHANNELS):
            with quality_columns[index % 3]:
                quality_meter(
                    channel,
                    latest["quality_score"],
                    issue=", ".join(latest["quality_issues"]) if latest["quality_issues"] else "",
                    theme=theme,
                )
        st.caption(
            f"Model path: {latest['model_name']} · "
            f"{'Trained inference' if latest['model_mode'] == 'trained' else 'Demonstration heuristic; not ML'} · "
            f"Last window: {latest['time']}"
        )

    _live_simulation_body()
    st.divider()
    st.subheader("Recorded EEG Replay", icon=":material/history:")
    st.caption(
        "The following replay and upload tools are preserved for reviewing existing demo recordings "
        "and uploaded EEG files."
    )

    st.session_state.setdefault("replay_playing", False)
    st.session_state.setdefault("replay_pos", 45)
    st.session_state.setdefault("live_scrub_slider", 45)
    st.session_state.setdefault("replay_speed", "1x")

    rec_names = [r["id"] for r in patient["recordings"]]
    c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.0], vertical_alignment="bottom")
    selected_rec = c1.selectbox("Recording", options=rec_names, key="live_rec_select")
    rec_meta = next(r for r in patient["recordings"] if r["id"] == selected_rec)
    speed = c2.segmented_control("Speed", options=["1x", "2x", "5x"], default=st.session_state["replay_speed"], key="live_speed_ctrl")
    if speed:
        st.session_state["replay_speed"] = speed

    if c3.button(
        "Pause" if st.session_state["replay_playing"] else "Play Replay",
        type="primary",
        icon=":material/pause:" if st.session_state["replay_playing"] else ":material/play_arrow:",
        width="stretch",
    ):
        st.session_state["replay_playing"] = not st.session_state["replay_playing"]
        st.rerun()

    if c4.button("Jump Near Seizure", icon=":material/fast_forward:", width="stretch"):
        st.session_state["replay_pos"] = 88
        st.session_state["live_scrub_slider"] = 88
        st.rerun()

    # Optional CSV/EDF upload & real MNE/SciPy processing
    with st.expander("Upload & Inspect Real EEG File (.csv / .edf) via Backend Processor", expanded=False):
        up = st.file_uploader("Upload EEG CSV or EDF", type=["csv", "edf"], key="live_mon_uploader")
        if up is not None:
            parsed, err = parse_eeg_file(up.name, up.getvalue())
            if err:
                st.error(err)
            elif parsed is not None:
                df = parsed["dataframe"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Format", parsed["format"].upper(), border=True)
                m2.metric("Samples", f"{parsed['num_samples']:,}", border=True)
                m3.metric("Channels", str(len(parsed["eeg_channels"])), border=True)
                m4.metric("Missing Cells", f"{parsed['total_missing']:,}", border=True)

                st.caption("Dataset Preview (First 10 Rows)")
                st.dataframe(df.head(10), width="stretch", hide_index=True)

                c_ch, c_sr, c_ms = st.columns([2, 1, 1])
                sel_ch = c_ch.multiselect("Channels", options=parsed["eeg_channels"], default=parsed["eeg_channels"][:6])
                sfreq = c_sr.number_input("Sampling Rate (Hz)", 1.0, 4096.0, float(parsed["inferred_sfreq"]))
                missing_strat = c_ms.selectbox("Missing Values", options=["linear", "ffill", "drop"])

                f1, f2, f3 = st.columns(3)
                bp_low = f1.number_input("Bandpass Low (Hz)", 0.1, 20.0, 0.5, 0.5)
                bp_high = f2.number_input("Bandpass High (Hz)", 10.0, 120.0, 40.0, 1.0)
                notch = f3.selectbox("Notch Filter (Hz)", options=[50.0, 60.0, 0.0], index=0)

                if sel_ch and st.button("Preprocess & Analyze Uploaded File", type="primary"):
                    mat, used_ch, _ = prepare_signal_matrix(df, sel_ch, missing_strategy=missing_strat)
                    win_len = int(st.session_state.get("setting_window_len", 4))
                    step_len = max(1, win_len // 2)  # 50% overlap
                    res = run_eeg_analysis(
                        mat,
                        float(sfreq),
                        window_seconds=win_len,
                        step_seconds=step_len,
                        threshold_override=threshold,
                        bandpass=(bp_low, bp_high),
                        notch_freq=notch if notch > 0 else None,
                    )
                    st.success(res["summary_text"])
                    st.plotly_chart(
                        eeg_trace(res["processed_signal"], used_ch, sfreq=float(sfreq), title=f"Uploaded EEG: {up.name}", theme=theme),
                        width="stretch",
                    )
                    if res["segments"]:
                        seg_df = pd.DataFrame(
                            [
                                {
                                    "Window": s["segment_index"] + 1,
                                    "Start (s)": s["start_sec"],
                                    "End (s)": s["end_sec"],
                                    "Category": s["category"],
                                    "Probability": s["probability"],
                                    "Quality": s["quality_score"],
                                    "Issues": "; ".join(s["quality_issues"]) or "None",
                                }
                                for s in res["segments"]
                            ]
                        )
                        st.dataframe(seg_df, width="stretch", hide_index=True)

    @st.fragment(run_every=1.0 if st.session_state["replay_playing"] else None)
    def _live_replay_body() -> None:
        if st.session_state["replay_playing"]:
            step_inc = {"1x": 2, "2x": 4, "5x": 8}.get(st.session_state["replay_speed"], 2)
            new_pos = (st.session_state["replay_pos"] + step_inc) % 101
            st.session_state["replay_pos"] = new_pos
            st.session_state["live_scrub_slider"] = new_pos

        pos = st.slider(
            "Timeline Scrubbing (% of recording)",
            min_value=0,
            max_value=100,
            key="live_scrub_slider",
        )
        st.session_state["replay_pos"] = pos

        mode = "seizure" if pos >= 82 else ("uncertain" if 35 <= pos <= 42 else "normal")
        mat, ch_names = get_six_channel_eeg_window(mode, sfreq=128.0, duration_sec=30.0)
        start_sec = round((pos / 100.0) * max(rec_meta["duration_sec"] - 30, 60), 1)
        onset_in_win = start_sec + 18.0 if mode == "seizure" else None
        highlights = (
            [{"startSec": start_sec + 13.5, "endSec": start_sec + 27.0, "type": "seizure", "label": "Annotated Seizure"}]
            if mode == "seizure"
            else ([{"startSec": start_sec + 7.5, "endSec": start_sec + 19.5, "type": "uncertain", "label": "Artefact"}] if mode == "uncertain" else None)
        )

        left_col, right_col = st.columns([2.2, 1.0], gap="medium")
        with left_col:
            fig_eeg = eeg_trace(
                mat,
                ch_names,
                sfreq=128.0,
                start_sec=start_sec,
                title=f"6-Channel Scrolling 30s Window — {selected_rec} (DEMO)",
                highlight_windows=highlights,
                onset_sec=onset_in_win,
                units=ctx["units"],
                theme=theme,
            )
            st.plotly_chart(fig_eeg, width="stretch")

            win_df = pd.DataFrame(get_live_windows(patient["patient_id"], selected_rec, total_minutes=60))
            rf_c = "rf_prob" if model_choice in ("Random Forest", "Compare") else None
            cnn_c = "cnn_prob" if model_choice in ("CNN", "Compare") else None
            st.plotly_chart(
                prob_chart(win_df, rf_col=rf_c, cnn_col=cnn_c, threshold=threshold, theme=theme),
                width="stretch",
            )

        with right_col:
            with st.container(border=True):
                st.subheader("Per-Channel Signal Quality", icon=":material/signal_cellular_alt:")
                for ch_i, ch in enumerate(ch_names):
                    q = assess_signal_quality(mat[ch_i], sampling_rate=128.0)
                    issue = q["issues"][0] if q.get("issues") else ""
                    quality_meter(ch, float(q.get("quality_score", 0.95)), issue=issue, theme=theme)
                st.caption(
                    f"Annotated onset in {selected_rec}: {rec_meta['onset_sec']}s – {rec_meta['end_sec']}s"
                )

    _live_replay_body()


# ---------------------------------------------------------------------------
# Page 3: Flagship — Two Hours Before Detection
# ---------------------------------------------------------------------------

def render_two_hours_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    patient = ctx["patient"]
    model_choice = ctx["model_choice"]
    t = get_theme_tokens(theme)

    st.info(
        "This page is a deterministic retrospective playback fixture, not a live detector or validated "
        "two-hour forecast. Use Live EEG Monitor to analyze each simulated EEG window.",
        icon=":material/info:",
    )
    st.session_state.setdefault("sim2h_state", "Idle")  # Idle, Loading, Playing, Paused, Alert fired, Finished, Error, Empty recording
    st.session_state.setdefault("sim2h_step", 0)
    st.session_state.setdefault("sim2h_scrub_slider", 0)
    st.session_state.setdefault("sim2h_speed", "300x")
    st.session_state.setdefault("sim2h_events", [])

    # Scenario selector for testing all 8 required states
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.0, 1.0, 1.0], vertical_alignment="bottom")
    scenario = ctrl1.selectbox(
        "Recording Scenario",
        options=[
            "Full 2h Recording (chb01_03.edf)",
            "Short Recording (< 2h available — 42 min)",
            "Empty Recording (0 windows)",
            "Missing File (Error state)",
        ],
        key="sim2h_scenario",
    )
    thr_slider = ctrl2.slider("Alert Threshold", 0.30, 0.90, float(st.session_state.get("setting_threshold", 0.65)), 0.05, key="sim2h_thr")
    k_rule = ctrl3.slider("Consecutive Windows (k)", 1, 5, int(st.session_state.get("setting_k_rule", 3)), key="sim2h_k")
    chosen_speed = ctrl4.segmented_control("Playback Speed", options=["1x", "60x", "300x", "600x"], default=st.session_state["sim2h_speed"], key="sim2h_speed_ctrl")
    if chosen_speed:
        st.session_state["sim2h_speed"] = chosen_speed

    # Handle Empty (<2h / 0 windows) and Error scenarios explicitly
    if scenario == "Empty Recording (0 windows)":
        st.session_state["sim2h_state"] = "Empty recording"
        empty_state(
            "Empty Recording — No EEG Windows Available",
            "This recording contains 0 valid 4-second EEG segments. Upload or select a recording with at least 4 seconds of data.",
            severity="warning",
            theme=theme,
        )
        return

    if scenario == "Missing File (Error state)":
        st.session_state["sim2h_state"] = "Error"
        empty_state(
            "Error: Recording File Unavailable",
            "Could not locate EEG EDF stream for this recording. Check Data & Pipeline or select an available CHB-MIT recording.",
            severity="error",
            theme=theme,
        )
        if st.button("Recover to Full 2h Recording", type="primary"):
            st.session_state["sim2h_state"] = "Idle"
            st.rerun()
        return

    is_short = scenario.startswith("Short Recording")
    total_mins = 42 if is_short else 120
    if is_short:
        st.warning(
            f"Less than 2 hours of EEG data available for this segment (actual available duration: **{total_mins} minutes**). "
            "Timeline scaled to available recording length.",
            icon=":material/warning:",
        )

    windows = get_live_windows(patient["patient_id"], "chb01_03.edf", total_minutes=total_mins)
    max_idx = len(windows) - 1

    # Transport bar
    b1, b2, b3, b4, b5 = st.columns([1.2, 1.0, 1.0, 1.4, 1.2])
    if b1.button("Start / Resume", type="primary", icon=":material/play_arrow:", width="stretch", key="sim2h_start_btn"):
        st.session_state["sim2h_state"] = "Playing"
        st.rerun()
    if b2.button("Pause", icon=":material/pause:", width="stretch", key="sim2h_pause_btn"):
        st.session_state["sim2h_state"] = "Paused"
        st.rerun()
    if b3.button("Reset", icon=":material/restart_alt:", width="stretch", key="sim2h_reset_btn"):
        st.session_state["sim2h_state"] = "Idle"
        st.session_state["sim2h_step"] = 0
        st.session_state["sim2h_scrub_slider"] = 0
        st.session_state["sim2h_events"] = []
        st.rerun()
    if b4.button("Scrub to T-00:00:30", icon=":material/fast_forward:", width="stretch", key="sim2h_scrub_btn"):
        target_step = max(0, max_idx - 2)
        st.session_state["sim2h_step"] = target_step
        st.session_state["sim2h_scrub_slider"] = target_step
        st.session_state["sim2h_state"] = "Playing"
        st.rerun()
    if b5.button("Simulate Loading", icon=":material/hourglass_top:", width="stretch", key="sim2h_loading_btn"):
        st.session_state["sim2h_state"] = "Loading"

    if st.session_state["sim2h_state"] == "Loading":
        skeleton_loader("Loading 2-hour continuous scalp EEG buffer (256 Hz)...", theme=theme)
        return

    @st.fragment(run_every=0.8 if st.session_state["sim2h_state"] == "Playing" else None)
    def _sim_body() -> None:
        if st.session_state["sim2h_state"] == "Playing":
            inc = {"1x": 1, "60x": 2, "300x": 4, "600x": 8}.get(st.session_state["sim2h_speed"], 4)
            nxt = st.session_state["sim2h_step"] + inc
            if nxt >= max_idx:
                st.session_state["sim2h_step"] = max_idx
                st.session_state["sim2h_scrub_slider"] = max_idx
                st.session_state["sim2h_state"] = "Finished"
            else:
                st.session_state["sim2h_step"] = nxt
                st.session_state["sim2h_scrub_slider"] = nxt

        idx = st.slider(
            "2-Hour Timeline Playhead",
            0,
            max_idx,
            key="sim2h_scrub_slider",
        )
        st.session_state["sim2h_step"] = idx

        cur = windows[idx]
        active_prob_key = "rf_prob" if model_choice == "Random Forest" else "cnn_prob"
        alert_fired, consec_hits = evaluate_consecutive_alert(
            windows, idx, active_prob_key, thr_slider, k_rule
        )

        if alert_fired:
            if st.session_state["sim2h_state"] != "Finished":
                st.session_state["sim2h_state"] = "Alert fired"
            # Automatically log one simulated caregiver alert per trigger timestamp
            alerts_list = st.session_state.setdefault("nm_alerts", [])
            if not any(a.get("time") == cur["time_label"] and a.get("patient") == patient["patient_id"] for a in alerts_list):
                alerts_list.insert(
                    0,
                    {
                        "id": f"SIM-{len(alerts_list) + 300}",
                        "patient": patient["patient_id"],
                        "time": cur["time_label"],
                        "status": "SEIZURE ALERT",
                        "confidence": f"{cur[active_prob_key]:.1%}",
                        "ack_status": "Active",
                        "note": f"2h simulation alert ({consec_hits}/{k_rule} windows >= {thr_slider:.2f})",
                        "is_simulated": True,
                    },
                )

        if cur["quality_score"] < 0.6:
            dyn_status = "UNCERTAIN"
        elif alert_fired:
            dyn_status = "SEIZURE ALERT"
        else:
            dyn_status = "NORMAL"

        # Log transition events
        ev_list: list[dict[str, Any]] = st.session_state["sim2h_events"]
        if not ev_list or ev_list[0]["time"] != cur["time_label"]:
            if dyn_status == "SEIZURE ALERT":
                ev_list.insert(0, {"time": cur["time_label"], "level": "ALERT", "text": f"Alert rule met ({consec_hits}/{k_rule} windows >= {thr_slider:.2f})"})
            elif dyn_status == "UNCERTAIN":
                ev_list.insert(0, {"time": cur["time_label"], "level": "UNCERTAIN", "text": f"Low signal quality ({cur['quality_score']:.2f}) gated"})
        st.session_state["sim2h_events"] = ev_list[:15]

        # Top Status + Clock + Live Metrics
        m1, m2, m3, m4 = st.columns([1.2, 1.0, 1.0, 1.0])
        with m1:
            with st.container(border=True):
                status_badge(dyn_status, theme=theme, large=True)
                st.caption(f"State: **{st.session_state['sim2h_state']}** · Speed: **{st.session_state['sim2h_speed']}**")
        with m2:
            metric_tile("Simulated Clock", cur["time_label"], "Countdown to onset", accent=t["seizure"] if alert_fired else t["teal"], theme=theme)
        with m3:
            metric_tile("1D-CNN / RF Prob", f"{cur['cnn_prob']:.2f} / {cur['rf_prob']:.2f}", f"Rule: {consec_hits}/{k_rule} >= {thr_slider:.2f}", accent=t["blue"], theme=theme)
        with m4:
            metric_tile("Signal Quality", f"{cur['quality_score']:.2f}", "Gate >= 0.60", accent=t["normal"] if cur["quality_score"] >= 0.6 else t["uncertain"], theme=theme)

        # Continuous timeline strip with playhead + red onset marker
        playhead_pct = (idx / max(max_idx, 1)) * 100.0
        blocks = [
            {"status": "NORMAL", "pct": 36, "label": "Baseline Normal"},
            {"status": "UNCERTAIN", "pct": 5, "label": "Artefact Window"},
            {"status": "NORMAL", "pct": 47, "label": "Baseline Normal"},
            {"status": "SEIZURE", "pct": 12, "label": "Pre-Onset / Alert Region"},
        ]
        timeline_strip(
            blocks,
            playhead_pct=playhead_pct,
            onset_pct=96.0,
            theme=theme,
            caption=f"Continuous Timeline ({total_mins} min) · White line = Playhead · Red line = Annotated Seizure Onset",
        )

        # Main 2-column grid: 6-Ch EEG + Prob Trend | Caregiver Preview + Event Log
        left_c, right_c = st.columns([1.9, 1.0], gap="medium")
        with left_c:
            eeg_mode = "seizure" if dyn_status == "SEIZURE ALERT" else ("uncertain" if dyn_status == "UNCERTAIN" else "normal")
            mat, chs = get_six_channel_eeg_window(eeg_mode, sfreq=128.0, duration_sec=30.0)
            st.plotly_chart(
                eeg_trace(mat, chs, sfreq=128.0, title=f"6-Channel EEG Window at {cur['time_label']} (DEMO)", units=ctx["units"], theme=theme, height=320),
                width="stretch",
            )
            hist_df = pd.DataFrame(windows[: idx + 1])
            rf_c = "rf_prob" if model_choice in ("Random Forest", "Compare") else None
            cnn_c = "cnn_prob" if model_choice in ("CNN", "Compare") else None
            st.plotly_chart(
                prob_chart(hist_df, rf_col=rf_c, cnn_col=cnn_c, threshold=thr_slider, title="Seizure Probability vs Threshold (DEMO)", theme=theme, height=250),
                width="stretch",
            )

        with right_c:
            st.subheader("Caregiver Notification Preview", icon=":material/notifications:")
            if alert_fired:
                notification_card(
                    f"SEIZURE ALERT — {patient['patient_id']}",
                    f"Sustained seizure-like EEG detected across {consec_hits} consecutive windows (p={cur[active_prob_key]:.2f}). Check on patient now.",
                    severity="SEIZURE ALERT",
                    timestamp=cur["time_label"],
                    channel="Caregiver Push / SMS",
                    is_simulated=True,
                    theme=theme,
                )
            else:
                notification_card(
                    f"Monitoring Steady — {patient['patient_id']}",
                    "No sustained seizure pattern detected. Automated caregiver alert armed.",
                    severity=dyn_status,
                    timestamp=cur["time_label"],
                    channel="Caregiver Push / SMS",
                    is_simulated=True,
                    theme=theme,
                )
            st.space("small")
            st.subheader("Simulation Event Log", icon=":material/receipt_long:")
            event_log(st.session_state["sim2h_events"], theme=theme)

        if st.session_state["sim2h_state"] == "Finished":
            st.success(
                f"End-of-run summary ({total_mins} min simulation): Peak 1D-CNN p={max(w['cnn_prob'] for w in windows):.2f}, "
                f"Peak RF p={max(w['rf_prob'] for w in windows):.2f}, Alert threshold={thr_slider:.2f} (k={k_rule}).",
                icon=":material/flag:",
            )

    _sim_body()


# ---------------------------------------------------------------------------
# Page 4: Performance & Evaluation
# ---------------------------------------------------------------------------

def render_performance_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    eval_data = get_lopo_evaluations()
    cached = eval_data["cached_real_eval"]

    st.info(
        "**Evaluation Strategy: Leave-One-Patient-Out (LOPO) / GroupKFold.** Every test fold evaluates strictly "
        "on unseen subjects excluded from training to prevent patient-level data leakage. "
        "The cached report is separate from the live demo. Curves and operating-point rows labelled DEMO "
        "are illustrative fixtures, not measured ML performance or clinical validation.",
        icon=":material/groups:",
    )

    if cached and cached.get("roc_auc") is not None:
        with st.container(border=True):
            st.subheader("Measured Patient-Wise GroupKFold Results (ml/eval_cached_output.txt)", icon=":material/fact_check:")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("ROC-AUC (Real Cached)", f"{cached['roc_auc']:.4f}", border=True)
            c2.metric("PR-AUC (Real Cached)", f"{cached['pr_auc']:.4f}", border=True)
            c3.metric("Patients Evaluated", str(cached["patients"]), border=True)
            c4.metric("Total Windows", f"{cached['windows']:,}", border=True)

            thr_df = pd.DataFrame(cached["thresholds"])
            st.dataframe(thr_df, width="stretch", hide_index=True)

            sel_thr = st.selectbox("Inspect Cached Confusion Matrix at Threshold", options=thr_df["threshold"].tolist(), index=len(thr_df) - 1)
            row = thr_df[thr_df["threshold"] == sel_thr].iloc[0]
            cm_arr = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
            st.plotly_chart(
                confusion_matrix(cm_arr, title=f"Measured GroupKFold Confusion Matrix (Threshold = {sel_thr})", theme=theme),
                width="stretch",
            )

    with st.container(border=True):
        st.subheader("Illustrative DEMO Data — Not Model Evaluation", icon=":material/analytics:")
        st.warning(
            "The rows and plotted curves in this section are fabricated UI examples. "
            "Do not interpret or cite them as ML accuracy, measured performance, or clinical evidence."
        )
        lopo_df = pd.DataFrame(eval_data["demo_lopo_rows"])
        st.dataframe(lopo_df, width="stretch", hide_index=True)

        e1, e2 = st.columns(2)
        with e1:
            st.download_button(
                "Export Evaluation Table (CSV)",
                data=lopo_df.to_csv(index=False).encode("utf-8"),
                file_name="neuromitra_lopo_evaluation.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with e2:
            st.download_button(
                "Export Evaluation Summary (JSON)",
                data=json.dumps({"cached_real_eval": cached, "demo_lopo_rows": eval_data["demo_lopo_rows"]}, indent=2).encode("utf-8"),
                file_name="neuromitra_evaluation.json",
                mime="application/json",
                icon=":material/data_object:",
                width="stretch",
            )

        # ROC, PR, Delay distribution, Sensitivity vs FA/hr
        g1, g2 = st.columns(2)
        with g1:
            roc_fig = go.Figure()
            roc_fig.add_trace(go.Scatter(x=[0, 0.05, 0.15, 0.35, 1.0], y=[0, 0.72, 0.88, 0.94, 1.0], name="1D-CNN (Demo)", line=dict(color="#14B8A6", width=2.5)))
            roc_fig.add_trace(go.Scatter(x=[0, 0.08, 0.22, 0.45, 1.0], y=[0, 0.60, 0.78, 0.88, 1.0], name="Random Forest (Demo)", line=dict(color="#3B82F6", width=2, dash="dot")))
            roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#64748B"))
            roc_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", title="ROC Curve (DEMO)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=300)
            st.plotly_chart(roc_fig, width="stretch")
        with g2:
            pr_fig = go.Figure()
            pr_fig.add_trace(go.Scatter(x=[0.1, 0.4, 0.7, 0.9, 0.96], y=[0.92, 0.84, 0.74, 0.56, 0.34], name="1D-CNN (Demo)", line=dict(color="#14B8A6", width=2.5)))
            pr_fig.add_trace(go.Scatter(x=[0.1, 0.4, 0.65, 0.85, 0.92], y=[0.86, 0.72, 0.58, 0.41, 0.22], name="Random Forest (Demo)", line=dict(color="#3B82F6", width=2, dash="dot")))
            pr_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", title="Precision-Recall Curve (DEMO)", xaxis_title="Recall", yaxis_title="Precision", height=300)
            st.plotly_chart(pr_fig, width="stretch")

        g3, g4 = st.columns(2)
        with g3:
            delay_fig = px.bar(lopo_df, x="patient", y="detection_delay_s", color="model", barmode="group", title="Detection Delay Distribution (s) — DEMO")
            delay_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", height=290)
            st.plotly_chart(delay_fig, width="stretch")
        with g4:
            trade_fig = px.scatter(lopo_df, x="false_alarms_per_hour", y="sensitivity", color="model", text="patient", title="Sensitivity vs False Alarms / hr Trade-off — DEMO")
            trade_fig.update_traces(marker=dict(size=12), textposition="top center")
            trade_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", height=290)
            st.plotly_chart(trade_fig, width="stretch")

    # Preserve JSON upload slot
    with st.expander("Upload Team Holdout Evaluation JSON (Optional)"):
        up_json = st.file_uploader("Evaluation summary JSON", type=["json"], key="perf_json_up")
        if up_json is not None:
            payload, err = parse_supplied_evaluation_json(up_json)
            if err:
                st.error(err)
            elif payload:
                st.write(
                    "Sensitivity:", format_evaluation_metric(payload.get("seizure_sensitivity"), "seizure_sensitivity"),
                    "| FA/hr:", format_evaluation_metric(payload.get("false_alarms_per_hour"), "false_alarms_per_hour"),
                    "| Delay:", format_evaluation_metric(payload.get("detection_delay_seconds"), "detection_delay_seconds"),
                )
                cdf = extract_supplied_chart_df(payload)
                if cdf is not None:
                    st.dataframe(cdf, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 5: Model Insights
# ---------------------------------------------------------------------------

def render_model_insights_view(ctx: dict[str, Any]) -> None:
    theme = ctx["theme"]
    model_info = get_model_info()
    fi_df = get_rf_feature_importance()
    cnn_df = get_cnn_training_curves()

    st.info(
        "Random Forest features mirror the 21 time-domain and Welch band-power features in `ml/train_all.py` "
        "(Delta 0.5–4 Hz, Theta 4–8 Hz, Alpha 8–13 Hz, Beta 13–30 Hz, Gamma 30–45 Hz). "
        "Curves below are clearly labelled **DEMO / Illustrative** unless a trained model bundle is loaded.",
        icon=":material/psychology:",
    )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        fig_fi = px.bar(
            fi_df.sort_values("importance"),
            x="importance",
            y="feature",
            color="band",
            orientation="h",
            title="Top 15 Random Forest EEG Features (DEMO Importance)",
        )
        fig_fi.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", height=430)
        st.plotly_chart(fig_fi, width="stretch")

    with c2:
        with st.container(border=True):
            st.subheader("Dataset & Model Configuration", icon=":material/memory:")
            st.markdown(
                f"""
                - **Dataset:** CHB-MIT Scalp EEG (de-identified pediatric epilepsy recordings)
                - **Windowing:** 4 s sliding window, 2 s step (50% overlap)
                - **Frequency Bands:** Delta (0.5–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz), Beta (13–30 Hz), Gamma (30–45 Hz)
                - **Model Bundle (`ml/seizure_model.pkl`):** {'Ready (' + model_info['model_name'] + ')' if model_info['model_available'] else 'Not present (Demonstration Mode)'}
                """
            )
            st.subheader("Plain-Language Model Decision Explanation", icon=":material/help:")
            st.write(
                "During pre-ictal and ictal transitions, rhythmic spike-wave discharges increase **line length**, "
                "**signal variance**, and **theta/delta relative power** across focal channels (`max` across channels) "
                "relative to resting alpha rhythms."
            )

    l1, l2 = st.columns(2)
    with l1:
        loss_fig = go.Figure()
        loss_fig.add_trace(go.Scatter(x=cnn_df["epoch"], y=cnn_df["train_loss"], name="Train Loss (DEMO)", line=dict(color="#14B8A6", width=2.2)))
        loss_fig.add_trace(go.Scatter(x=cnn_df["epoch"], y=cnn_df["val_loss"], name="Val Loss (DEMO)", line=dict(color="#F59E0B", width=2.2, dash="dot")))
        loss_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", title="CNN Training vs Validation Loss (DEMO)", xaxis_title="Epoch", yaxis_title="Loss", height=300)
        st.plotly_chart(loss_fig, width="stretch")
    with l2:
        acc_fig = go.Figure()
        acc_fig.add_trace(go.Scatter(x=cnn_df["epoch"], y=cnn_df["train_acc"], name="Train Acc (DEMO)", line=dict(color="#22C55E", width=2.2)))
        acc_fig.add_trace(go.Scatter(x=cnn_df["epoch"], y=cnn_df["val_acc"], name="Val Acc (DEMO)", line=dict(color="#3B82F6", width=2.2, dash="dot")))
        acc_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", title="CNN Training vs Validation Accuracy (DEMO)", xaxis_title="Epoch", yaxis_title="Accuracy", height=300)
        st.plotly_chart(acc_fig, width="stretch")

    # Example EEG window + mock saliency heatmap
    ex_mat, ex_chs = get_six_channel_eeg_window("seizure", sfreq=128.0, duration_sec=4.0)
    saliency = np.abs(ex_mat)
    saliency = saliency / (np.max(saliency) + 1e-9)
    sal_fig = px.imshow(
        saliency[:, ::4],
        y=ex_chs,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Mock Attention / Saliency Heatmap Overlay on 4s Example EEG Window (DEMO)",
        labels=dict(x="Time Bin", y="Channel", color="Saliency"),
    )
    sal_fig.update_layout(template="plotly_dark" if theme == "dark" else "plotly_white", height=260)
    st.plotly_chart(sal_fig, width="stretch")
