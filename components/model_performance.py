"""Model performance view for NeuroMitra displaying only team-supplied evaluation metrics."""

import json
import math
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from components.api_client import fetch_model_status

NOT_AVAILABLE_TEXT = "Not available yet"

CLASSIFICATION_METRIC_SPECS = (
    {
        "key": "accuracy",
        "label": "Accuracy",
        "icon": ":material/verified:",
        "description": "Overall proportion of correctly classified EEG windows on patient-wise holdout data.",
    },
    {
        "key": "precision",
        "label": "Precision",
        "icon": ":material/target:",
        "description": "Proportion of predicted seizure alerts that correspond to true seizure events.",
    },
    {
        "key": "recall",
        "label": "Recall",
        "icon": ":material/search_check:",
        "description": "Proportion of true seizure windows correctly recalled by the classifier.",
    },
    {
        "key": "f1_score",
        "label": "F1-Score",
        "icon": ":material/balance:",
        "description": "Harmonic mean of precision and recall for seizure-class predictions.",
    },
)

METRIC_SPECS = (
    {
        "key": "seizure_sensitivity",
        "label": "Seizure Sensitivity",
        "icon": ":material/radar:",
        "description": (
            "Proportion of true seizure events correctly detected by the model "
            "during evaluation. Higher sensitivity reduces missed seizure events."
        ),
    },
    {
        "key": "false_alarms_per_hour",
        "label": "False Alarms per Hour",
        "icon": ":material/notifications_paused:",
        "description": (
            "Average number of false seizure alerts triggered per hour of EEG "
            "monitoring. Lower values reduce caregiver alert fatigue."
        ),
    },
    {
        "key": "detection_delay_seconds",
        "label": "Detection Delay",
        "icon": ":material/timer:",
        "description": (
            "Average elapsed time (in seconds) from seizure onset to alert "
            "triggering. Lower delay enables faster caregiver response."
        ),
    },
)


def get_supplied_model_evaluation_metrics() -> dict[str, Any] | None:
    """Fetch evaluation results from the FastAPI backend /model-status if available.

    Returns None when the backend is unreachable or when the model/evaluation team
    has not supplied real patient-wise holdout results in model_performance_metrics.
    """
    resp = fetch_model_status()
    if not resp.get("ok") or not isinstance(resp.get("data"), dict):
        return None
    eval_metrics = resp["data"].get("evaluation_metrics")
    if isinstance(eval_metrics, dict):
        return eval_metrics
    return None


def format_evaluation_metric(raw_value: Any, metric_key: str) -> str:
    """Format a supplied evaluation metric, or return 'Not available yet' if absent/invalid."""
    if raw_value is None or isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        return NOT_AVAILABLE_TEXT

    val = float(raw_value)
    if math.isnan(val) or math.isinf(val) or val < 0:
        return NOT_AVAILABLE_TEXT

    if metric_key in {"seizure_sensitivity", "accuracy", "precision", "recall", "f1_score"}:
        if val <= 1.0:
            return f"{val:.1%}"
        if val <= 100.0:
            return f"{val:.1f}%"
        return NOT_AVAILABLE_TEXT

    if metric_key == "false_alarms_per_hour":
        return f"{val:.2f} / hr"

    if metric_key == "detection_delay_seconds":
        return f"{val:.1f} s"

    return str(val)


def parse_supplied_evaluation_json(uploaded_file) -> tuple[dict[str, Any] | None, str | None]:
    """Safely parse a JSON evaluation file supplied by the model/evaluation team."""
    if uploaded_file is None:
        return None, None

    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) == 0:
        return None, "The uploaded evaluation file is empty (0 bytes)."

    try:
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Could not parse evaluation JSON: {exc}"

    if not isinstance(payload, dict):
        return None, "Evaluation JSON must be an object (key-value mapping)."

    return payload, None


def extract_supplied_chart_df(payload: dict[str, Any]) -> pd.DataFrame | None:
    """Build a DataFrame for charting only if the team supplied evaluation records."""
    records = payload.get("records")
    if not isinstance(records, list) or len(records) == 0:
        return None

    try:
        df = pd.DataFrame(records)
    except ValueError:
        return None

    if df.empty or df.shape[1] < 2:
        return None

    return df


def render_model_performance_section(supplied_metrics: dict[str, Any] | None = None) -> None:
    """Render the NeuroMitra Model Performance page without inventing numbers."""
    st.subheader("Model Performance", icon=":material/analytics:")

    st.info(
        "Evaluation must use **patient-wise holdout testing**—measuring performance strictly on "
        "people who were completely excluded from model training. This prevents subject-level data "
        "leakage and reflects generalization to unseen individuals.",
        title="Evaluation Protocol: Patient-Wise Holdout Testing",
        icon=":material/groups:",
    )

    with st.container(border=True):
        st.markdown("**Supplied Evaluation Data Input (Model / Evaluation Team)**")
        st.caption(
            "Values are displayed only when supplied by the model/evaluation team. "
            "Unprovided metrics show 'Not available yet' instead of invented numbers."
        )
        uploaded_eval = st.file_uploader(
            "Upload evaluation summary JSON (optional)",
            type=["json"],
            key="eval_metrics_json_uploader",
            help=(
                "Optional JSON keys: seizure_sensitivity, false_alarms_per_hour, "
                "detection_delay_seconds, and optional records list."
            ),
        )

    active_payload: dict[str, Any] = {}
    if uploaded_eval is not None:
        parsed, error_msg = parse_supplied_evaluation_json(uploaded_eval)
        if error_msg is not None:
            st.error(error_msg, title="Invalid Evaluation File", icon=":material/error:")
        elif parsed is not None:
            active_payload = parsed
    elif supplied_metrics is not None:
        active_payload = supplied_metrics
    else:
        backend_metrics = get_supplied_model_evaluation_metrics()
        if isinstance(backend_metrics, dict):
            active_payload = backend_metrics

    # Simple cards for the three project evaluation measures
    cols = st.columns(3)
    for col, spec in zip(cols, METRIC_SPECS):
        formatted_val = format_evaluation_metric(active_payload.get(spec["key"]), spec["key"])
        with col:
            with st.container(border=True, height="stretch"):
                st.markdown(f"{spec['icon']} **{spec['label']}**")
                st.metric(
                    label=spec["label"],
                    value=formatted_val,
                    label_visibility="collapsed",
                )
                st.caption(spec["description"])

    cls_cols = st.columns(4)
    for col, spec in zip(cls_cols, CLASSIFICATION_METRIC_SPECS):
        formatted_val = format_evaluation_metric(active_payload.get(spec["key"]), spec["key"])
        with col:
            with st.container(border=True, height="stretch"):
                st.markdown(f"{spec['icon']} **{spec['label']}**")
                st.metric(
                    label=spec["label"],
                    value=formatted_val,
                    label_visibility="collapsed",
                )
                st.caption(spec["description"])

    # Chart based strictly on supplied data (never invented)
    with st.container(border=True):
        st.subheader("Supplied Holdout Evaluation Chart", icon=":material/bar_chart:")
        chart_df = extract_supplied_chart_df(active_payload)
        if chart_df is None:
            st.caption(
                "No supplied evaluation record series available yet. A chart will appear here "
                "only when the model/evaluation team supplies holdout record data."
            )
            return

        numeric_cols = chart_df.select_dtypes(include="number").columns.tolist()
        label_cols = [c for c in chart_df.columns if c not in numeric_cols]

        if not numeric_cols:
            st.warning(
                "Supplied evaluation records contain no numeric columns to plot.",
                icon=":material/warning:",
            )
            return

        x_col = label_cols[0] if label_cols else chart_df.index.name or "Record"
        plot_df = chart_df if label_cols else chart_df.reset_index(names=x_col)
        y_col = st.selectbox(
            "Choose supplied metric to chart",
            options=numeric_cols,
            key="supplied_eval_chart_metric",
        )

        clean_series = pd.to_numeric(plot_df[y_col], errors="coerce").replace(
            [float("inf"), float("-inf")], float("nan")
        )
        if clean_series.dropna().empty:
            st.warning(
                f"Supplied column '{y_col}' contains no finite numeric values to plot.",
                icon=":material/warning:",
            )
            return

        plot_df = plot_df.assign(**{y_col: clean_series}).dropna(subset=[y_col])

        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            title=f"Supplied Holdout Evaluation — {y_col}",
            color_discrete_sequence=["#2563EB"],
        )
        fig.update_layout(
            xaxis_title=str(x_col),
            yaxis_title=str(y_col),
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(
            fig,
            width="stretch",
            alt=f"Bar chart of supplied holdout evaluation metric {y_col} across {x_col}",
        )

    # Also surface real cached GroupKFold evaluation output if present in ml/eval_cached_output.txt
    from ml.eeg_processor import load_cached_evaluation_report

    cached = load_cached_evaluation_report()
    if cached and cached.get("roc_auc") is not None:
        with st.container(border=True):
            st.subheader("Cached Patient-Wise GroupKFold Evaluation (ml/eval_cached_output.txt)", icon=":material/fact_check:")
            st.caption(
                f"Source: `{cached['source_file']}` — measured across "
                f"{cached.get('patients', '?')} CHB-MIT patients and {cached.get('windows', '?'):,} windows "
                f"({cached.get('seizure_windows', '?'):,} seizure windows)."
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Patient-Wise ROC-AUC", f"{cached['roc_auc']:.4f}", border=True)
            c2.metric("Patient-Wise PR-AUC", f"{cached['pr_auc']:.4f}", border=True)
            c3.metric("Patients Evaluated", str(cached.get("patients", "—")), border=True)

            if cached.get("thresholds"):
                thr_df = pd.DataFrame(cached["thresholds"])
                st.dataframe(thr_df, width="stretch", hide_index=True)
