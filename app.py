"""NeuroMitra - Clinical EEG Seizure Detection & Caregiver Alert System (Streamlit)."""

import io

import numpy as np
import pandas as pd
import streamlit as st

from backend.database import init_db
from components.auth import logout, render_login_page
from components.charts import (
    create_eeg_waveform_figure,
    create_readiness_gauge,
    create_trend_chart,
    create_waveform_chart,
)
from components.model_performance import render_model_performance_section
from components.prediction_panel import render_prediction_results_panel
from components.sidebar import render_sidebar
from components.status_cards import STATUS_OPTIONS, display_status_card
from components.ui_kit import inject_theme_css, page_header
from components.views_primary import (
    render_live_monitor_view,
    render_model_insights_view,
    render_overview_view,
    render_performance_view,
    render_two_hours_view,
)
from components.views_secondary import (
    render_alerts_caregiver_view,
    render_data_pipeline_view,
    render_settings_about_view,
    render_signal_quality_view,
)
from mock_data import get_initial_alerts, get_uncertain_segments

# 1. Configure the page (must be the first Streamlit command)
st.set_page_config(
    page_title="NeuroMitra | EEG Seizure Monitoring Dashboard",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="auto",
)


def apply_custom_css() -> None:
    """Backward-compatible helper delegating to the active NeuroMitra theme injector."""
    inject_theme_css(st.session_state.get("nm_theme", "dark"))


@st.cache_data
def load_sample_data(days: int) -> pd.DataFrame:
    """Generate sample daily wellness metrics using Pandas and NumPy."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days)
    modes = rng.choice(["Deep Focus", "Mindful Break", "Evening Wind-down"], size=days)

    return pd.DataFrame(
        {
            "Date": dates,
            "Session Mode": modes,
            "Focus Score": np.clip(rng.normal(76, 8, size=days).round(1), 40, 98),
            "Calmness Score": np.clip(rng.normal(72, 9, size=days).round(1), 35, 98),
            "Readiness Score": np.clip(rng.normal(78, 7, size=days).round(1), 45, 99),
            "Session Minutes": rng.integers(15, 65, size=days),
        }
    )


@st.cache_data
def load_sample_alerts() -> pd.DataFrame:
    """Generate clearly labelled DEMO caregiver alert records for UI testing."""
    return pd.DataFrame(
        {
            "Alert ID": ["DEMO-1042", "DEMO-1041", "DEMO-1040", "DEMO-1039"],
            "Label": ["DEMO", "DEMO", "DEMO", "DEMO"],
            "Segment": ["SEG-201 (Demo)", "SEG-202 (Demo)", "SEG-203 (Demo)", "SEG-204 (Demo)"],
            "Category": [
                "Simulated Seizure Alert",
                "Simulated Signal Review",
                "Simulated Noise Check",
                "Simulated Sensor Check",
            ],
            "Severity": ["High", "Moderate", "Low", "Low"],
            "Status": ["Active", "Active", "Acknowledged", "Acknowledged"],
            "Recommended Action": [
                "Notify caregiver (UI demo only)",
                "Human review requested (UI demo only)",
                "Inspect segment trace (UI demo only)",
                "Check sensor contact (UI demo only)",
            ],
        }
    )


def get_real_model_inference_output() -> dict:
    """Placeholder boundary for real backend model inference (separate from mock UI controls).

    Does NOT generate fake predictions or confidence scores. Replace the return values
    below with the actual response from your team's ML inference service once connected.
    """
    return {
        "prediction_label": None,
        "confidence": None,
        "signal_quality_ok": True,
    }


def render_mock_prediction_controls() -> dict:
    """Render clearly marked mock/demo input controls for testing the prediction panel."""
    with st.container(border=True, key="mock_prediction_controls"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Mock / Demo Prediction Input Controls**")
            st.badge("UI TESTING ONLY", icon=":material/science:", color="orange")

        st.caption(
            "Kept strictly separate from real model inference. Use these controls to test valid "
            "labels, missing/invalid outputs, optional confidence, and signal-quality failures."
        )

        source_mode = st.segmented_control(
            "Prediction input source",
            options=["Mock UI Test Input", "Real Model Inference Slot (Not Connected)"],
            default="Mock UI Test Input",
            key="prediction_source_mode",
        )

        if source_mode == "Real Model Inference Slot (Not Connected)":
            real_output = get_real_model_inference_output()
            return {**real_output, "is_mock_input": False}

        c1, c2, c3 = st.columns(3, vertical_alignment="center")
        with c1:
            raw_choice = st.selectbox(
                "Mock prediction label",
                options=["NORMAL", "SEIZURE ALERT", "UNCERTAIN", "(Missing / None)", "INVALID_LABEL"],
                key="mock_prediction_label",
            )
            prediction_label = None if raw_choice == "(Missing / None)" else raw_choice

        with c2:
            provide_conf = st.checkbox(
                "Include optional confidence value",
                value=False,
                key="mock_include_confidence",
            )
            if provide_conf:
                confidence = st.number_input(
                    "Mock confidence (0.0 to 1.0)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.05,
                    key="mock_confidence_value",
                )
            else:
                confidence = None

        with c3:
            signal_quality_ok = st.toggle(
                "Signal-quality check passed",
                value=True,
                key="mock_signal_quality_ok",
                help="Turn off to test automatic fallback to UNCERTAIN when signal quality fails.",
            )

        return {
            "prediction_label": prediction_label,
            "confidence": confidence,
            "signal_quality_ok": signal_quality_ok,
            "is_mock_input": True,
        }


def render_overview_page(
    filtered_df: pd.DataFrame,
    show_raw_data: bool,
    active_status: str = "NORMAL",
    is_demo: bool = True,
) -> None:
    """Render the main Overview clinical dashboard page."""
    st.subheader("Segment Screening Status", icon=":material/health_and_safety:")
    display_status_card(
        active_status,
        is_active=True,
        is_demo=is_demo,
        segment_id="SEG-204",
        variant="banner",
    )

    status_cols = st.columns(3)
    for col, status_name in zip(status_cols, STATUS_OPTIONS):
        with col:
            display_status_card(
                status_name,
                is_active=(status_name == active_status),
                is_demo=is_demo,
                segment_id="SEG-204",
                variant="card",
            )

    pred_col, ctrl_col = st.columns([1.25, 1])
    with ctrl_col:
        pred_inputs = render_mock_prediction_controls()
    with pred_col:
        render_prediction_results_panel(
            prediction_label=pred_inputs["prediction_label"],
            confidence=pred_inputs["confidence"],
            signal_quality_ok=pred_inputs["signal_quality_ok"],
            is_mock_input=pred_inputs["is_mock_input"],
        )

    st.subheader("Wellness Overview (DEMO Data)", icon=":material/dashboard:")

    # Top summary KPI cards (preserving existing metrics)
    latest = filtered_df.iloc[-1]
    previous = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        label="Focus Score",
        value=f"{latest['Focus Score']:.1f}",
        delta=f"{latest['Focus Score'] - previous['Focus Score']:+.1f}",
        border=True,
    )
    col2.metric(
        label="Calmness Score",
        value=f"{latest['Calmness Score']:.1f}",
        delta=f"{latest['Calmness Score'] - previous['Calmness Score']:+.1f}",
        border=True,
    )
    col3.metric(
        label="Readiness Score",
        value=f"{latest['Readiness Score']:.1f}",
        delta=f"{latest['Readiness Score'] - previous['Readiness Score']:+.1f}",
        border=True,
    )
    col4.metric(
        label="Total Session Time",
        value=f"{int(filtered_df['Session Minutes'].sum())} min",
        delta=f"{len(filtered_df)} sessions",
        border=True,
    )

    # Trend & Readiness gauge charts
    chart_col, gauge_col = st.columns([2, 1])

    with chart_col:
        with st.container(border=True):
            trend_fig = create_trend_chart(filtered_df)
            st.plotly_chart(
                trend_fig,
                width="stretch",
                alt="Daily Focus and Calmness score trends over the selected date range",
            )

    with gauge_col:
        with st.container(border=True):
            gauge_fig = create_readiness_gauge(float(latest["Readiness Score"]))
            st.plotly_chart(
                gauge_fig,
                width="stretch",
                alt="Current Cognitive Readiness gauge score out of 100",
            )

    # Session history & Quick Wellness Check-in side by side
    history_col, checkin_col = st.columns([3, 2])

    with history_col:
        if show_raw_data:
            with st.container(border=True):
                st.subheader("DEMO Sample Session History", icon=":material/table_chart:")
                st.dataframe(
                    filtered_df,
                    width="stretch",
                    hide_index=True,
                    alt="Sample daily focus, calmness, readiness, and session duration history",
                )
        else:
            with st.container(border=True):
                st.subheader("Session Summary", icon=":material/info:")
                st.caption("Enable 'Show raw data table' in the sidebar to inspect individual session rows.")

    with checkin_col:
        with st.container(border=True):
            st.subheader("Quick Wellness Check-in", icon=":material/fact_check:")
            if "checkins" not in st.session_state:
                st.session_state.checkins = []

            with st.form("checkin_form"):
                mood = st.select_slider(
                    "How are you feeling right now?",
                    options=["Very Stressed", "Tired", "Neutral", "Calm", "Energized"],
                    value="Calm",
                )
                focus_level = st.slider("Self-reported focus (1 - 10)", 1, 10, 7)
                notes = st.text_input("Optional note", placeholder="e.g., Ready for afternoon routine")
                submitted = st.form_submit_button("Save Check-in", type="primary", width="stretch")

            if submitted:
                st.session_state.checkins.append(
                    {
                        "Mood": mood,
                        "Focus (1-10)": focus_level,
                        "Note": notes or "—",
                    }
                )
                st.success("Check-in saved for this session!", icon=":material/check_circle:")

            if st.session_state.checkins:
                st.caption("Recent Check-ins")
                st.dataframe(
                    pd.DataFrame(st.session_state.checkins),
                    width="stretch",
                    hide_index=True,
                    alt="User-submitted wellness check-ins from the current session",
                )


def parse_uploaded_eeg_csv(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    """Safely parse an uploaded CSV file without assuming any column layout.

    Returns (dataframe, error_message). One of the two will be None.
    """
    if uploaded_file is None:
        return None, None

    if not uploaded_file.name.lower().endswith(".csv"):
        return None, "Invalid file format. Please upload a file with a .csv extension."

    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) == 0:
        return None, "The uploaded CSV file is empty (0 bytes). Please upload a non-empty CSV file."

    if b"\x00" in raw_bytes:
        return None, "Invalid file content: binary data detected. Please upload a plain-text CSV file."

    text = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None or not text.strip():
        return None, "The uploaded CSV file could not be decoded or contains only whitespace."

    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError:
        return None, "No columns or data were found in the uploaded CSV file."
    except pd.errors.ParserError as exc:
        return None, f"Invalid CSV structure: {exc}"
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not read the uploaded CSV file: {exc}"

    if df.shape[1] == 0:
        return None, "The uploaded CSV file has 0 columns."

    # Normalize column names to strings so arbitrary layouts work safely in widgets
    df.columns = [str(col) for col in df.columns]

    if df.shape[0] == 0:
        return None, (
            f"The file '{uploaded_file.name}' has column headers "
            f"({', '.join(df.columns[:8])}) but 0 data rows."
        )

    return df, None


def build_column_inspection_table(df: pd.DataFrame) -> pd.DataFrame:
    """Inspect arbitrary CSV columns and summarize types and missing values."""
    rows = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        sample_val = str(non_null.iloc[0])[:40] if not non_null.empty else "— (all missing)"
        is_numeric = bool(pd.api.types.is_numeric_dtype(series))
        if not is_numeric and not non_null.empty:
            converted = pd.to_numeric(non_null.head(20), errors="coerce")
            is_numeric = bool(converted.notna().all())

        rows.append(
            {
                "Column Name": col,
                "Detected Type": str(series.dtype),
                "Numeric Signal Candidate": "Yes" if is_numeric else "No",
                "Missing Values": missing_count,
                "Sample Value": sample_val,
            }
        )
    return pd.DataFrame(rows)


def render_eeg_csv_uploader_section() -> tuple[pd.DataFrame, str, str, int, str] | None:
    """Render the CSV upload, inspection, and column-mapping section on EEG Monitoring.

    Returns (plot_df, x_label, signal_col, col_missing, missing_strategy) when a valid
    numeric signal column is ready to plot, or None when no uploaded data is available.
    """
    with st.container(border=True):
        st.subheader("Upload EEG CSV (Frontend Demo Inspector)", icon=":material/upload_file:")
        st.info(
            "Uploading a CSV file here only previews the data, inspects columns, and plots a selected "
            "signal column for the frontend demo. **Uploading a CSV alone does not perform seizure "
            "detection or provide a medical diagnosis.**",
            title="Frontend Inspection Only — No Automatic Seizure Detection",
            icon=":material/info:",
        )

        uploaded_file = st.file_uploader(
            "Choose a CSV file containing EEG or time-series signal data",
            type=["csv"],
            key="eeg_csv_uploader",
            help="Any CSV column layout is accepted. You can inspect and map the signal column after upload.",
        )

        if uploaded_file is None:
            st.caption(
                "No CSV uploaded yet. Showing SAMPLE DATA waveform below until you upload a `.csv` file."
            )
            return None

        df, error_msg = parse_uploaded_eeg_csv(uploaded_file)
        if error_msg is not None:
            st.error(error_msg, title="CSV Validation Issue", icon=":material/error:")
            return None

        assert df is not None  # Guaranteed when error_msg is None

        total_missing = int(df.isna().sum().sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Uploaded Filename", uploaded_file.name, border=True)
        m2.metric("Rows", f"{df.shape[0]:,}", border=True)
        m3.metric("Columns", f"{df.shape[1]:,}", border=True)
        m4.metric("Missing Values", f"{total_missing:,}", border=True)

        if total_missing > 0:
            st.warning(
                f"Detected {total_missing:,} missing value(s) across the uploaded dataset. "
                "The preview handles missing values safely without crashing.",
                icon=":material/warning:",
            )

        st.markdown("**Data Preview (First 10 Rows)**")
        st.dataframe(
            df.head(10),
            width="stretch",
            hide_index=True,
            alt="Preview of the first 10 rows of the uploaded EEG CSV file",
        )

        st.markdown("**Column Inspection & Signal Mapping**")
        inspection_df = build_column_inspection_table(df)
        st.dataframe(
            inspection_df,
            width="stretch",
            hide_index=True,
            alt="Inspection table showing column names, data types, missing counts, and sample values",
        )

        with st.expander("How to map the right EEG signal column", icon=":material/help:"):
            st.markdown(
                """
                NeuroMitra does **not** assume fixed CSV column names. Use the inspection table above to pick your columns:
                1. **Signal column:** Choose a column where **Numeric Signal Candidate** is `Yes` (for example, `EEG`, `Fp1`, `C3`, `ch1`, or `signal`). Avoid IDs, text labels, or timestamps.
                2. **Time / sample column (optional):** Choose a timestamp or sample-index column for the X-axis, or keep `Row Index (0, 1, 2...)` if your CSV only has signal values.
                3. **Missing values:** If your mapped column contains gaps (`NaN`), pick how to handle them for the visual preview (`Drop missing rows`, `Forward-fill`, or `Linear interpolation`).
                4. **Future backend hookup:** Once your team connects an ML/signal-processing backend, this selected signal column name will be passed along with the CSV so the backend knows which column to segment and analyze.
                """
            )

        numeric_candidates = inspection_df.loc[
            inspection_df["Numeric Signal Candidate"] == "Yes", "Column Name"
        ].tolist()
        default_signal_index = (
            df.columns.tolist().index(numeric_candidates[0]) if numeric_candidates else 0
        )

        map_col1, map_col2, map_col3 = st.columns(3)
        with map_col1:
            signal_col = st.selectbox(
                "Choose EEG signal column to plot",
                options=df.columns.tolist(),
                index=default_signal_index,
                key="mapped_eeg_signal_col",
            )
        with map_col2:
            x_axis_options = ["Row Index (0, 1, 2...)"] + [
                c for c in df.columns.tolist() if c != signal_col
            ]
            x_col = st.selectbox(
                "Map time / X-axis column (optional)",
                options=x_axis_options,
                index=0,
                key="mapped_eeg_x_col",
            )
        with map_col3:
            missing_strategy = st.selectbox(
                "Missing value handling (preview)",
                options=["Drop missing rows", "Forward-fill", "Linear interpolation"],
                index=0,
                key="mapped_eeg_missing_strategy",
            )

        numeric_signal = pd.to_numeric(df[signal_col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        col_missing = int(numeric_signal.isna().sum())

        if numeric_signal.dropna().empty:
            st.warning(
                f"Column '{signal_col}' has no valid numeric values to plot. "
                "Please choose a numeric signal column from the inspection table above.",
                icon=":material/warning:",
            )
            return None

        if x_col == "Row Index (0, 1, 2...)":
            x_values = pd.Series(np.arange(len(df)), name="Sample Index")
            x_label = "Sample Index"
        else:
            x_values = df[x_col]
            x_label = x_col

        plot_df = pd.DataFrame({x_label: x_values, signal_col: numeric_signal})

        if missing_strategy == "Drop missing rows":
            plot_df = plot_df.dropna(subset=[x_label, signal_col])
        elif missing_strategy == "Forward-fill":
            plot_df = plot_df.dropna(subset=[x_label])
            plot_df[signal_col] = plot_df[signal_col].ffill().bfill()
        elif missing_strategy == "Linear interpolation":
            plot_df = plot_df.dropna(subset=[x_label])
            plot_df[signal_col] = plot_df[signal_col].interpolate(
                method="linear", limit_direction="both"
            )

        if plot_df.empty or plot_df[signal_col].dropna().empty:
            st.warning(
                "No valid rows remain after applying missing-value handling.",
                icon=":material/warning:",
            )
            return None

        return plot_df, x_label, signal_col, col_missing, missing_strategy


def render_eeg_monitoring_page(
    active_status: str = "NORMAL",
    is_demo: bool = True,
) -> None:
    """Render the EEG Monitoring view with CSV upload and interactive Plotly waveform."""
    st.subheader("EEG Signal Monitoring", icon=":material/monitor_heart:")
    display_status_card(
        active_status,
        is_active=True,
        is_demo=is_demo,
        segment_id="SEG-204",
        variant="banner",
    )

    uploaded_result = render_eeg_csv_uploader_section()

    with st.container(border=True):
        if uploaded_result is not None:
            plot_df, x_label, signal_col, col_missing, missing_strategy = uploaded_result
            preview_df = plot_df.head(500)

            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("Interactive EEG Waveform", icon=":material/ssid_chart:")
                st.badge("UPLOADED CSV", icon=":material/check_circle:", color="blue")

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Valid Samples Plotted", f"{len(preview_df):,}", border=True)
            s2.metric("Signal Min", f"{preview_df[signal_col].min():.3f}", border=True)
            s3.metric("Signal Max", f"{preview_df[signal_col].max():.3f}", border=True)
            s4.metric("Signal Mean", f"{preview_df[signal_col].mean():.3f}", border=True)

            fig = create_eeg_waveform_figure(
                preview_df,
                x_col=x_label,
                y_col=signal_col,
                title=f"EEG Signal Waveform — {signal_col}",
                x_label=x_label,
                y_label=f"{signal_col} (Signal Value)",
                line_color="#2563EB",
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt=f"Interactive Plotly waveform of uploaded signal column {signal_col}",
            )
            st.caption(
                f"Signal visualization only — not a medical diagnosis. Showing {len(preview_df):,} of "
                f"{len(plot_df):,} valid samples for '{signal_col}' ({col_missing:,} missing/non-numeric "
                f"entries handled via '{missing_strategy}')."
            )
        else:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("Interactive EEG Waveform", icon=":material/ssid_chart:")
                st.badge("DEMO / SAMPLE DATA", icon=":material/science:", color="orange")

            frequency = st.slider(
                "Adjust sample wave frequency (Hz)",
                min_value=1.0,
                max_value=30.0,
                value=10.0,
                step=0.5,
            )
            st.plotly_chart(
                create_waveform_chart(frequency),
                width="stretch",
                alt="Sample simulated EEG waveform clearly labelled DEMO and SAMPLE DATA",
            )
            st.caption(
                "Signal visualization only — displaying synthetic DEMO / SAMPLE DATA because no valid "
                "EEG CSV signal column is currently plotted. This visualization is not a medical diagnosis."
            )


def reset_demo_alerts_state() -> None:
    """Callback to reset simulated caregiver alerts and demo prediction state safely."""
    st.session_state["caregiver_alerts"] = load_sample_alerts().copy()
    st.session_state["demo_mode_enabled"] = True
    st.session_state["demo_segment_status"] = "NORMAL"
    st.session_state["alert_severity_filter"] = "All"
    st.session_state["demo_event_time_input"] = ""
    st.session_state["demo_alerts_reset_notice"] = True


def render_caregiver_alert_status_panel(
    prediction_status: str,
    *,
    segment_id: str = "SEG-204",
    event_time: str | None = None,
    is_demo: bool = True,
) -> None:
    """Display the Caregiver Alerts panel for NORMAL, SEIZURE ALERT, or UNCERTAIN."""
    normalized = prediction_status.strip().upper() if isinstance(prediction_status, str) else "UNCERTAIN"
    if normalized not in STATUS_OPTIONS:
        normalized = "UNCERTAIN"

    cleaned_time = event_time.strip() if isinstance(event_time, str) and event_time.strip() else "Not provided"
    demo_tag = "DEMO" if is_demo else "SIMULATED DEMO"

    if normalized == "SEIZURE ALERT":
        with st.container(border=True, key="caregiver_alert_seizure"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{demo_tag}: SEIZURE ALERT", icon=":material/warning:", color="red")
                st.badge("NOTIFY CAREGIVER", icon=":material/notifications_active:", color="red")

            st.error(
                f"Potential seizure activity detected in segment **{segment_id}**. "
                "Please notify the designated caregiver immediately to check in and review this segment. "
                "(Screening alert only — not a confirmed medical diagnosis.)",
                title=f"[{demo_tag}] Caregiver Notification Needed — {segment_id}",
                icon=":material/warning:",
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Segment Identifier", segment_id, border=True)
            m2.metric("Event Time", cleaned_time, border=True)
            m3.metric("Alert Action", "Notify Caregiver (Demo UI)", border=True)

    elif normalized == "NORMAL":
        with st.container(border=True, key="caregiver_alert_normal"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{demo_tag}: NORMAL", icon=":material/check_circle:", color="green")
                st.badge("NO ALERT RAISED", icon=":material/notifications_off:", color="gray")

            st.success(
                f"No alert is raised for segment **{segment_id}**. "
                "No seizure pattern was detected in this segment.",
                title=f"[{demo_tag}] No Caregiver Alert Raised — {segment_id}",
                icon=":material/check_circle:",
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Segment Identifier", segment_id, border=True)
            m2.metric("Event Time", cleaned_time, border=True)
            m3.metric("Alert Action", "No Alert Raised", border=True)

    else:
        with st.container(border=True, key="caregiver_alert_uncertain"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"{demo_tag}: UNCERTAIN", icon=":material/help:", color="orange")
                st.badge("HUMAN REVIEW REQUIRED", icon=":material/person_search:", color="orange")

            st.warning(
                f"Human review is required for segment **{segment_id}** because the signal is poor or noisy "
                "(or model output is unavailable). **A confirmed seizure alert has not been raised.**",
                title=f"[{demo_tag}] Human Review Requested — {segment_id}",
                icon=":material/person_search:",
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Segment Identifier", segment_id, border=True)
            m2.metric("Event Time", cleaned_time, border=True)
            m3.metric("Alert Action", "Request Human Review", border=True)


def render_caregiver_alerts_page(
    active_status: str = "NORMAL",
    is_demo: bool = True,
) -> None:
    """Render the Caregiver Alerts triage and acknowledgment view using active prediction state."""
    header_col, reset_col = st.columns([3, 1], vertical_alignment="center")
    with header_col:
        st.subheader("Caregiver Alerts & Triage (DEMO)", icon=":material/notifications_active:")
    with reset_col:
        st.button(
            "Reset Demo Alerts",
            key="reset_demo_alerts_btn",
            icon=":material/restart_alt:",
            on_click=reset_demo_alerts_state,
            width="stretch",
        )

    if st.session_state.pop("demo_alerts_reset_notice", False):
        st.toast("Demo alerts and prediction state reset to NORMAL.", icon=":material/restart_alt:")

    st.info(
        "All alerts on this page are **DEMO** simulations derived from the active frontend prediction "
        "state (switchable in the sidebar **Demo Mode** controls). **No SMS, WhatsApp messages, emails, "
        "or emergency calls are sent.**",
        title="DEMO Simulation Only — No External Notifications Sent",
        icon=":material/info:",
    )

    event_time_input = st.text_input(
        "Optional event time for demo testing (leave blank if unavailable)",
        placeholder="e.g., 14:22:10 UTC (leave empty to show 'Not provided')",
        key="demo_event_time_input",
    )

    render_caregiver_alert_status_panel(
        active_status,
        segment_id="SEG-204",
        event_time=event_time_input or None,
        is_demo=is_demo,
    )

    if "caregiver_alerts" not in st.session_state:
        st.session_state.caregiver_alerts = load_sample_alerts().copy()

    alerts_df = st.session_state.caregiver_alerts
    active_count = int((alerts_df["Status"] == "Active").sum())
    high_count = int(((alerts_df["Status"] == "Active") & (alerts_df["Severity"] == "High")).sum())
    acked_count = int((alerts_df["Status"] == "Acknowledged").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("DEMO Active Queue Items", str(active_count), "Needs review" if active_count else "Clear", border=True)
    c2.metric("DEMO High Priority", str(high_count), border=True)
    c3.metric("DEMO Acknowledged", str(acked_count), border=True)

    with st.container(border=True):
        st.markdown("**Simulated Caregiver Alert Log (DEMO)**")
        severity_filter = st.segmented_control(
            "Filter DEMO alerts by severity",
            options=["All", "High", "Moderate", "Low"],
            default="All",
            key="alert_severity_filter",
        )

        if severity_filter and severity_filter != "All":
            visible_alerts = alerts_df[alerts_df["Severity"] == severity_filter]
        else:
            visible_alerts = alerts_df

        st.dataframe(
            visible_alerts,
            width="stretch",
            hide_index=True,
            alt="Simulated DEMO caregiver alert queue showing severity, status, and recommended actions",
        )

    active_ids = alerts_df.loc[alerts_df["Status"] == "Active", "Alert ID"].tolist()
    with st.container(border=True):
        st.subheader("Acknowledge a DEMO Alert", icon=":material/task_alt:")
        if active_ids:
            col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
            with col_sel:
                selected_id = st.selectbox(
                    "Select active DEMO alert ID",
                    options=active_ids,
                    key="selected_alert_id",
                )
            with col_btn:
                if st.button("Acknowledge DEMO Alert", type="primary", width="stretch"):
                    mask = st.session_state.caregiver_alerts["Alert ID"] == selected_id
                    st.session_state.caregiver_alerts.loc[mask, "Status"] = "Acknowledged"
                    st.success(f"DEMO Alert {selected_id} marked as Acknowledged.", icon=":material/check_circle:")
                    st.rerun()
        else:
            st.success("All DEMO alerts in the simulated queue have been acknowledged.", icon=":material/verified:")



def render_two_hour_risk_page(is_demo: bool = True) -> None:
    """Display the 2-hour seizure-risk warning dashboard."""
    st.subheader("Seizure Risk in the Next 2 Hours")

    if is_demo:
        st.warning("DEMO MODE — No validated 2-hour seizure prediction.")
    else:
        st.info("Live API integration is pending.")

    st.caption("A risk warning is different from detecting an ongoing seizure.")

    col1, col2 = st.columns(2)
    col1.metric("2-Hour Seizure Risk", "Unavailable")
    col2.metric("Forecast Horizon", "2 Hours")

    st.warning("Prediction unavailable")
    st.info("EEG data freshness: Waiting for EEG timestamp")
    st.caption("Prediction timestamp: Not available")
    st.info("No live caregiver notifications connected.")

    st.subheader("Safety Information")
    st.caption(
        "This prototype does not diagnose seizures or guarantee advance "
        "warnings. Do not use it for medical decisions or emergency response."
    )


def render_model_performance_page() -> None:
    """Render the Model Performance Metrics page via the reusable component."""
    render_model_performance_section()


def main() -> None:
    """Render the complete 9-page NeuroMitra clinical dashboard."""
    init_db()
    profile = st.session_state.get("auth_user_profile")
    if not st.session_state.get("is_authenticated") or not isinstance(profile, dict):
        render_login_page()
        st.stop()

    role = str(profile.get("role", ""))
    if role not in {"Admin", "Caregiver", "Researcher"}:
        st.error("Your account has an unsupported role. Please contact an administrator.")
        logout()
        st.stop()

    st.session_state.setdefault("nm_theme", "dark")
    st.session_state.setdefault("nm_alerts", get_initial_alerts())
    st.session_state.setdefault("uncertain_segments", get_uncertain_segments())
    st.session_state.setdefault("uncertain_reviews", {})
    st.session_state.setdefault("setting_threshold", 0.65)
    st.session_state.setdefault("setting_k_rule", 3)
    st.session_state.setdefault("setting_units", "µV")

    sidebar_state = render_sidebar()
    page = sidebar_state["page"]
    theme = sidebar_state["theme"]
    is_alert_edge = (
        page == "2 Hours Before Detection"
        and st.session_state.get("sim2h_state") == "Alert fired"
    )
    inject_theme_css(theme, alert_edge=is_alert_edge)

    # Top bar uses the authenticated role; it is not a user-editable display setting.
    tb_search, tb_role, tb_bell, tb_profile, tb_logout = st.columns(
        [2.2, 0.9, 0.8, 1.0, 0.8], vertical_alignment="center"
    )
    search_query = tb_search.text_input(
        "Global search",
        placeholder="Search patient (chb01), recording, or alert...",
        label_visibility="collapsed",
        key="topbar_global_search",
    )
    tb_role.markdown(f"**{role}**")
    def _nav_to(target: str) -> None:
        st.session_state["nav_page"] = target

    active_cnt = sum(1 for a in st.session_state["nm_alerts"] if a["ack_status"] == "Active")
    tb_bell.button(
        f"🔔 {active_cnt}",
        help="Open Alerts & Caregiver",
        width="stretch",
        key="topbar_bell_btn",
        on_click=_nav_to,
        args=("Alerts & Caregiver",),
    )
    tb_profile.button(
        str(profile.get("full_name") or profile["username"]),
        width="stretch",
        key="topbar_profile_btn",
        on_click=_nav_to,
        args=("Settings & About",),
    )
    tb_logout.button(
        "Log out",
        icon=":material/logout:",
        width="stretch",
        key="logout_btn",
        on_click=logout,
    )

    if search_query.strip():
        st.toast(f"Search filter applied: '{search_query.strip()}'", icon=":material/search:")

    page_header(
        breadcrumb=page,
        title=page,
        subtitle=f"Patient {sidebar_state['patient']['label']} · Active Model: {sidebar_state['model_choice']}",
        role=role,
        is_demo=sidebar_state["is_demo"],
        theme=theme,
    )

    ctx = {
        "theme": theme,
        "patient": sidebar_state["patient"],
        "model_choice": sidebar_state["model_choice"],
        "is_demo": sidebar_state["is_demo"],
        "role": role,
        "units": st.session_state.get("setting_units", "µV"),
        "search_query": search_query.strip(),
    }

    if page == "Overview":
        render_overview_view(ctx)
    elif page == "Live EEG Monitor":
        render_live_monitor_view(ctx)
    elif page == "2 Hours Before Detection":
        render_two_hours_view(ctx)
    elif page == "Performance & Evaluation":
        render_performance_view(ctx)
    elif page == "Model Insights":
        render_model_insights_view(ctx)
    elif page == "Signal Quality Review":
        render_signal_quality_view(ctx)
    elif page == "Alerts & Caregiver":
        render_alerts_caregiver_view(ctx)
    elif page == "Data & Pipeline":
        render_data_pipeline_view(ctx)
    elif page == "Settings & About":
        render_settings_about_view(ctx)

    st.html(
        """
        <div class="nm-footer">
            <span>Research prototype. It does not diagnose epilepsy or replace clinical judgement.</span>
            <span class="nm-mono">NeuroMitra · Team TechNova</span>
        </div>
        """
    )


if __name__ == "__main__":
    main()
