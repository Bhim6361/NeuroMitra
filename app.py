"""NeuroMitra - Clinical EEG Seizure Detection & Caregiver Alert System (Streamlit)."""

import io

import numpy as np
import pandas as pd
import streamlit as st

from backend.database import init_db
from components.api_client import (
    create_patient,
    delete_patient,
    fetch_alerts,
    fetch_early_warning_model_status,
    fetch_forecast_history,
    fetch_forecast_model_status,
    fetch_health,
    fetch_model_status,
    fetch_patient_detail,
    fetch_patients,
    fetch_sessions,
    predict_early_seizure_edf,
    predict_eeg,
    predict_forecast,
    update_alert_status,
    update_patient,
    upload_and_predict_forecast,
    upload_eeg_csv,
)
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


def render_backend_error_notice(resp: dict, context: str) -> None:
    """Display a clear, user-friendly notice when a FastAPI request fails."""
    status_code = resp.get("status_code")
    err_msg = resp.get("error") or f"{context} failed."
    if status_code is None:
        st.info(
            f"{context}: {err_msg}",
            icon=":material/cloud_off:",
        )
    elif status_code == 503:
        st.warning(
            f"{context}: {err_msg}",
            icon=":material/database:",
        )
    else:
        st.error(
            f"{context}: {err_msg}",
            icon=":material/error:",
        )


def get_real_model_inference_output() -> dict:
    """Query the latest real backend ML inference result and /model-status availability.

    Does NOT generate fake predictions or confidence scores.
    """
    model_resp = fetch_model_status()
    latest = st.session_state.get("latest_backend_prediction")

    if isinstance(latest, dict) and latest.get("prediction_available"):
        return {
            "prediction_label": latest.get("prediction_label"),
            "confidence": latest.get("confidence"),
            "signal_quality_ok": bool(latest.get("signal_quality_ok", False)),
            "model_status": latest.get("status", "completed"),
            "prediction_available": True,
            "message": latest.get("message"),
            "prediction_id": latest.get("prediction_id"),
        }

    if model_resp.get("ok") and isinstance(model_resp.get("data"), dict):
        ms = model_resp["data"]
        return {
            "prediction_label": None,
            "confidence": None,
            "signal_quality_ok": True,
            "model_status": ms.get("status", "not_configured"),
            "prediction_available": bool(ms.get("prediction_available", False)),
            "message": ms.get("error") or "Run a prediction on uploaded EEG data in EEG Monitoring.",
            "prediction_id": None,
        }

    return {
        "prediction_label": None,
        "confidence": None,
        "signal_quality_ok": True,
        "model_status": "backend_offline",
        "prediction_available": False,
        "message": model_resp.get("error") or "Backend API is not connected.",
        "prediction_id": None,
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
            options=["Mock UI Test Input", "Real Model Inference Slot (Backend API)"],
            default="Mock UI Test Input",
            key="prediction_source_mode",
        )

        if source_mode == "Real Model Inference Slot (Backend API)":
            real_output = get_real_model_inference_output()
            if not real_output.get("prediction_available"):
                st.info(
                    f"Real model status: `{real_output.get('model_status', 'not_configured')}` "
                    f"(`prediction_available=false`). {real_output.get('message', '')}",
                    icon=":material/info:",
                )
            elif real_output.get("prediction_label") is None:
                st.info(
                    "Trained model is ready, and no EEG session has been predicted in this UI session yet. "
                    "Upload an EEG CSV in **EEG Monitoring** and click **Run ML Seizure Prediction**.",
                    icon=":material/psychology:",
                )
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

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Uploaded EEG Sessions (Backend / PostgreSQL)", icon=":material/database:")
            st.badge("LIVE BACKEND", icon=":material/cloud_done:", color="blue")
        with st.spinner("Loading uploaded EEG sessions..."):
            sessions_resp = fetch_sessions(limit=10)
        if sessions_resp.get("ok") and isinstance(sessions_resp.get("data"), dict):
            sessions = sessions_resp["data"].get("sessions", [])
            if sessions:
                summary_rows = [
                    {
                        "Session ID": s.get("id"),
                        "File Name": s.get("file_name"),
                        "Samples": s.get("sample_count"),
                        "Channels": s.get("channel_count"),
                        "Sampling Hz": s.get("sampling_frequency"),
                        "Signal Quality": s.get("signal_quality"),
                        "Upload Status": s.get("upload_status"),
                        "Created At": s.get("created_at"),
                    }
                    for s in sessions
                ]
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
            else:
                st.caption("No EEG sessions have been uploaded to PostgreSQL yet.")
        else:
            render_backend_error_notice(sessions_resp, "Uploaded EEG sessions unavailable")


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

        strategy_map = {
            "Drop missing rows": "drop",
            "Forward-fill": "ffill",
            "Linear interpolation": "interpolate",
        }
        raw_bytes = uploaded_file.getvalue()
        file_fingerprint = f"{uploaded_file.name}:{len(raw_bytes)}"
        if st.session_state.get("last_uploaded_file_fingerprint") != file_fingerprint:
            st.session_state["last_uploaded_file_fingerprint"] = file_fingerprint
            st.session_state["last_uploaded_session_id"] = None

        time_col_name = None if x_col == "Row Index (0, 1, 2...)" else x_col
        channel_candidates = [c for c in numeric_candidates if c != time_col_name]
        if not channel_candidates:
            channel_candidates = [signal_col]

        st.session_state["last_uploaded_csv"] = {
            "raw_bytes": raw_bytes,
            "filename": uploaded_file.name,
            "signal_col": signal_col,
            "time_column": time_col_name,
            "missing_strategy": strategy_map.get(missing_strategy, "interpolate"),
            "numeric_candidates": channel_candidates,
            "df": df,
        }

        return plot_df, x_label, signal_col, col_missing, missing_strategy


def _build_direct_prediction_signal(
    df: pd.DataFrame | None,
    selected_channels: list[str],
    fallback_plot_df: pd.DataFrame,
    signal_col: str,
    missing_strategy: str,
) -> tuple[list[list[float]], list[str]]:
    """Build a finite [channels][samples] matrix for direct /predict without a stored session."""
    if df is not None and selected_channels:
        cols_present = [c for c in selected_channels if c in df.columns]
        if cols_present:
            ch_df = pd.DataFrame(index=df.index)
            for col in cols_present:
                ch_df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

            if missing_strategy == "drop":
                ch_df = ch_df.dropna(axis=0, how="any")
            elif missing_strategy == "ffill":
                ch_df = ch_df.ffill().bfill().dropna(axis=0, how="any")
            else:
                ch_df = ch_df.interpolate(method="linear", axis=0, limit_direction="both").dropna(
                    axis=0, how="any"
                )

            if not ch_df.empty:
                return [ch_df[col].to_numpy(dtype=float).tolist() for col in cols_present], cols_present

    return [fallback_plot_df[signal_col].to_numpy(dtype=float).tolist()], [signal_col]


def _render_backend_prediction_outcome(pred_data: dict) -> None:
    """Display prediction result, missing-model notice, and caregiver alert confirmation."""
    st.session_state["latest_backend_prediction"] = pred_data
    if not pred_data.get("prediction_available"):
        st.warning(
            f"Model prediction unavailable (`prediction_available=false`, "
            f"`status={pred_data.get('status')}`). {pred_data.get('message', '')}",
            title="ML Model Not Configured",
            icon=":material/info:",
        )
        return

    render_prediction_results_panel(
        prediction_label=pred_data.get("prediction_label"),
        confidence=pred_data.get("confidence"),
        signal_quality_ok=bool(pred_data.get("signal_quality_ok", False)),
        is_mock_input=False,
    )
    if pred_data.get("alert_created"):
        st.error(
            f"Caregiver alert created in PostgreSQL (Alert ID: `{pred_data.get('alert_id')}`, "
            f"Prediction ID: `{pred_data.get('prediction_id')}`). No external SMS/call sent.",
            icon=":material/notifications_active:",
        )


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

    if uploaded_result is not None:
        plot_df, _x_label, signal_col, _col_missing, _missing_strategy = uploaded_result
        csv_meta = st.session_state.get("last_uploaded_csv", {})
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("Backend Persistence & ML Screening (FastAPI)", icon=":material/cloud_upload:")
                st.badge("FASTAPI + SUPABASE", icon=":material/hub:", color="blue")

            sf_col1, sf_col2 = st.columns(2, vertical_alignment="center")
            with sf_col1:
                sfreq_known = st.checkbox(
                    "Sampling frequency is known (Hz)",
                    value=False,
                    key="backend_sfreq_known",
                    help="NeuroMitra never invents a sampling rate. Check only if you know the recording rate.",
                )
                sampling_frequency = (
                    st.number_input(
                        "Sampling frequency (Hz)",
                        min_value=1.0,
                        max_value=4096.0,
                        value=128.0,
                        step=1.0,
                        key="backend_sfreq_value",
                    )
                    if sfreq_known
                    else None
                )
            with sf_col2:
                use_all_channels = st.checkbox(
                    "Include all detected numeric channels",
                    value=True,
                    key="backend_use_all_channels",
                )
                selected_channels = (
                    csv_meta.get("numeric_candidates")
                    if use_all_channels and csv_meta.get("numeric_candidates")
                    else [signal_col]
                )

            # Patient selection for linking the uploaded EEG session
            patient_options: dict[str, str | None] = {"(No patient linked)": None}
            p_list_resp = fetch_patients(limit=100)
            if p_list_resp.get("ok") and isinstance(p_list_resp.get("data"), dict):
                for p in p_list_resp["data"].get("patients", []):
                    label = f"{p.get('patient_code', '')} — {p.get('full_name', '')}".strip(" —")
                    if p.get("id"):
                        patient_options[label] = str(p["id"])
            active_pid = st.session_state.get("active_patient_id")
            default_p_idx = 0
            opt_labels = list(patient_options.keys())
            for idx_p, lbl_p in enumerate(opt_labels):
                if active_pid and patient_options[lbl_p] == active_pid:
                    default_p_idx = idx_p
                    break
            chosen_patient_label = st.selectbox(
                "Link EEG upload to registered patient",
                options=opt_labels,
                index=default_p_idx,
                key="eeg_upload_patient_select",
            )
            upload_patient_id = patient_options.get(chosen_patient_label)

            act_col1, act_col2 = st.columns(2)
            with act_col1:
                if st.button(
                    "Upload & Save Session to Backend",
                    type="primary",
                    width="stretch",
                    icon=":material/cloud_upload:",
                    key="btn_upload_eeg_backend",
                ):
                    with st.spinner("Uploading and preprocessing EEG CSV..."):
                        upload_resp = upload_eeg_csv(
                            file_bytes=csv_meta.get("raw_bytes", b""),
                            filename=csv_meta.get("filename", "eeg_upload.csv"),
                            patient_id=upload_patient_id,
                            sampling_frequency=sampling_frequency,
                            selected_channels=selected_channels,
                            time_column=csv_meta.get("time_column"),
                            missing_strategy=csv_meta.get("missing_strategy", "interpolate"),
                        )
                    if upload_resp.get("ok") and isinstance(upload_resp.get("data"), dict):
                        up_data = upload_resp["data"]
                        st.session_state["last_uploaded_session_id"] = up_data.get("session_id")
                        st.success(
                            f"Uploaded `{up_data.get('file_name')}` — Session ID: `{up_data.get('session_id')}`, "
                            f"Samples: {up_data.get('sample_count'):,}, Status: `{up_data.get('upload_status')}`.",
                            icon=":material/check_circle:",
                        )
                    else:
                        render_backend_error_notice(upload_resp, "Backend EEG upload failed")

            with act_col2:
                if st.button(
                    "Run ML Seizure Prediction",
                    width="stretch",
                    icon=":material/psychology:",
                    key="btn_predict_eeg_backend",
                ):
                    session_id = st.session_state.get("last_uploaded_session_id")
                    direct_signal = None
                    direct_channels = None
                    if session_id is None:
                        direct_signal, direct_channels = _build_direct_prediction_signal(
                            csv_meta.get("df"),
                            selected_channels,
                            plot_df,
                            signal_col,
                            csv_meta.get("missing_strategy", "interpolate"),
                        )
                    with st.spinner("Running seizure detection inference..."):
                        pred_resp = predict_eeg(
                            session_id=session_id,
                            patient_id=upload_patient_id,
                            signal=direct_signal,
                            channel_names=direct_channels,
                            sampling_frequency=sampling_frequency,
                            missing_strategy=csv_meta.get("missing_strategy", "interpolate"),
                        )
                    if pred_resp.get("ok") and isinstance(pred_resp.get("data"), dict):
                        _render_backend_prediction_outcome(pred_resp["data"])
                    else:
                        render_backend_error_notice(pred_resp, "Backend prediction failed")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Uploaded EEG Sessions (Supabase PostgreSQL)", icon=":material/table_view:")
            st.badge("REAL SESSIONS", icon=":material/database:", color="blue")

        with st.spinner("Loading uploaded EEG sessions..."):
            sessions_resp = fetch_sessions(limit=25)
        if sessions_resp.get("ok") and isinstance(sessions_resp.get("data"), dict):
            sessions = sessions_resp["data"].get("sessions", [])
            if sessions:
                sess_df = pd.DataFrame(
                    [
                        {
                            "Session ID": s.get("id"),
                            "File Name": s.get("file_name"),
                            "Samples": s.get("sample_count"),
                            "Channels": s.get("channel_count"),
                            "Channel Names": ", ".join(s.get("channel_names") or []),
                            "Sampling Hz": s.get("sampling_frequency"),
                            "Signal Quality": s.get("signal_quality"),
                            "Status": s.get("upload_status"),
                            "Created At": s.get("created_at"),
                        }
                        for s in sessions
                    ]
                )
                st.dataframe(sess_df, width="stretch", hide_index=True)

                session_ids = [str(s.get("id")) for s in sessions if s.get("id")]
                if session_ids:
                    sel_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
                    with sel_col:
                        selected_sid = st.selectbox(
                            "Select stored session to run prediction",
                            options=session_ids,
                            key="stored_session_predict_id",
                        )
                    with btn_col:
                        if st.button(
                            "Predict Session",
                            width="stretch",
                            key="btn_predict_stored_session",
                            icon=":material/play_arrow:",
                        ):
                            with st.spinner("Running prediction on stored session..."):
                                pred_resp = predict_eeg(session_id=selected_sid)
                            if pred_resp.get("ok") and isinstance(pred_resp.get("data"), dict):
                                _render_backend_prediction_outcome(pred_resp["data"])
                            else:
                                render_backend_error_notice(pred_resp, "Stored session prediction failed")
            else:
                st.caption("No uploaded sessions found in PostgreSQL yet.")
        else:
            render_backend_error_notice(sessions_resp, "Live session history unavailable")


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


def render_real_caregiver_alerts_section() -> None:
    """Render persisted caregiver alerts from the FastAPI backend / Supabase PostgreSQL."""
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Real Caregiver Alert History (Backend / PostgreSQL)", icon=":material/notifications:")
            st.badge("REAL BACKEND ALERTS", icon=":material/database:", color="blue")

        st.caption(
            "Persisted alerts are created strictly for actual `SEIZURE ALERT` predictions from "
            "trained model inference. No external SMS, WhatsApp, or emergency calls are dispatched."
        )

        with st.spinner("Loading caregiver alert history..."):
            alerts_resp = fetch_alerts(limit=100, include_demo=False)
        if not alerts_resp.get("ok") or not isinstance(alerts_resp.get("data"), dict):
            render_backend_error_notice(alerts_resp, "Backend alert history unavailable")
            return

        real_alerts = alerts_resp["data"].get("alerts", [])
        if not real_alerts:
            st.info(
                "No real SEIZURE ALERT notifications recorded in PostgreSQL yet.",
                icon=":material/notifications_off:",
            )
            return

        real_df = pd.DataFrame(
            [
                {
                    "Alert ID": a.get("id"),
                    "Prediction ID": a.get("prediction_id"),
                    "Session ID": a.get("session_id"),
                    "Label": a.get("prediction_label"),
                    "Severity": a.get("severity"),
                    "Status": a.get("alert_status"),
                    "Timestamp": a.get("alert_timestamp") or a.get("created_at"),
                    "Message": a.get("message"),
                }
                for a in real_alerts
            ]
        )
        st.dataframe(real_df, width="stretch", hide_index=True)

        active_real_ids = [
            str(a.get("id"))
            for a in real_alerts
            if a.get("id") and a.get("alert_status") == "Active"
        ]
        if active_real_ids:
            col_a, col_b, col_c = st.columns([2.5, 1.5, 1], vertical_alignment="bottom")
            with col_a:
                target_id = st.selectbox(
                    "Select active real alert ID",
                    options=active_real_ids,
                    key="real_alert_select_id",
                )
            with col_b:
                new_status = st.selectbox(
                    "New status",
                    options=["Acknowledged", "Resolved"],
                    key="real_alert_new_status",
                )
            with col_c:
                if st.button("Update Alert", type="primary", width="stretch", key="btn_update_real_alert"):
                    with st.spinner("Updating caregiver alert status..."):
                        upd = update_alert_status(target_id, new_status)
                    if upd.get("ok"):
                        st.success(f"Alert `{target_id}` updated to `{new_status}`.")
                        st.rerun()
                    else:
                        render_backend_error_notice(upd, "Alert status update failed")


def render_caregiver_alerts_page(
    active_status: str = "NORMAL",
    is_demo: bool = True,
) -> None:
    """Render real backend alert history alongside the existing DEMO triage simulation."""
    render_real_caregiver_alerts_section()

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
    """Render backend /model-status telemetry and the Model Performance Metrics page."""
    with st.spinner("Checking backend model status..."):
        status_resp = fetch_model_status()
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Backend ML Model Status (`/model-status`)", icon=":material/hub:")
            if status_resp.get("ok") and isinstance(status_resp.get("data"), dict):
                ms = status_resp["data"]
                is_ready = bool(ms.get("prediction_available", False))
                st.badge(
                    "MODEL READY" if is_ready else f"STATUS: {ms.get('status', 'not_configured').upper()}",
                    icon=":material/check_circle:" if is_ready else ":material/info:",
                    color="green" if is_ready else "orange",
                )
            else:
                st.badge("BACKEND OFFLINE", icon=":material/cloud_off:", color="gray")

        if status_resp.get("ok") and isinstance(status_resp.get("data"), dict):
            ms = status_resp["data"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prediction Available", str(bool(ms.get("prediction_available", False))), border=True)
            c2.metric("Status", str(ms.get("status", "not_configured")), border=True)
            c3.metric("Model Type", str(ms.get("model_type") or "Not configured"), border=True)
            c4.metric(
                "Target Sampling Hz",
                str(ms.get("sampling_frequency") or "Not configured"),
                border=True,
            )
            if ms.get("error"):
                st.warning(str(ms["error"]), icon=":material/warning:")
        else:
            render_backend_error_notice(status_resp, "Backend model status unavailable")

    render_model_performance_section()


def render_two_hour_seizure_risk_page() -> None:
    """Render the 2-Hour Seizure Risk forecasting research prototype page."""
    st.subheader("2-Hour Seizure Risk Forecasting (Research Prototype)", icon=":material/schedule:")
    st.info(
        "**Research Prototype Disclaimer:** 2-hour-ahead forecasting estimates whether EEG patterns "
        "reflect elevated or lower seizure risk over the **next 120 minutes** from the end of the "
        "analysed EEG window. It does **not** diagnose epilepsy or guarantee whether a seizure will occur.",
        title="120-Minute Horizon — Research Use Only",
        icon=":material/science:",
    )

    with st.spinner("Checking forecasting model availability..."):
        status_resp = fetch_forecast_model_status()

    forecast_available = False
    forecast_status = "model_not_trained"
    forecast_note = "A validated forecasting model is not available."
    model_info: dict = {}

    if status_resp.get("ok") and isinstance(status_resp.get("data"), dict):
        model_info = status_resp["data"]
        forecast_available = bool(model_info.get("forecast_available", False))
        forecast_status = str(model_info.get("status", "model_not_trained"))
        forecast_note = str(model_info.get("message") or forecast_note)

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Forecast Model Availability (`/forecast/model-status`)**")
            st.badge(
                "MODEL READY" if forecast_available else "MODEL NOT TRAINED",
                icon=":material/check_circle:" if forecast_available else ":material/block:",
                color="green" if forecast_available else "orange",
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Forecast Available", str(forecast_available), border=True)
        c2.metric("Status", forecast_status, border=True)
        c3.metric("Forecast Horizon", f"{model_info.get('forecast_horizon_minutes', 120)} min", border=True)
        c4.metric("Model Version", str(model_info.get("model_version") or "Not trained"), border=True)

        if not forecast_available:
            st.warning(
                f"{forecast_note} Train a genuine forecasting model with `python -m ml.train_forecasting` "
                "using continuous annotated EEG recordings (e.g., CHB-MIT). No synthetic risk scores are shown.",
                title="Forecasting Model Not Trained",
                icon=":material/info:",
            )

    # Early Seizure Warning (120-Minute EDF Pipeline: POST /predict-early-seizure)
    with st.container(border=True):
        st.markdown("**Early Seizure Warning — 120-Minute EDF Analysis (`POST /predict-early-seizure`)**")
        st.caption(
            "NeuroMitra is an experimental research prototype. "
            "It is not clinically validated and does not replace professional medical care."
        )
        with st.spinner("Checking 120-minute EDF early-warning model status..."):
            ew_status_resp = fetch_early_warning_model_status()

        ew_avail = False
        ew_status_key = "model_not_trained"
        ew_msg = "2-hour early seizure warning model has not been trained yet."
        if ew_status_resp.get("ok") and isinstance(ew_status_resp.get("data"), dict):
            ew_info = ew_status_resp["data"]
            ew_avail = bool(ew_info.get("model_available", False))
            ew_status_key = str(ew_info.get("model_status", "model_not_trained"))
            ew_msg = str(ew_info.get("message") or ew_msg)

        st.badge(
            "EDF MODEL READY" if ew_avail else f"UNAVAILABLE ({ew_status_key})",
            icon=":material/check_circle:" if ew_avail else ":material/block:",
            color="green" if ew_avail else "gray",
        )
        if not ew_avail:
            st.info(ew_msg, icon=":material/info:")

        ew_file = st.file_uploader(
            "Upload CHB-MIT EDF recording (.edf) for 2-hour early warning",
            type=["edf"],
            key="ew_edf_uploader",
        )
        if st.button(
            "Estimate 2-Hour Early Warning Risk",
            disabled=ew_file is None,
            icon=":material/health_and_safety:",
            key="btn_run_early_warning_edf",
        ):
            with st.spinner("Analyzing EDF recording for 120-minute early seizure warning..."):
                ew_resp = predict_early_seizure_edf(
                    file_bytes=ew_file.getvalue(),
                    filename=ew_file.name,
                )
            st.session_state["latest_ew_result"] = ew_resp

        ew_resp_state = st.session_state.get("latest_ew_result")
        if isinstance(ew_resp_state, dict):
            ew_data = ew_resp_state.get("data") if isinstance(ew_resp_state.get("data"), dict) else {}
            if ew_resp_state.get("ok") and ew_data.get("success"):
                risk_lvl = ew_data.get("risk_level")
                is_demo = bool(ew_data.get("demo_model"))
                if is_demo or risk_lvl == "elevated":
                    st.warning(
                        f"**Elevated Risk / Experimental Notice** — Score: `{ew_data.get('risk_score')}` "
                        f"(Threshold: `{ew_data.get('threshold')}`, Horizon: `{ew_data.get('prediction_horizon_minutes', 120)} min`). "
                        f"{ew_data.get('warning_message', '')}",
                        icon=":material/warning:",
                    )
                else:
                    st.success(
                        f"**Low Risk** — No elevated preictal risk pattern detected. Score: `{ew_data.get('risk_score')}` "
                        f"(Threshold: `{ew_data.get('threshold')}`, Horizon: `{ew_data.get('prediction_horizon_minutes', 120)} min`).",
                        icon=":material/check_circle:",
                    )
                st.caption(
                    f"Validation: `{ew_data.get('validation_summary', 'Not clinically validated')}` | "
                    f"Clinically validated: `{ew_data.get('is_clinically_validated', False)}`"
                )
            else:
                err_msg = (
                    ew_data.get("message")
                    or ew_data.get("error")
                    or ew_resp_state.get("error")
                    or "Prediction unavailable."
                )
                st.info(
                    f"**Prediction Unavailable** (`{ew_data.get('status', 'prediction_unavailable')}`): {err_msg}",
                    icon=":material/info:",
                )

    # Forecast input: either upload CSV or select a stored session
    with st.container(border=True):
        st.markdown("**Run 2-Hour Forecast Analysis**")
        input_mode = st.segmented_control(
            "EEG input source",
            options=["Upload EEG CSV", "Stored EEG Session"],
            default="Upload EEG CSV",
            key="forecast_input_mode",
        )

        forecast_result = None
        if input_mode == "Upload EEG CSV":
            fc_file = st.file_uploader(
                "Upload EEG CSV for 2-hour risk forecasting",
                type=["csv"],
                key="forecast_csv_uploader",
            )
            fc1, fc2 = st.columns(2)
            with fc1:
                fc_sfreq = st.number_input(
                    "Sampling frequency (Hz, required for forecasting)",
                    min_value=1.0,
                    max_value=4096.0,
                    value=128.0,
                    step=1.0,
                    key="forecast_csv_sfreq",
                )
            with fc2:
                fc_patient = st.text_input(
                    "Optional Patient ID",
                    placeholder="e.g., chb01",
                    key="forecast_patient_id",
                )

            if fc_file is not None:
                parsed_fc, fc_err = parse_uploaded_eeg_csv(fc_file)
                if fc_err is not None:
                    st.error(fc_err, icon=":material/error:")
                elif parsed_fc is not None:
                    num_cols = parsed_fc.select_dtypes(include="number").columns.tolist()
                    if num_cols:
                        preview_sig = parsed_fc[num_cols[0]].dropna().head(500).reset_index(drop=True)
                        fig_fc = create_eeg_waveform_figure(
                            pd.DataFrame({"Sample": range(len(preview_sig)), num_cols[0]: preview_sig}),
                            x_col="Sample",
                            y_col=num_cols[0],
                            title=f"Historical EEG Input ({num_cols[0]}) — Preceding 120-Min Horizon",
                            x_label="Sample Index (Historical Window)",
                            y_label=num_cols[0],
                            line_color="#2563EB",
                        )
                        st.plotly_chart(fig_fc, width="stretch")

                if st.button(
                    "Run 2-Hour Forecast Analysis",
                    type="primary",
                    disabled=fc_file is None,
                    icon=":material/query_stats:",
                    key="btn_run_forecast_csv",
                ):
                    with st.spinner("Running 2-hour forecasting analysis..."):
                        resp = upload_and_predict_forecast(
                            file_bytes=fc_file.getvalue(),
                            filename=fc_file.name,
                            sampling_frequency=float(fc_sfreq),
                            patient_id=fc_patient.strip() or None,
                        )
                    if resp.get("ok") and isinstance(resp.get("data"), dict):
                        forecast_result = resp["data"]
                    else:
                        render_backend_error_notice(resp, "Forecast analysis failed")
        else:
            with st.spinner("Loading stored EEG sessions..."):
                sess_resp = fetch_sessions(limit=25)
            if sess_resp.get("ok") and isinstance(sess_resp.get("data"), dict):
                sessions = sess_resp["data"].get("sessions", [])
                sids = [str(s["id"]) for s in sessions if s.get("id")]
                if sids:
                    sel_sid = st.selectbox("Select stored session", options=sids, key="forecast_session_id")
                    if st.button(
                        "Forecast Selected Session",
                        type="primary",
                        icon=":material/query_stats:",
                        key="btn_run_forecast_session",
                    ):
                        with st.spinner("Running 2-hour forecast on stored session..."):
                            resp = predict_forecast(session_id=sel_sid)
                        if resp.get("ok") and isinstance(resp.get("data"), dict):
                            forecast_result = resp["data"]
                        else:
                            render_backend_error_notice(resp, "Session forecast failed")
                else:
                    st.caption("No stored EEG sessions found yet.")
            else:
                render_backend_error_notice(sess_resp, "Stored sessions unavailable")

        if isinstance(forecast_result, dict):
            st.session_state["latest_forecast_result"] = forecast_result

        active_fc = st.session_state.get("latest_forecast_result")
        if isinstance(active_fc, dict):
            st.divider()
            st.markdown("**Latest Forecast Result**")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Forecast Status", str(active_fc.get("forecast_status", "MODEL_UNAVAILABLE")), border=True)
            r2.metric("Horizon", f"{active_fc.get('forecast_horizon_minutes', 120)} min", border=True)
            score_val = active_fc.get("model_score")
            r3.metric("Model Score", f"{score_val:.3f}" if isinstance(score_val, (int, float)) else "Not available", border=True)
            sq = active_fc.get("signal_quality") or {}
            r4.metric("Signal Quality", str(sq.get("quality") or "Not evaluated"), border=True)

            if active_fc.get("uncertainty"):
                st.caption(f"Uncertainty note: {active_fc['uncertainty']}")
            if active_fc.get("alert_created"):
                st.warning(
                    f"Caregiver alert record created in PostgreSQL (Alert ID: `{active_fc.get('alert_id')}`, "
                    "database record only — no external SMS/email dispatched).",
                    icon=":material/notifications_active:",
                )
            if isinstance(active_fc.get("feature_summary"), dict):
                with st.expander("Extracted Causal EEG Features (Latest Analysis Window)"):
                    feat_df = pd.DataFrame(
                        [{"Feature": k, "Value": v} for k, v in active_fc["feature_summary"].items()]
                    )
                    st.dataframe(feat_df, width="stretch", hide_index=True)

            st.caption(
                "Timeline distinction: **Historical EEG Data** → **Current Analysis Window** → "
                "**Next 120 Minutes (Forecast Horizon — future EEG signals are unknown)**."
            )

    # Forecast History
    with st.container(border=True):
        st.subheader("Forecast History (Supabase PostgreSQL)", icon=":material/history:")
        with st.spinner("Loading forecast history..."):
            hist_resp = fetch_forecast_history(limit=25)
        if hist_resp.get("ok") and isinstance(hist_resp.get("data"), dict):
            rows = hist_resp["data"].get("forecasts", [])
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.caption("No 2-hour seizure forecasts recorded yet.")
        else:
            render_backend_error_notice(hist_resp, "Forecast history unavailable")


def render_patients_page() -> None:
    """Render Patient Registration, Profile, Update/Delete, and Patient EEG History."""
    st.subheader("Patient Management & Clinical History", icon=":material/personal_injury:")

    with st.expander("Register New Patient", icon=":material/person_add:", expanded=False):
        with st.form("register_patient_form"):
            r1, r2, r3 = st.columns(3)
            with r1:
                p_code = st.text_input("Patient Code *", placeholder="e.g., PT-1001")
                p_age = st.number_input("Age", min_value=0, max_value=130, value=30, step=1)
            with r2:
                p_name = st.text_input("Full Name *", placeholder="e.g., Aarav Sharma")
                p_gender = st.selectbox("Gender", options=["Prefer not to say", "Female", "Male", "Other"])
            with r3:
                p_contact = st.text_input("Contact Number", placeholder="+91-...")
                p_cg_name = st.text_input("Caregiver Name", placeholder="e.g., Meera Sharma")

            p_cg_contact = st.text_input("Caregiver Contact", placeholder="+91-...")
            p_med_hist = st.text_area("Medical History", placeholder="Relevant neurological or clinical notes")
            p_sz_hist = st.text_area("Seizure History", placeholder="Baseline seizure frequency or type")
            reg_submitted = st.form_submit_button("Register Patient", type="primary", width="stretch")

        if reg_submitted:
            if not p_code.strip() or not p_name.strip():
                st.error("Patient Code and Full Name are required.", icon=":material/error:")
            else:
                with st.spinner("Registering patient..."):
                    res = create_patient(
                        {
                            "patient_code": p_code.strip(),
                            "full_name": p_name.strip(),
                            "age": int(p_age),
                            "gender": p_gender,
                            "contact_number": p_contact.strip() or None,
                            "medical_history": p_med_hist.strip() or None,
                            "seizure_history": p_sz_hist.strip() or None,
                            "caregiver_name": p_cg_name.strip() or None,
                            "caregiver_contact": p_cg_contact.strip() or None,
                        }
                    )
                if res.get("ok") and isinstance(res.get("data"), dict):
                    created_p = res["data"].get("patient", {})
                    st.session_state["active_patient_id"] = created_p.get("id")
                    st.success(f"Registered patient `{created_p.get('patient_code')}`.", icon=":material/check_circle:")
                    st.rerun()
                else:
                    render_backend_error_notice(res, "Patient registration failed")

    with st.spinner("Loading registered patients..."):
        list_resp = fetch_patients(limit=100)

    if not list_resp.get("ok") or not isinstance(list_resp.get("data"), dict):
        render_backend_error_notice(list_resp, "Patient list unavailable")
        return

    patients = list_resp["data"].get("patients", [])
    if not patients:
        st.info("No registered patients found yet. Use **Register New Patient** above to add one.", icon=":material/info:")
        return

    patient_map = {
        f"{p.get('patient_code', '')} — {p.get('full_name', '')}": p
        for p in patients
        if p.get("id")
    }
    labels = list(patient_map.keys())
    active_id = st.session_state.get("active_patient_id")
    default_idx = 0
    for idx, lbl in enumerate(labels):
        if active_id and str(patient_map[lbl].get("id")) == str(active_id):
            default_idx = idx
            break

    selected_label = st.selectbox("Select Active Patient", options=labels, index=default_idx, key="patient_selector_box")
    selected_patient = patient_map[selected_label]
    selected_pid = str(selected_patient["id"])
    st.session_state["active_patient_id"] = selected_pid

    with st.spinner("Loading patient profile and EEG records..."):
        detail_resp = fetch_patient_detail(selected_pid)

    if not detail_resp.get("ok") or not isinstance(detail_resp.get("data"), dict):
        render_backend_error_notice(detail_resp, "Could not load patient profile")
        return

    detail = detail_resp["data"]
    prof = detail.get("patient", selected_patient)
    sessions = detail.get("eeg_sessions", [])
    predictions = detail.get("prediction_history", [])
    forecasts = detail.get("seizure_forecasts", [])
    alerts = detail.get("caregiver_alerts", [])

    with st.container(border=True):
        st.markdown(f"### {prof.get('full_name')} (`{prof.get('patient_code')}`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Age", str(prof.get("age") if prof.get("age") is not None else "—"), border=True)
        m2.metric("Gender", str(prof.get("gender") or "—"), border=True)
        m3.metric("EEG Sessions", str(len(sessions)), border=True)
        m4.metric("Caregiver Alerts", str(len(alerts)), border=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.write(f"**Contact:** {prof.get('contact_number') or '—'}")
            st.write(f"**Medical History:** {prof.get('medical_history') or '—'}")
        with c_right:
            st.write(f"**Caregiver:** {prof.get('caregiver_name') or '—'} ({prof.get('caregiver_contact') or '—'})")
            st.write(f"**Seizure History:** {prof.get('seizure_history') or '—'}")

        with st.expander("Edit or Delete Patient Profile", icon=":material/edit:"):
            with st.form(f"edit_patient_form_{selected_pid}"):
                e1, e2 = st.columns(2)
                with e1:
                    e_name = st.text_input("Full Name", value=str(prof.get("full_name") or ""))
                    e_contact = st.text_input("Contact Number", value=str(prof.get("contact_number") or ""))
                    e_med = st.text_area("Medical History", value=str(prof.get("medical_history") or ""))
                with e2:
                    e_cg = st.text_input("Caregiver Name", value=str(prof.get("caregiver_name") or ""))
                    e_cg_contact = st.text_input("Caregiver Contact", value=str(prof.get("caregiver_contact") or ""))
                    e_sz = st.text_area("Seizure History", value=str(prof.get("seizure_history") or ""))
                upd_btn = st.form_submit_button("Save Changes", type="primary")

            if upd_btn:
                with st.spinner("Updating patient profile..."):
                    upd_res = update_patient(
                        selected_pid,
                        {
                            "full_name": e_name.strip(),
                            "contact_number": e_contact.strip() or None,
                            "medical_history": e_med.strip() or None,
                            "caregiver_name": e_cg.strip() or None,
                            "caregiver_contact": e_cg_contact.strip() or None,
                            "seizure_history": e_sz.strip() or None,
                        },
                    )
                if upd_res.get("ok"):
                    st.success("Patient profile updated.", icon=":material/check_circle:")
                    st.rerun()
                else:
                    render_backend_error_notice(upd_res, "Patient update failed")

            if st.button("Delete Patient", icon=":material/delete:", key=f"del_pat_{selected_pid}"):
                with st.spinner("Deleting patient..."):
                    del_res = delete_patient(selected_pid)
                if del_res.get("ok"):
                    st.session_state["active_patient_id"] = None
                    st.success("Patient deleted.")
                    st.rerun()
                else:
                    render_backend_error_notice(del_res, "Patient deletion failed")

    tab_sess, tab_pred, tab_fc, tab_al = st.tabs(
        ["EEG Session History", "Prediction History", "2-Hour Forecasts", "Caregiver Alerts"]
    )
    with tab_sess:
        if sessions:
            st.dataframe(pd.DataFrame(sessions), width="stretch", hide_index=True)
        else:
            st.caption("No EEG sessions linked to this patient yet.")
    with tab_pred:
        if predictions:
            st.dataframe(pd.DataFrame(predictions), width="stretch", hide_index=True)
        else:
            st.caption("No seizure-detection predictions recorded for this patient yet.")
    with tab_fc:
        if forecasts:
            st.dataframe(pd.DataFrame(forecasts), width="stretch", hide_index=True)
        else:
            st.caption("No 2-hour seizure forecasts recorded for this patient yet.")
    with tab_al:
        if alerts:
            st.dataframe(pd.DataFrame(alerts), width="stretch", hide_index=True)
        else:
            st.caption("No caregiver alerts recorded for this patient yet.")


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

    is_demo = bool(sidebar_state["is_demo"])
    with st.sidebar:
        st.divider()
        st.subheader("Backend Status", icon=":material/dns:")
        health_resp = fetch_health()
        if health_resp.get("ok") and isinstance(health_resp.get("data"), dict):
            h = health_resp["data"]
            db_state = h.get("database", {}).get("status", "unknown")
            model_state = h.get("model", {}).get("status", "not_configured")
            st.caption(f"API: `online` • DB: `{db_state}` • Model: `{model_state}`")
        else:
            st.caption("API: `offline` (start FastAPI backend to enable persistence & inference)")
        if is_demo:
            active_status = st.radio(
                "Simulate segment status",
                options=list(STATUS_OPTIONS),
                key="demo_segment_status",
                help="Switch between NORMAL, SEIZURE ALERT, and UNCERTAIN to test all dashboard states.",
            )
        else:
            latest_pred = st.session_state.get("latest_backend_prediction")
            if (
                isinstance(latest_pred, dict)
                and latest_pred.get("prediction_available")
                and latest_pred.get("prediction_label") in STATUS_OPTIONS
            ):
                active_status = latest_pred["prediction_label"]
            else:
                active_status = "NORMAL"

    filtered_df = load_sample_data(30)

    if page == "Overview":
        render_overview_page(
            filtered_df,
            False,
            active_status=active_status,
            is_demo=is_demo,
        )
    elif page == "Patients":
        render_patients_page()
    elif page == "EEG Monitoring":
        render_eeg_monitoring_page(active_status=active_status, is_demo=is_demo)
    elif page == "Caregiver Alerts":
        render_caregiver_alerts_page(active_status=active_status, is_demo=is_demo)
    elif page == "Model Performance":
        render_model_performance_page()
    elif page == "2-Hour Seizure Risk":
        render_two_hour_risk_page(is_demo=is_demo)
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
