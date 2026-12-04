"""Plotly chart builders for the NeuroMitra Streamlit frontend."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_trend_chart(df: pd.DataFrame) -> go.Figure:
    """Create an interactive line chart for Focus and Calmness trends."""
    fig = px.line(
        df,
        x="Date",
        y=["Focus Score", "Calmness Score"],
        markers=True,
        title="DEMO: Daily Focus & Calmness Trend",
        color_discrete_map={
            "Focus Score": "#059669",
            "Calmness Score": "#0D9488",
        },
    )
    fig.update_layout(
        yaxis_title="Score (0 - 100)",
        xaxis_title="",
        yaxis=dict(range=[0, 100]),
        legend_title_text="Metric",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def create_readiness_gauge(score: float) -> go.Figure:
    """Create a gauge chart displaying the current Readiness Score."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": "DEMO: Cognitive Readiness"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#059669"},
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 70], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#D1FAE5"},
                ],
            },
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def create_eeg_waveform_figure(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    title: str,
    x_label: str,
    y_label: str,
    line_color: str = "#059669",
) -> go.Figure:
    """Build an interactive Plotly waveform chart with zoom, pan, and range slider."""
    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        title=title,
    )
    fig.update_traces(line=dict(color=line_color, width=2))
    fig.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_label,
        hovermode="x unified",
        xaxis=dict(rangeslider=dict(visible=True)),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def create_waveform_chart(frequency_hz: float = 10.0) -> go.Figure:
    """Create a safe sample simulated waveform clearly labelled SAMPLE DATA."""
    time_sec = np.linspace(0, 2, 400)
    rng = np.random.default_rng(42)
    signal = np.sin(2 * np.pi * frequency_hz * time_sec) + 0.25 * rng.normal(size=len(time_sec))

    wave_df = pd.DataFrame({"Time (s)": time_sec, "Sample Amplitude": signal})
    return create_eeg_waveform_figure(
        wave_df,
        x_col="Time (s)",
        y_col="Sample Amplitude",
        title=f"DEMO / SAMPLE DATA: Simulated EEG Waveform ({frequency_hz:.1f} Hz)",
        x_label="Time (s)",
        y_label="Simulated Amplitude (Demo Units)",
        line_color="#0EA5E9",
    )


def create_band_power_chart() -> go.Figure:
    """Create a sample bar chart of brainwave band levels."""
    bands_df = pd.DataFrame(
        {
            "Band": ["Delta (Deep Rest)", "Theta (Relaxed)", "Alpha (Calm Focus)", "Beta (Active)"],
            "Relative Power (%)": [18, 24, 38, 20],
        }
    )
    fig = px.bar(
        bands_df,
        x="Band",
        y="Relative Power (%)",
        color="Band",
        title="SAMPLE DATA: Illustrative Frequency Band Distribution",
    )
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def create_confusion_matrix_chart(
    cm_df: pd.DataFrame,
    *,
    title: str = "Confusion Matrix (Predicted vs. Actual)",
) -> go.Figure:
    """Create an interactive Plotly confusion matrix heatmap."""
    fig = px.imshow(
        cm_df,
        text_auto=True,
        aspect="auto",
        title=title,
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        color_continuous_scale=["#EFF6FF", "#93C5FD", "#2563EB", "#0B192C"],
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=55, b=20),
        coloraxis_showscale=True,
    )
    return fig


def create_per_class_metrics_chart(
    per_class_df: pd.DataFrame,
    *,
    title: str = "Per-Class Precision, Recall & F1-Score",
) -> go.Figure:
    """Create a grouped bar chart comparing Precision, Recall, and F1-Score per class."""
    melted = per_class_df.melt(
        id_vars=["Class"],
        value_vars=["Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Class",
        y="Score",
        color="Metric",
        barmode="group",
        title=title,
        color_discrete_map={
            "Precision": "#0F172A",
            "Recall": "#2563EB",
            "F1-Score": "#0EA5E9",
        },
    )
    fig.update_layout(
        yaxis=dict(range=[0, 1.05]),
        yaxis_title="Score (0.0 - 1.0)",
        xaxis_title="",
        legend_title_text="Metric",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def create_multichannel_eeg_figure(
    signal_matrix: np.ndarray,
    channel_names: list[str],
    sfreq: float,
    *,
    title: str = "Multi-Channel EEG Trace",
    segments: list[dict] | None = None,
    max_points: int = 2000,
) -> go.Figure:
    """Plot stacked multi-channel EEG waveforms with optional seizure/uncertain window shading."""
    arr = np.asarray(signal_matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    n_channels, n_samples = arr.shape
    step = max(1, n_samples // max_points)
    idx = np.arange(0, n_samples, step)
    times = idx / float(sfreq)

    # Offset channels vertically using robust scale so traces never overlap
    stds = np.std(arr, axis=1)
    spacing = float(max(np.median(stds) * 6.0, 20.0))

    palette = ["#2563EB", "#0D9488", "#0284C7", "#0F766E", "#4F46E5", "#0369A1"]
    fig = go.Figure()

    for ch_i in range(n_channels):
        name = channel_names[ch_i] if ch_i < len(channel_names) else f"Ch {ch_i + 1}"
        offset = (n_channels - 1 - ch_i) * spacing
        y_vals = arr[ch_i, idx] + offset
        fig.add_trace(
            go.Scatter(
                x=times,
                y=y_vals,
                mode="lines",
                name=name,
                line=dict(color=palette[ch_i % len(palette)], width=1.4),
                hovertemplate=f"{name}<br>t=%{{x:.2f}}s<br>amp=%{{customdata:.2f}}<extra></extra>",
                customdata=arr[ch_i, idx],
            )
        )

    if segments:
        for seg in segments:
            cat = seg.get("category", "")
            if cat == "POSSIBLE SEIZURE ACTIVITY":
                fig.add_vrect(
                    x0=seg["start_sec"],
                    x1=seg["end_sec"],
                    fillcolor="rgba(220, 38, 38, 0.14)",
                    line_width=1,
                    line_color="rgba(220, 38, 38, 0.5)",
                )
            elif cat == "UNCERTAIN":
                fig.add_vrect(
                    x0=seg["start_sec"],
                    x1=seg["end_sec"],
                    fillcolor="rgba(217, 119, 6, 0.14)",
                    line_width=1,
                    line_color="rgba(217, 119, 6, 0.45)",
                )

    tick_vals = [(n_channels - 1 - ch_i) * spacing for ch_i in range(n_channels)]
    tick_text = [channel_names[ch_i] if ch_i < len(channel_names) else f"Ch {ch_i + 1}" for ch_i in range(n_channels)]

    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis=dict(tickvals=tick_vals, ticktext=tick_text, title="Channel"),
        hovermode="x unified",
        height=max(320, 90 * n_channels + 100),
        margin=dict(l=20, r=20, t=55, b=20),
        showlegend=True,
    )
    return fig


def create_segment_probability_chart(
    segments_df: pd.DataFrame,
    threshold: float = 0.50,
    *,
    title: str = "Sliding-Window Seizure Probability & Signal Quality",
) -> go.Figure:
    """Plot window-by-window seizure probability and signal quality score."""
    fig = go.Figure()
    if not segments_df.empty:
        fig.add_trace(
            go.Scatter(
                x=segments_df["Start (s)"],
                y=segments_df["Probability"],
                mode="lines+markers",
                name="Seizure Probability",
                line=dict(color="#2563EB", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=segments_df["Start (s)"],
                y=segments_df["Quality Score"],
                mode="lines+markers",
                name="Signal Quality",
                line=dict(color="#0D9488", width=2, dash="dot"),
            )
        )
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Threshold ({threshold:.2f})",
        )

    fig.update_layout(
        title=title,
        xaxis_title="Window Start (s)",
        yaxis=dict(range=[0, 1.05], title="Score (0.0 - 1.0)"),
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig
