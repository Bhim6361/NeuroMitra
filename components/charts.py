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
            "Focus Score": "#4F46E5",
            "Calmness Score": "#10B981",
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
                "bar": {"color": "#4F46E5"},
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
    line_color: str = "#2563EB",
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
