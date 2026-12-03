"""Model Performance page — Compact CNN vs Random Forest metrics and charts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nm_streamlit.demo_data import DEMO_MODELS
from nm_streamlit.state import get_active_metrics, get_active_segment
from nm_streamlit.ui_components import render_peak_cards, render_supporting_metric_cards

segment = get_active_segment()
metrics = get_active_metrics()

st.html(
    """
    <div style="margin-bottom:0.5rem;">
      <h1 style="font-family:'Outfit',sans-serif;font-size:28px;line-height:34px;font-weight:700;margin:0;color:#1F1B18;">Model Performance</h1>
      <p class="nm-muted" style="margin:2px 0 0 0;">Compare Compact CNN and Random Forest seizure detection sensitivity, signal-quality gating, false alarms, and onset delay.</p>
    </div>
    """
)

sr = int(segment.get("signal", {}).get("samplingRate", 256))
render_peak_cards(metrics, sampling_rate=sr)
st.space("small")
render_supporting_metric_cards(metrics)
st.space("small")

# Model Comparison ECharts Chart + Table
cnn = DEMO_MODELS["cnn"]
rf = DEMO_MODELS["rf"]
backend_m = st.session_state.nm_backend_metrics
if isinstance(backend_m, dict):
    if isinstance(backend_m.get("cnn"), dict):
        cnn = {**cnn, **backend_m["cnn"]}
    if isinstance(backend_m.get("rf"), dict):
        rf = {**rf, **backend_m["rf"]}

source_tag = "Backend Evaluation" if isinstance(backend_m, dict) else "Demo Holdout Benchmark (CHB-MIT)"
st.caption(f"Metrics source: {source_tag}")

comp_df = pd.DataFrame(
    [
        {
            "Metric": "Seizure Sensitivity (%)",
            "Compact CNN": float(cnn["sensitivity"]),
            "Random Forest": float(rf["sensitivity"]),
        },
        {
            "Metric": "Clean Signal Pass (%)",
            "Compact CNN": float(cnn.get("clean_signal_pass_rate", cnn["pass_rate"])),
            "Random Forest": float(rf.get("clean_signal_pass_rate", rf["pass_rate"])),
        },
        {
            "Metric": "Uncertain Gated (%)",
            "Compact CNN": float(cnn.get("uncertain_rate", 4.2)),
            "Random Forest": float(rf.get("uncertain_rate", 4.2)),
        },
    ]
)

st.echarts_chart(
    {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": comp_df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "max": 100},
        "series": [
            {"type": "bar", "name": "Compact CNN", "itemStyle": {"color": "#0D5C4B"}},
            {"type": "bar", "name": "Random Forest", "itemStyle": {"color": "#2563EB"}},
        ],
    },
    height=300,
    key="model_perf_echarts",
    alt="Compact CNN versus Random Forest sensitivity, clean signal pass rate, and uncertain gate percentages",
)

summary_table = pd.DataFrame(
    [
        {
            "Model": "Compact CNN",
            "Sensitivity (%)": f"{float(cnn['sensitivity']):.1f}%",
            "Clean Pass Rate (%)": f"{float(cnn.get('clean_signal_pass_rate', cnn['pass_rate'])):.1f}%",
            "False Alarms / hr": cnn.get("false_alarm_rate", cnn["far_value"]),
            "Detection Delay (s)": f"{float(cnn.get('detection_delay_sec', cnn['delay_sec'])):.1f} s",
        },
        {
            "Model": "Random Forest",
            "Sensitivity (%)": f"{float(rf['sensitivity']):.1f}%",
            "Clean Pass Rate (%)": f"{float(rf.get('clean_signal_pass_rate', rf['pass_rate'])):.1f}%",
            "False Alarms / hr": rf.get("false_alarm_rate", rf["far_value"]),
            "Detection Delay (s)": f"{float(rf.get('detection_delay_sec', rf['delay_sec'])):.1f} s",
        },
    ]
)
st.dataframe(
    summary_table,
    width="stretch",
    hide_index=True,
    alt="Model evaluation metrics comparison between Compact CNN and Random Forest",
)
