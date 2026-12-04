"""Reusable UI kit and design-system helpers for NeuroMitra Streamlit dashboard."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DARK_TOKENS = {
    "bg": "#0B1220",
    "surface": "#121B2E",
    "elevated": "#18233B",
    "border": "#1F2A44",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "teal": "#14B8A6",
    "blue": "#3B82F6",
    "normal": "#22C55E",
    "seizure": "#EF4444",
    "uncertain": "#F59E0B",
    "shadow": "0 8px 24px rgba(2, 6, 23, 0.35)",
}

LIGHT_TOKENS = {
    "bg": "#F4FBF7",
    "surface": "#FFFFFF",
    "elevated": "#ECFDF5",
    "border": "#CBEAD9",
    "text": "#06281E",
    "muted": "#3B6255",
    "teal": "#0D9488",
    "blue": "#059669",
    "normal": "#16A34A",
    "seizure": "#DC2626",
    "uncertain": "#D97706",
    "shadow": "0 4px 16px rgba(6, 40, 30, 0.08)",
}


def get_theme_tokens(theme: str = "dark") -> dict[str, str]:
    """Return active theme tokens for dark navy or light glass mode."""
    return LIGHT_TOKENS if str(theme).lower() == "light" else DARK_TOKENS


def inject_theme_css(theme: str = "dark", *, alert_edge: bool = False) -> None:
    """Inject Inter & JetBrains Mono fonts, 16px card styling, focus rings, and theme overrides."""
    t = get_theme_tokens(theme)
    edge_css = (
        f"box-shadow: inset 0 0 0 3px {t['seizure']}; animation: nmAlertPulse 1.5s ease-in-out 1;"
        if alert_edge
        else ""
    )
    light_override = ""
    if theme == "light":
        light_override = f"""
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {t['bg']} !important;
            background-image:
                radial-gradient(circle at 12% 10%, rgba(16, 185, 129, 0.14), transparent 42%),
                radial-gradient(circle at 88% 85%, rgba(5, 150, 105, 0.12), transparent 45%) !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {t['surface']} !important;
            border-right: 1px solid {t['border']} !important;
        }}
        .stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {t['text']};
        }}
        """
    else:
        light_override = f"""
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: #0E1729 !important;
            border-right: 1px solid {t['border']} !important;
        }}
        """

    st.html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
        html, body, .stApp {{
            font-family: 'Inter', sans-serif;
            {edge_css}
        }}
        code, pre, [data-testid="stMetricValue"], .nm-mono {{
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 16px !important;
            border-color: {t['border']} !important;
            box-shadow: {t['shadow']};
        }}
        .nm-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 16px;
            box-shadow: {t['shadow']};
        }}
        .nm-elevated {{
            background: {t['elevated']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 12px;
        }}
        .nm-topbar {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 12px 18px;
            box-shadow: {t['shadow']};
            margin-bottom: 12px;
        }}
        .nm-footer {{
            position: static;
            background: {t['surface']};
            border-top: 1px solid {t['border']};
            padding: 10px 16px;
            font-size: 12px;
            color: {t['muted']};
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 24px;
        }}
        *, *::before, *::after {{
            box-sizing: border-box;
        }}
        [data-testid="stAppViewContainer"],
        [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"],
        [data-testid="stColumn"],
        [data-testid="stPlotlyChart"] {{
            min-width: 0;
            max-width: 100%;
        }}
        .stApp, body {{
            max-width: 100%;
            overflow-x: hidden;
        }}
        button {{
            min-height: 44px;
        }}
        @media (max-width: 900px) {{
            [data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
            }}
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                flex: 1 1 calc(50% - 1rem) !important;
                min-width: min(100%, 240px) !important;
            }}
        }}
        @media (max-width: 640px) {{
            section[data-testid="stMain"] .block-container {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
                width: 100% !important;
            }}
            .nm-card {{
                padding: 12px !important;
            }}
            .nm-footer {{
                padding: 10px 0;
            }}
        }}
        button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {{
            outline: 2px solid {t['teal']} !important;
            outline-offset: 2px !important;
        }}
        @keyframes nmAlertPulse {{
            0% {{ box-shadow: inset 0 0 0 0 rgba(239, 68, 68, 0.8); }}
            50% {{ box-shadow: inset 0 0 0 6px rgba(239, 68, 68, 0.65); }}
            100% {{ box-shadow: inset 0 0 0 3px rgba(239, 68, 68, 0.45); }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation-duration: 0.001ms !important;
                transition-duration: 0.001ms !important;
            }}
        }}
        {light_override}
        </style>
        """
    )


def status_badge(status: str, *, theme: str = "dark", large: bool = False) -> None:
    """Render an accessible semantic status badge with icon and plain-language label."""
    t = get_theme_tokens(theme)
    norm = (status or "UNCERTAIN").strip().upper()
    if "SEIZURE" in norm:
        color, bg, label, icon = t["seizure"], "rgba(239,68,68,0.16)", "SEIZURE ALERT", "⚠"
    elif norm == "NORMAL":
        color, bg, label, icon = t["normal"], "rgba(34,197,94,0.16)", "NORMAL", "●"
    else:
        color, bg, label, icon = t["uncertain"], "rgba(245,158,11,0.16)", "UNCERTAIN", "◐"

    pad = "8px 18px" if large else "4px 12px"
    fsize = "15px" if large else "12px"
    st.html(
        f"""
        <span role="status" aria-live="polite" style="
            display:inline-flex;align-items:center;gap:8px;
            padding:{pad};border-radius:9999px;
            background:{bg};color:{color};border:1.5px solid {color};
            font-weight:700;font-size:{fsize};letter-spacing:0.3px;">
            <span aria-hidden="true">{icon}</span>
            <span>{html.escape(label)}</span>
        </span>
        """
    )


def metric_tile(
    label: str,
    value: str,
    subtext: str = "",
    *,
    accent: str | None = None,
    theme: str = "dark",
) -> None:
    """Render a clinical KPI metric tile with JetBrains Mono tabular figures."""
    t = get_theme_tokens(theme)
    accent_color = accent or t["teal"]
    st.html(
        f"""
        <div class="nm-card" style="padding:16px;min-height:108px;display:flex;flex-direction:column;justify-content:space-between;">
            <div style="font-size:12px;font-weight:600;color:{t['muted']};text-transform:uppercase;letter-spacing:0.4px;">
                {html.escape(label)}
            </div>
            <div class="nm-mono" style="font-size:26px;font-weight:700;color:{t['text']};margin:4px 0;">
                {html.escape(str(value))}
            </div>
            <div class="nm-mono" style="font-size:12px;color:{accent_color};">
                {html.escape(subtext)}
            </div>
        </div>
        """
    )


def page_header(
    breadcrumb: str,
    title: str,
    subtitle: str = "",
    *,
    role: str = "Clinician",
    is_demo: bool = True,
    theme: str = "dark",
) -> None:
    """Render standardized NeuroMitra page header with breadcrumb and prototype badge."""
    t = get_theme_tokens(theme)
    mode_tag = "DEMO DATA" if is_demo else "LIVE / LOCAL"
    mode_color = t["uncertain"] if is_demo else t["normal"]
    st.html(
        f"""
        <div class="nm-topbar" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;">
            <div>
                <div style="font-size:12px;color:{t['muted']};margin-bottom:2px;">
                    NeuroMitra / <strong style="color:{t['teal']};">{html.escape(breadcrumb)}</strong>
                </div>
                <div style="font-size:20px;font-weight:700;color:{t['text']};line-height:1.25;">
                    {html.escape(title)}
                </div>
                {f'<div style="font-size:13px;color:{t["muted"]};margin-top:2px;">{html.escape(subtitle)}</div>' if subtitle else ''}
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span style="padding:4px 10px;border-radius:9999px;background:rgba(59,130,246,0.16);color:{t['blue']};border:1px solid {t['blue']};font-size:12px;font-weight:600;">
                    Research Prototype
                </span>
                <span style="padding:4px 10px;border-radius:9999px;background:rgba(20,184,166,0.15);color:{t['teal']};border:1px solid {t['teal']};font-size:12px;font-weight:600;">
                    {html.escape(role)} View
                </span>
                <span class="nm-mono" style="padding:4px 10px;border-radius:9999px;background:rgba(245,158,11,0.14);color:{mode_color};border:1px solid {mode_color};font-size:11px;font-weight:600;">
                    {mode_tag}
                </span>
            </div>
        </div>
        """
    )


def eeg_trace(
    signal_matrix: np.ndarray,
    channel_names: list[str],
    sfreq: float = 256.0,
    *,
    start_sec: float = 0.0,
    title: str = "6-Channel Scalp EEG Trace",
    highlight_windows: list[dict[str, Any]] | None = None,
    onset_sec: float | None = None,
    units: str = "µV",
    theme: str = "dark",
    height: int = 380,
) -> go.Figure:
    """Build a Plotly stacked multi-channel EEG trace with optional onset/overlay shading."""
    t = get_theme_tokens(theme)
    arr = np.asarray(signal_matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    n_ch, n_samples = arr.shape
    step = max(1, n_samples // 1500)
    idx = np.arange(0, n_samples, step)
    times = start_sec + idx / float(sfreq)

    stds = np.std(arr, axis=1)
    spacing = float(max(np.median(stds) * 5.5, 40.0))
    colors = [t["teal"], t["blue"], "#38BDF8", "#34D399", "#818CF8", "#2DD4BF"]

    fig = go.Figure()
    for ch_i in range(n_ch):
        name = channel_names[ch_i] if ch_i < len(channel_names) else f"Ch {ch_i + 1}"
        offset = (n_ch - 1 - ch_i) * spacing
        fig.add_trace(
            go.Scatter(
                x=times,
                y=arr[ch_i, idx] + offset,
                mode="lines",
                name=name,
                line=dict(color=colors[ch_i % len(colors)], width=1.4),
                customdata=arr[ch_i, idx],
                hovertemplate=f"{name}<br>t=%{{x:.2f}}s<br>amp=%{{customdata:.1f}} {units}<extra></extra>",
            )
        )

    if highlight_windows:
        for win in highlight_windows:
            wtype = str(win.get("type", "")).lower()
            fill = "rgba(239,68,68,0.18)" if "seizure" in wtype else "rgba(245,158,11,0.16)"
            line_c = t["seizure"] if "seizure" in wtype else t["uncertain"]
            fig.add_vrect(
                x0=win["startSec"],
                x1=win["endSec"],
                fillcolor=fill,
                line_width=1,
                line_color=line_c,
                annotation_text=win.get("label", ""),
            )

    if onset_sec is not None and times[0] <= onset_sec <= times[-1]:
        fig.add_vline(
            x=onset_sec,
            line_width=2,
            line_dash="dash",
            line_color=t["seizure"],
            annotation_text="Annotated Onset",
        )

    tick_vals = [(n_ch - 1 - ch_i) * spacing for ch_i in range(n_ch)]
    tick_text = [channel_names[ch_i] if ch_i < len(channel_names) else f"Ch {ch_i + 1}" for ch_i in range(n_ch)]
    template = "plotly_dark" if theme == "dark" else "plotly_white"
    fig.update_layout(
        template=template,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["bg"],
        title=title,
        xaxis_title="Time (s)",
        yaxis=dict(tickvals=tick_vals, ticktext=tick_text, title=f"Channel ({units})"),
        hovermode="x unified",
        height=height,
        margin=dict(l=16, r=16, t=44, b=24),
        showlegend=False,
    )
    return fig


def timeline_strip(
    blocks: list[dict[str, Any]],
    *,
    playhead_pct: float | None = None,
    onset_pct: float | None = None,
    theme: str = "dark",
    caption: str = "",
) -> None:
    """Render a continuous color-coded status timeline strip with optional playhead and onset line."""
    t = get_theme_tokens(theme)
    color_map = {"NORMAL": t["normal"], "SEIZURE": t["seizure"], "UNCERTAIN": t["uncertain"]}
    segs_html = "".join(
        f'<div title="{html.escape(b.get("label", b["status"]))}" style="width:{b["pct"]}%;height:100%;background:{color_map.get(b["status"], t["normal"])};"></div>'
        for b in blocks
    )
    playhead_html = (
        f'<div style="position:absolute;top:0;bottom:0;left:{playhead_pct:.2f}%;width:3px;background:#FFFFFF;box-shadow:0 0 6px #000;"></div>'
        if playhead_pct is not None
        else ""
    )
    onset_html = (
        f'<div title="Annotated Seizure Onset" style="position:absolute;top:0;bottom:0;left:{onset_pct:.2f}%;width:3px;background:{t["seizure"]};"></div>'
        if onset_pct is not None
        else ""
    )
    st.html(
        f"""
        <div style="margin:6px 0;">
            {f'<div style="font-size:12px;color:{t["muted"]};margin-bottom:4px;">{html.escape(caption)}</div>' if caption else ''}
            <div role="img" aria-label="Continuous EEG status timeline" style="position:relative;height:24px;border-radius:8px;overflow:hidden;border:1px solid {t["border"]};display:flex;background:{t["bg"]};">
                {segs_html}
                {onset_html}
                {playhead_html}
            </div>
        </div>
        """
    )


def prob_chart(
    df: pd.DataFrame,
    *,
    x_col: str = "time_label",
    rf_col: str | None = "rf_prob",
    cnn_col: str | None = "cnn_prob",
    threshold: float = 0.65,
    title: str = "Seizure Probability Trend",
    y_axis_title: str = "Probability",
    theme: str = "dark",
    height: int = 270,
) -> go.Figure:
    """Render a Plotly probability trend chart supporting RF, CNN, or Compare mode."""
    t = get_theme_tokens(theme)
    fig = go.Figure()
    if cnn_col and cnn_col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df[cnn_col],
                mode="lines+markers",
                name="1D-CNN",
                line=dict(color=t["teal"], width=2.4),
            )
        )
    if rf_col and rf_col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df[rf_col],
                mode="lines+markers",
                name="Random Forest",
                line=dict(color=t["blue"], width=2.2, dash="dot"),
            )
        )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=t["seizure"],
        annotation_text=f"Threshold ({threshold:.2f})",
    )
    fig.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["bg"],
        title=title,
        yaxis=dict(range=[0, 1.05], title=y_axis_title),
        xaxis_title="Time",
        hovermode="x unified",
        height=height,
        margin=dict(l=16, r=16, t=44, b=24),
    )
    return fig


def confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    *,
    labels: tuple[str, str] = ("Normal", "Seizure"),
    title: str = "Confusion Matrix (Predicted vs. Actual)",
    theme: str = "dark",
) -> go.Figure:
    """Render a Plotly confusion matrix heatmap."""
    t = get_theme_tokens(theme)
    cm_df = pd.DataFrame(cm, index=list(labels), columns=list(labels))
    fig = px.imshow(
        cm_df,
        text_auto=True,
        aspect="auto",
        title=title,
        labels=dict(x="Predicted", y="Actual", color="Windows"),
        color_continuous_scale=["#121B2E", "#1D4ED8", "#14B8A6"] if theme == "dark" else ["#ECFDF5", "#5EEAD4", "#0D9488"],
    )
    fig.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["bg"],
        margin=dict(l=16, r=16, t=48, b=20),
    )
    return fig


def notification_card(
    title: str,
    message: str,
    *,
    severity: str = "SEIZURE ALERT",
    timestamp: str = "",
    channel: str = "Local Demo Preview",
    is_simulated: bool = True,
    theme: str = "dark",
) -> None:
    """Render a caregiver notification preview card clearly distinguishing simulated vs live."""
    t = get_theme_tokens(theme)
    is_seizure = "SEIZURE" in severity.upper()
    border_c = t["seizure"] if is_seizure else (t["uncertain"] if "UNCERTAIN" in severity.upper() else t["normal"])
    sim_tag = "SIMULATED NOTIFICATION (NO REAL SMS/EMAIL SENT)" if is_simulated else "CONFIGURED CHANNEL"
    st.html(
        f"""
        <div class="nm-card" style="border-left:5px solid {border_c};">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
                <span style="font-size:12px;font-weight:700;color:{border_c};">{html.escape(title)}</span>
                <span class="nm-mono" style="font-size:11px;color:{t['muted']};">{html.escape(timestamp)}</span>
            </div>
            <div style="font-size:14px;color:{t['text']};margin-bottom:8px;">{html.escape(message)}</div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;color:{t['muted']};">
                <span>Channel: {html.escape(channel)}</span>
                <span class="nm-mono" style="color:{t['uncertain']};font-weight:600;">{sim_tag}</span>
            </div>
        </div>
        """
    )


def event_log(events: list[dict[str, Any]], *, theme: str = "dark", max_items: int = 8) -> None:
    """Render a scrollable accessible live event log."""
    t = get_theme_tokens(theme)
    if not events:
        empty_state("No events recorded yet", "Events appear here as windows are analyzed or acknowledged.", theme=theme)
        return
    rows = []
    for ev in events[:max_items]:
        lvl = str(ev.get("level", "INFO")).upper()
        c = t["seizure"] if lvl in ("ALERT", "HIGH", "SEIZURE") else (t["uncertain"] if lvl == "UNCERTAIN" else t["teal"])
        rows.append(
            f"""
            <div style="padding:8px 10px;border-radius:8px;background:{t['elevated']};border-left:3px solid {c};margin-bottom:6px;display:flex;justify-content:space-between;gap:8px;">
                <span style="font-size:13px;color:{t['text']};">{html.escape(str(ev.get('text', '')))}</span>
                <span class="nm-mono" style="font-size:11px;color:{t['muted']};white-space:nowrap;">{html.escape(str(ev.get('time', '')))}</span>
            </div>
            """
        )
    st.html(f'<div role="log" aria-live="polite">{"".join(rows)}</div>')


def quality_meter(channel: str, score: float, *, issue: str = "", theme: str = "dark") -> None:
    """Render a per-channel signal quality progress meter."""
    t = get_theme_tokens(theme)
    pct = max(0, min(100, int(round(score * 100))))
    bar_c = t["normal"] if pct >= 75 else (t["uncertain"] if pct >= 50 else t["seizure"])
    st.html(
        f"""
        <div style="margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;">
                <span class="nm-mono" style="font-weight:600;color:{t['text']};">{html.escape(channel)}</span>
                <span class="nm-mono" style="color:{bar_c};">{pct}% {f'· {html.escape(issue)}' if issue else ''}</span>
            </div>
            <div style="height:8px;border-radius:9999px;background:{t['bg']};border:1px solid {t['border']};overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{bar_c};"></div>
            </div>
        </div>
        """
    )


def empty_state(title: str, description: str, *, severity: str = "info", theme: str = "dark") -> None:
    """Render a clear empty/warning/error state banner."""
    t = get_theme_tokens(theme)
    c = t["uncertain"] if severity == "warning" else (t["seizure"] if severity == "error" else t["teal"])
    st.html(
        f"""
        <div class="nm-card" style="border:1.5px dashed {c};text-align:center;padding:24px;">
            <div style="font-size:16px;font-weight:700;color:{c};margin-bottom:6px;">{html.escape(title)}</div>
            <div style="font-size:14px;color:{t['muted']};max-width:560px;margin:0 auto;">{html.escape(description)}</div>
        </div>
        """
    )


def skeleton_loader(label: str = "Loading EEG signal windows...", *, theme: str = "dark") -> None:
    """Render a clean loading placeholder card."""
    t = get_theme_tokens(theme)
    st.html(
        f"""
        <div class="nm-card" style="padding:20px;">
            <div class="nm-mono" style="font-size:13px;color:{t['teal']};margin-bottom:10px;">{html.escape(label)}</div>
            <div style="height:14px;width:75%;border-radius:6px;background:{t['elevated']};margin-bottom:8px;"></div>
            <div style="height:14px;width:55%;border-radius:6px;background:{t['elevated']};"></div>
        </div>
        """
    )
