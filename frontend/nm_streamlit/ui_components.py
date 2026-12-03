"""Reusable NeuroMitra HTML/CSS cards preserving the exact HTML frontend look."""

from __future__ import annotations

from html import escape
from typing import Any
import streamlit as st


def _classification_tokens(classification: str) -> tuple[str, str]:
    if classification == "SEIZURE ALERT":
        return "#B91C1C", "nm-pill-alert"
    if classification == "NORMAL":
        return "#0D5C4B", "nm-pill-normal"
    return "#B45309", "nm-pill-warn"


def render_top_header_bar(segment: dict[str, Any], model_label: str) -> None:
    """Render the floating top pill header bar matching index.html."""
    is_live = bool(st.session_state.nm_backend_connected)
    mode_pill_cls = "nm-pill-normal" if is_live else "nm-pill-warn"
    mode_label = "Live API" if is_live else "Demo Mode"

    is_demo_data = bool(segment.get("is_demo", True))
    subtitle = (
        "CHB-MIT · chb01"
        if is_demo_data
        else f"{segment.get('patient_id', 'patient')} · {segment.get('source_label', 'recording')}"
    )
    pending_count = sum(
        1
        for a in st.session_state.nm_alerts
        if a.get("review_status") in ("Pending Review", "Needs Review")
    )
    alert_pill = (
        f'<span class="nm-pill nm-pill-alert nm-pill-mono">Alerts: {pending_count}</span>'
        if pending_count > 0
        else '<span class="nm-pill nm-pill-neutral nm-pill-mono">Alerts: 0</span>'
    )

    st.html(
        f"""
        <div class="header-pill-bar">
          <div style="display:flex;align-items:center;gap:12px;min-width:0;">
            <span class="nm-logo-badge">N</span>
            <div>
              <div style="font-family:'Outfit',sans-serif;font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#1F1B18;">NEUROMITRA</div>
              <div class="nm-muted" style="font-size:12px;">{escape(subtitle)}</div>
            </div>
          </div>

          <div class="nm-command-pill">
            <span style="width:20px;height:20px;border-radius:9999px;background:#0D5C4B;color:#fff;display:inline-flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;">AI</span>
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
              Inspecting {escape(segment['name'])} ({escape(model_label)})
            </span>
          </div>

          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="nm-pill {mode_pill_cls}">{escape(mode_label)}</span>
            <span class="nm-pill nm-pill-neutral">{escape(model_label)}</span>
            {alert_pill}
          </div>
        </div>
        """
    )


def render_classification_hero_header(segment: dict[str, Any]) -> None:
    """Render the Segment classification hero status header inside the frosted card."""
    color_hex, pill_cls = _classification_tokens(segment["classification"])
    conf = segment.get("confidence")
    if isinstance(conf, (int, float)):
        suffix = "gated" if segment["classification"] == "UNCERTAIN" else "conf"
        conf_text = f"{conf:.1f}% {suffix}"
    else:
        conf_text = "N/A"

    sr = int(segment.get("signal", {}).get("samplingRate", 256))
    source_badge = (
        '<span class="nm-pill nm-pill-warn">DEMO DATA</span>'
        if segment.get("is_demo", True)
        else '<span class="nm-pill nm-pill-normal">REAL PATIENT / BACKEND</span>'
    )

    st.html(
        f"""
        <div class="frosted-card" style="margin-bottom:0.6rem;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="nm-muted" style="font-size:14px;">Segment classification</span>
                {source_badge}
                <span class="nm-pill nm-pill-neutral nm-pill-mono">{escape(segment.get('source_label', 'Demo Preset'))}</span>
              </div>
              <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:6px;">
                <span class="nm-headline-lg" style="color:{color_hex};">{escape(segment['classification'])}</span>
                <span class="nm-pill {pill_cls} nm-pill-mono">{escape(conf_text)}</span>
              </div>
              <p class="nm-muted" style="margin:6px 0 0 0;font-size:12.5px;">{escape(segment['desc'])}</p>
            </div>
            <span class="nm-pill nm-pill-neutral nm-pill-mono">{sr} Hz</span>
          </div>

          <div class="nm-mini-grid">
            <div>
              <div class="nm-muted" style="font-size:12px;">Signal Gate</div>
              <div class="nm-pill-mono" style="font-size:15px;font-weight:600;margin-top:2px;">{escape(segment.get('gate_label', 'N/A'))}</div>
            </div>
            <div>
              <div class="nm-muted" style="font-size:12px;">Active Model</div>
              <div style="font-size:15px;font-weight:600;margin-top:2px;">{escape('Compact CNN' if st.session_state.nm_active_model == 'cnn' else 'Random Forest')}</div>
            </div>
            <div>
              <div class="nm-muted" style="font-size:12px;">Window</div>
              <div class="nm-pill-mono" style="font-size:15px;font-weight:600;margin-top:2px;">{escape(segment.get('window_label', '00:00–00:10s'))}</div>
            </div>
          </div>
        </div>
        """
    )


def render_peak_cards(metrics: dict[str, Any], sampling_rate: int = 256) -> None:
    """Render the Cobalt Blue and Emerald Teal glowing peak-chart cards."""
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.html(
            f"""
            <div class="peak-card-blue">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <span style="font-size:12px;color:rgba(255,255,255,0.82);">{escape(metrics['tag'])}</span>
                <span style="padding:3px 10px;border-radius:9999px;background:rgba(255,255,255,0.14);border:1px solid rgba(255,255,255,0.3);font-size:11px;font-weight:600;">{escape(metrics['label'])}</span>
              </div>
              <svg viewBox="0 0 260 95" style="width:100%;height:96px;overflow:visible;margin:4px 0;" aria-hidden="true">
                <defs>
                  <linearGradient id="blueArea" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#3B82F6" stop-opacity="0.40"></stop>
                    <stop offset="100%" stop-color="#3B82F6" stop-opacity="0"></stop>
                  </linearGradient>
                </defs>
                <path d="M 8 82 C 55 80, 82 68, 112 24 C 122 10, 134 10, 144 27 C 168 66, 205 78, 252 80 L 252 92 L 8 92 Z" fill="url(#blueArea)"></path>
                <path class="peak-path" d="M 8 82 C 55 80, 82 68, 112 24 C 122 10, 134 10, 144 27 C 168 66, 205 78, 252 80" fill="none" stroke="#60A5FA" stroke-width="2.5" stroke-linecap="round"></path>
                <circle class="peak-dot" cx="128" cy="14" r="8" fill="#3B82F6" fill-opacity="0.35" style="transform-box:fill-box;transform-origin:center;"></circle>
                <circle class="peak-dot" cx="128" cy="14" r="4" fill="#EFF6FF" stroke="#60A5FA" stroke-width="2" style="transform-box:fill-box;transform-origin:center;"></circle>
              </svg>
              <div style="text-align:center;">
                <div style="font-size:12px;color:rgba(255,255,255,0.82);">Seizure sensitivity</div>
                <div class="nm-mono-lg" style="color:#FFFFFF;margin-top:2px;">{metrics['sensitivity']:.1f}%</div>
                <div style="font-size:11px;font-weight:600;color:rgba(255,255,255,0.82);margin-top:2px;">{escape(metrics['sens_sub'])}</div>
              </div>
            </div>
            """
        )

    with col2:
        st.html(
            f"""
            <div class="peak-card-emerald">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <span style="display:inline-flex;align-items:center;gap:6px;font-size:12px;color:rgba(255,255,255,0.85);">
                  <span style="width:8px;height:8px;border-radius:9999px;background:#D5EBE4;display:inline-block;"></span>
                  Live gate
                </span>
                <span style="padding:3px 10px;border-radius:9999px;background:rgba(255,255,255,0.14);border:1px solid rgba(255,255,255,0.3);font-size:11px;font-weight:600;">{sampling_rate} Hz EEG</span>
              </div>
              <svg viewBox="0 0 260 95" style="width:100%;height:96px;overflow:visible;margin:4px 0;" aria-hidden="true">
                <defs>
                  <linearGradient id="emeraldArea" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#10B981" stop-opacity="0.40"></stop>
                    <stop offset="100%" stop-color="#10B981" stop-opacity="0"></stop>
                  </linearGradient>
                </defs>
                <path d="M 8 82 C 50 79, 90 68, 125 54 C 160 40, 182 34, 208 16 C 224 6, 236 14, 252 34 L 252 92 L 8 92 Z" fill="url(#emeraldArea)"></path>
                <path class="peak-path" d="M 8 82 C 50 79, 90 68, 125 54 C 160 40, 182 34, 208 16 C 224 6, 236 14, 252 34" fill="none" stroke="#34D399" stroke-width="2.5" stroke-linecap="round"></path>
                <circle class="peak-dot" cx="220" cy="11" r="8" fill="#10B981" fill-opacity="0.35" style="transform-box:fill-box;transform-origin:center;"></circle>
                <circle class="peak-dot" cx="220" cy="11" r="4" fill="#ECFDF5" stroke="#34D399" stroke-width="2" style="transform-box:fill-box;transform-origin:center;"></circle>
              </svg>
              <div style="text-align:center;">
                <div style="font-size:12px;color:rgba(255,255,255,0.82);">Clean signal pass rate</div>
                <div class="nm-mono-lg" style="color:#FFFFFF;margin-top:2px;">{metrics['pass_rate']:.1f}%</div>
                <div style="font-size:11px;font-weight:600;color:rgba(255,255,255,0.82);margin-top:2px;">{escape(metrics['far_sub'])}</div>
              </div>
            </div>
            """
        )


def render_supporting_metric_cards(metrics: dict[str, Any]) -> None:
    """Render Detection delay and Uncertain gated frosted cards."""
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.html(
            f"""
            <div class="frosted-card">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:15px;font-weight:600;">Detection delay</span>
                <span class="nm-pill nm-pill-neutral">Timer</span>
              </div>
              <div class="nm-mono-lg" style="margin-top:10px;">{metrics['delay_sec']:.1f} s</div>
              <div style="display:flex;align-items:center;gap:8px;margin-top:6px;flex-wrap:wrap;">
                <span class="nm-pill nm-pill-normal nm-pill-mono">{escape(metrics['delay_pill'])}</span>
                <span class="nm-muted" style="font-size:12px;">from onset</span>
              </div>
            </div>
            """
        )

    with col2:
        st.html(
            f"""
            <div class="frosted-card">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:15px;font-weight:600;">Uncertain gated</span>
                <span class="nm-pill nm-pill-neutral">Gate</span>
              </div>
              <div class="nm-mono-lg" style="margin-top:10px;">{metrics['uncertain_rate']:.1f}%</div>
              <div style="display:flex;align-items:center;gap:8px;margin-top:6px;flex-wrap:wrap;">
                <span class="nm-pill nm-pill-warn">Human review</span>
                <span class="nm-muted" style="font-size:12px;">noisy segments</span>
              </div>
            </div>
            """
        )


def render_two_hour_risk_card(
    risk: dict[str, Any],
    *,
    is_demo_data: bool,
) -> None:
    """Render the 2-Hour Seizure Risk card strictly enforcing Medical Safety rules."""
    risk_state = risk.get("state", "unavailable")
    if risk_state == "ready" and risk.get("risk_score") is not None:
        score_text = f"{risk['risk_score']:.1f}%"
        status_label = str(risk.get("status_label") or "Available")
        status_pill_cls = (
            "nm-pill-warn" if "elevated" in status_label.lower() else "nm-pill-normal"
        )
    elif risk_state == "error":
        score_text = "Unavailable"
        status_label = "API Error"
        status_pill_cls = "nm-pill-alert"
    elif risk_state == "loading":
        score_text = "Loading..."
        status_label = "Checking Backend"
        status_pill_cls = "nm-pill-neutral"
    else:
        score_text = "Unavailable"
        status_label = "Unavailable"
        status_pill_cls = "nm-pill-warn"

    pred_ts = str(risk.get("prediction_timestamp") or "Unavailable")
    eeg_ts = str(risk.get("eeg_timestamp") or "Unavailable")
    source_pill = (
        '<span class="nm-pill nm-pill-warn">DEMO DATA (Not Real Patient)</span>'
        if is_demo_data
        else '<span class="nm-pill nm-pill-normal">REAL PATIENT DATA</span>'
    )

    st.html(
        f"""
        <div class="frosted-card" style="margin-top:0.5rem;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="nm-headline-md">Experimental seizure-risk forecast — next 2 hours</span>
                {source_pill}
              </div>
              <p class="nm-muted" style="margin:4px 0 0 0;">{escape(str(risk.get('reason') or ''))}</p>
            </div>
            <span class="nm-pill {status_pill_cls}">{escape(status_label)}</span>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-top:12px;">
            <div style="background:rgba(234,227,217,0.7);border:1px solid #fff;border-radius:14px;padding:10px 12px;">
              <div class="nm-muted" style="font-size:12px;">2-hour risk score</div>
              <div class="nm-pill-mono" style="font-size:20px;font-weight:700;margin-top:4px;">{escape(score_text)}</div>
            </div>
            <div style="background:rgba(234,227,217,0.7);border:1px solid #fff;border-radius:14px;padding:10px 12px;">
              <div class="nm-muted" style="font-size:12px;">Forecast status</div>
              <div style="font-size:15px;font-weight:600;margin-top:6px;">{escape(status_label)}</div>
            </div>
            <div style="background:rgba(234,227,217,0.7);border:1px solid #fff;border-radius:14px;padding:10px 12px;">
              <div class="nm-muted" style="font-size:12px;">Prediction timestamp</div>
              <div class="nm-pill-mono" style="font-size:13px;font-weight:600;margin-top:6px;">{escape(pred_ts)}</div>
            </div>
            <div style="background:rgba(234,227,217,0.7);border:1px solid #fff;border-radius:14px;padding:10px 12px;">
              <div class="nm-muted" style="font-size:12px;">EEG data timestamp</div>
              <div class="nm-pill-mono" style="font-size:13px;font-weight:600;margin-top:6px;">{escape(eeg_ts)}</div>
            </div>
          </div>

          <p class="nm-muted" style="margin:10px 0 0 0;font-size:11.5px;">
            Medical safety notice: The current-window EEG seizure classifier is NOT a validated 2-hour forecasting model.
            NeuroMitra does not fabricate future risk predictions, is not clinically validated, and is not a medical diagnosis.
          </p>
        </div>
        """
    )


def render_footer() -> None:
    """Render the persistent non-diagnostic footer."""
    st.html(
        """
        <div class="nm-footer-note">
          <span>Monitoring support only — NeuroMitra helps caregivers respond sooner and does not diagnose epilepsy.</span>
          <span class="nm-pill-mono">Team TechNova · CHB-MIT Prototype</span>
        </div>
        """
    )
