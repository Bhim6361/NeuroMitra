"""Reusable frontend prediction-results panel for NeuroMitra."""

import math
from typing import Any

import streamlit as st

from components.status_cards import (
    STATUS_CONFIG,
    STATUS_OPTIONS,
    display_status_card,
    normalize_status_label,
)


def normalize_prediction_result(
    prediction_label: Any,
    confidence: Any = None,
    *,
    signal_quality_ok: bool = True,
) -> tuple[str, str | None, str]:
    """Validate model prediction inputs and fall back safely to UNCERTAIN."""
    if not signal_quality_ok:
        return (
            "UNCERTAIN",
            "Not used (quality failed)",
            "Signal-quality check failed (poor or noisy signal). Human review is required.",
        )

    if prediction_label is None or not isinstance(prediction_label, str) or not prediction_label.strip():
        return (
            "UNCERTAIN",
            "Not provided",
            "Model prediction output is missing or unavailable. Human review is required.",
        )

    raw_upper = prediction_label.strip().upper()
    if raw_upper not in STATUS_CONFIG:
        return (
            "UNCERTAIN",
            "Not provided",
            f"Model label '{prediction_label}' is invalid (expected {', '.join(STATUS_OPTIONS)}). "
            "Human review is required.",
        )
    normalized = normalize_status_label(raw_upper)

    if confidence is None:
        formatted_conf = "Not provided"
    elif isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return (
            "UNCERTAIN",
            "Invalid",
            "Model confidence value is non-numeric. Human review is required.",
        )
    else:
        conf_float = float(confidence)
        if math.isnan(conf_float) or math.isinf(conf_float) or not (0.0 <= conf_float <= 1.0):
            return (
                "UNCERTAIN",
                "Invalid",
                "Model confidence must be between 0.0 and 1.0. Human review is required.",
            )
        formatted_conf = f"{conf_float:.1%}"

    fallback_reason = (
        "Signal was marked UNCERTAIN. Human review is required."
        if normalized == "UNCERTAIN"
        else ""
    )
    return normalized, formatted_conf, fallback_reason


def render_prediction_results_panel(
    prediction_label: Any = None,
    confidence: Any = None,
    *,
    signal_quality_ok: bool = True,
    is_mock_input: bool = False,
    model_mode_label: str | None = None,
) -> str:
    """Render the NeuroMitra prediction-results panel."""
    resolved_status, formatted_conf, fallback_reason = normalize_prediction_result(
        prediction_label,
        confidence,
        signal_quality_ok=signal_quality_ok,
    )

    with st.container(border=True, key="prediction_results_panel"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Model Prediction Results", icon=":material/psychology:")
            if is_mock_input:
                st.badge("DEMONSTRATION MODE", icon=":material/science:", color="orange")
            else:
                st.badge(model_mode_label or "TRAINED ML MODEL", icon=":material/hub:", color="blue")

        display_status_card(
            resolved_status,
            is_active=True,
            is_demo=is_mock_input,
            variant="banner",
        )

        p1, p2, p3 = st.columns(3)
        p1.metric("Prediction Status", resolved_status, border=True)
        p2.metric("Probability / Score", formatted_conf, border=True)
        p3.metric(
            "Signal Quality Check",
            "Passed" if signal_quality_ok else "Failed",
            border=True,
        )

        if fallback_reason:
            st.info(
                fallback_reason,
                title="Human Review Guidance",
                icon=":material/person_search:",
            )

        st.caption(
            "Screening decision support only — not a confirmed medical diagnosis. "
            "Missing, invalid, or low-quality inputs automatically fall back to UNCERTAIN."
        )

    return resolved_status

