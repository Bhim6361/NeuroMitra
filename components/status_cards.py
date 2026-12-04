"""Reusable status display components for NeuroMitra segment screening."""

from typing import Literal

import streamlit as st

STATUS_OPTIONS = ("NORMAL", "POSSIBLE SEIZURE ACTIVITY", "UNCERTAIN")

_SEIZURE_CFG = {
    "icon": ":material/warning:",
    "badge_color": "red",
    "headline": "Caregiver Notification Needed",
    "definition": "Possible seizure activity detected and caregiver notification is needed.",
    "guidance": "Notify caregiver and review segment immediately. Screening alert only — not a confirmed diagnosis.",
    "alert_fn": st.error,
}

STATUS_CONFIG = {
    "NORMAL": {
        "icon": ":material/check_circle:",
        "badge_color": "green",
        "headline": "Routine Segment Monitoring",
        "definition": "No seizure pattern detected in this segment.",
        "guidance": "Continue passive monitoring. Screening output only — not a confirmed medical diagnosis.",
        "alert_fn": st.success,
    },
    "POSSIBLE SEIZURE ACTIVITY": _SEIZURE_CFG,
    "SEIZURE ALERT": _SEIZURE_CFG,
    "UNCERTAIN": {
        "icon": ":material/help:",
        "badge_color": "orange",
        "headline": "Human Review Required",
        "definition": "The signal is poor, noisy, or borderline and human review is required.",
        "guidance": "Check sensor contact and inspect raw EEG trace. Screening output only — not a confirmed diagnosis.",
        "alert_fn": st.warning,
    },
}


def normalize_status_label(status: str | None) -> str:
    """Normalize legacy/alias status strings into canonical display categories."""
    if not isinstance(status, str) or not status.strip():
        return "UNCERTAIN"
    upper = status.strip().upper()
    if upper in ("SEIZURE ALERT", "POSSIBLE SEIZURE ACTIVITY", "SEIZURE"):
        return "POSSIBLE SEIZURE ACTIVITY"
    if upper == "NORMAL":
        return "NORMAL"
    return "UNCERTAIN"


def display_status_card(
    status: str,
    *,
    is_active: bool = False,
    is_demo: bool = True,
    segment_id: str | None = None,
    variant: Literal["card", "banner"] = "card",
    key_prefix: str = "status_card",
) -> None:
    """Render a NeuroMitra screening status card or banner from a single status key."""
    normalized = status.strip().upper() if isinstance(status, str) else ""
    if normalized not in STATUS_CONFIG:
        st.warning(
            f"Unknown status '{status}'. Expected one of: {', '.join(STATUS_OPTIONS)}.",
            icon=":material/info:",
        )
        return

    display_label = normalize_status_label(normalized)
    cfg = STATUS_CONFIG[normalized]

    if variant == "banner":
        demo_prefix = "[DEMO MODE] " if is_demo else ""
        segment_suffix = f" ({segment_id})" if segment_id else ""
        cfg["alert_fn"](
            f"{cfg['definition']} {cfg['guidance']}",
            icon=cfg["icon"],
            title=f"{demo_prefix}Current Segment Status{segment_suffix}: {display_label}",
        )
        return

    slug = display_label.lower().replace(" ", "_")
    if slug == "possible_seizure_activity":
        slug = "seizure_alert"
    container_key = f"{key_prefix}_{slug}_active" if is_active else f"{key_prefix}_{slug}"

    with st.container(border=True, height="stretch", key=container_key):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(display_label, icon=cfg["icon"], color=cfg["badge_color"])
            if is_active:
                st.badge("ACTIVE", icon=":material/radio_button_checked:", color="blue")
            if is_active and is_demo:
                st.badge("DEMO MODE", icon=":material/science:", color="gray")

        st.markdown(f"**{cfg['headline']}**")
        st.write(cfg["definition"])
        if segment_id and is_active:
            st.caption(f"Active Segment: {segment_id}")
        st.caption(cfg["guidance"])

