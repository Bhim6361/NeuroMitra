"""Reusable status display components for NeuroMitra segment screening."""

from typing import Literal

import streamlit as st

STATUS_OPTIONS = ("NORMAL", "SEIZURE ALERT", "UNCERTAIN")

STATUS_CONFIG = {
    "NORMAL": {
        "icon": ":material/check_circle:",
        "badge_color": "green",
        "headline": "Routine Segment Monitoring",
        "definition": "No seizure pattern detected in this segment.",
        "guidance": "Continue passive monitoring. Screening output only — not a confirmed medical diagnosis.",
        "alert_fn": st.success,
    },
    "SEIZURE ALERT": {
        "icon": ":material/warning:",
        "badge_color": "red",
        "headline": "Caregiver Notification Needed",
        "definition": "Potential seizure activity detected and caregiver notification is needed.",
        "guidance": "Notify caregiver and review segment immediately. Screening alert only — not a confirmed diagnosis.",
        "alert_fn": st.error,
    },
    "UNCERTAIN": {
        "icon": ":material/help:",
        "badge_color": "orange",
        "headline": "Human Review Required",
        "definition": "The signal is poor or noisy and human review is required.",
        "guidance": "Check sensor contact and inspect raw EEG trace. Screening output only — not a confirmed diagnosis.",
        "alert_fn": st.warning,
    },
}


def display_status_card(
    status: str,
    *,
    is_active: bool = False,
    is_demo: bool = True,
    segment_id: str | None = None,
    variant: Literal["card", "banner"] = "card",
    key_prefix: str = "status_card",
) -> None:
    """Render a NeuroMitra screening status card or banner from a single status key.

    Parameters
    ----------
    status : str
        One of "NORMAL", "SEIZURE ALERT", or "UNCERTAIN".
    is_active : bool
        Highlights the card when it matches the currently active segment status.
    is_demo : bool
        Displays a clear Demo Mode indicator when simulated data is active.
    segment_id : str | None
        Optional EEG segment identifier to show on the card or banner.
    variant : {"card", "banner"}
        "card" renders a bordered status card; "banner" renders a native alert callout.
    key_prefix : str
        Prefix for the Streamlit container key so active styling can target it cleanly.
    """
    normalized = status.strip().upper()
    if normalized not in STATUS_CONFIG:
        st.warning(
            f"Unknown status '{status}'. Expected one of: {', '.join(STATUS_OPTIONS)}.",
            icon=":material/info:",
        )
        return

    cfg = STATUS_CONFIG[normalized]

    if variant == "banner":
        demo_prefix = "[DEMO MODE] " if is_demo else ""
        segment_suffix = f" ({segment_id})" if segment_id else ""
        cfg["alert_fn"](
            f"{cfg['definition']} {cfg['guidance']}",
            icon=cfg["icon"],
            title=f"{demo_prefix}Current Segment Status{segment_suffix}: {normalized}",
        )
        return

    slug = normalized.lower().replace(" ", "_")
    container_key = f"{key_prefix}_{slug}_active" if is_active else f"{key_prefix}_{slug}"

    with st.container(border=True, height="stretch", key=container_key):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(normalized, icon=cfg["icon"], color=cfg["badge_color"])
            if is_active:
                st.badge("ACTIVE", icon=":material/radio_button_checked:", color="blue")
            if is_active and is_demo:
                st.badge("DEMO MODE", icon=":material/science:", color="gray")

        st.markdown(f"**{cfg['headline']}**")
        st.write(cfg["definition"])
        if segment_id and is_active:
            st.caption(f"Active Segment: {segment_id}")
        st.caption(cfg["guidance"])
