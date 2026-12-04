"""Sidebar navigation, patient/model selectors, connection status, and theme toggle."""

from __future__ import annotations

import streamlit as st

from ml.eeg_processor import get_model_info
from mock_data import get_patients_catalog

NAV_PAGES = [
    "Overview",
    "Patients",
    "EEG Monitoring",
    "Caregiver Alerts",
    "Model Performance",
    "2-Hour Seizure Risk",
    "Live EEG Monitor",
    "2 Hours Before Detection",
    "Performance & Evaluation",
    "Model Insights",
    "Signal Quality Review",
    "Alerts & Caregiver",
    "Data & Pipeline",
    "Settings & About",
]


def render_sidebar() -> dict:
    """Render NeuroMitra left sidebar and return active selections."""
    catalog = get_patients_catalog()
    model_info = get_model_info()
    st.session_state.setdefault("nm_theme", "dark")
    st.session_state.setdefault("demo_mode_enabled", True)

    with st.sidebar:
        st.markdown("## 🧠 NeuroMitra")
        st.caption("by TechNova · AI Seizure Monitoring")
        st.divider()

        st.subheader("Navigation", icon=":material/menu:")
        page = st.radio(
            "Workspace Page",
            options=NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        patient_labels = {p["patient_id"]: p["label"] for p in catalog}
        selected_pid = st.selectbox(
            "Patient (CHB-MIT)",
            options=list(patient_labels.keys()),
            format_func=lambda pid: patient_labels[pid],
            key="sidebar_patient_selector",
        )
        active_patient = next(p for p in catalog if p["patient_id"] == selected_pid)

        model_choice = st.segmented_control(
            "Detection Model",
            options=["Random Forest", "CNN", "Compare"],
            default="Compare",
            key="sidebar_model_selector",
            width="stretch",
        ) or "Compare"

        st.divider()
        is_dark = st.toggle(
            "Dark Navy Theme",
            value=(st.session_state["nm_theme"] == "dark"),
            key="sidebar_theme_toggle",
        )
        new_theme = "dark" if is_dark else "light"
        if new_theme != st.session_state["nm_theme"]:
            st.session_state["nm_theme"] = new_theme
            st.rerun()

        is_demo = st.toggle(
            "Demo Mode",
            value=bool(st.session_state["demo_mode_enabled"]),
            key="sidebar_demo_toggle",
        )
        st.session_state["demo_mode_enabled"] = is_demo

        st.caption(
            f"● {'Demo data · 256 Hz' if not model_info['model_available'] else 'Trained model ready'}"
        )

    return {
        "page": page,
        "patient": active_patient,
        "model_choice": model_choice,
        "theme": st.session_state["nm_theme"],
        "is_demo": st.session_state["demo_mode_enabled"],
    }


