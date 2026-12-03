"""Sidebar controls for the NeuroMitra Streamlit frontend."""

import streamlit as st


def render_sidebar() -> dict:
    """Render the sidebar controls and return the user's selections."""
    with st.sidebar:
        st.title("NeuroMitra")
        st.caption("Cognitive & Neurological Wellness Companion")
        st.divider()

        st.subheader("Display Settings")
        days = st.slider(
            "Days of sample history",
            min_value=7,
            max_value=30,
            value=14,
            help="Adjust how many days of mock data to show in the charts.",
        )

        session_mode = st.selectbox(
            "Focus Session Mode",
            options=["All Sessions", "Deep Focus", "Mindful Break", "Evening Wind-down"],
        )

        show_raw_data = st.checkbox("Show raw data table", value=True)

        st.divider()
        st.info(
            "Frontend Demo Mode: Currently showing sample data generated with "
            "NumPy and Pandas. Connect your team's backend API here later."
        )

    return {
        "days": days,
        "session_mode": session_mode,
        "show_raw_data": show_raw_data,
    }
