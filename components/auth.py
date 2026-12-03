"""Demo login page and session-state helpers for the NeuroMitra frontend."""

import streamlit as st

# Clearly labelled demo credentials for frontend UI testing only.
# Do NOT use hardcoded credentials in production or to protect real patient data.
DEMO_CREDENTIALS = {
    "demo": "neuromitra2026",
}


def validate_demo_credentials(username: str, password: str) -> tuple[bool, str | None]:
    """Validate non-empty demo credentials against DEMO_CREDENTIALS.

    Returns (is_valid, error_message).
    """
    cleaned_user = username.strip()
    if not cleaned_user or not password:
        return False, "Please enter both a username and a password."

    expected_password = DEMO_CREDENTIALS.get(cleaned_user)
    if expected_password is None or password != expected_password:
        return False, "Incorrect demo username or password. Please try again."

    return True, None


def render_login_page() -> None:
    """Render the NeuroMitra healthcare demo login screen."""
    _, center_col, _ = st.columns([1, 1.35, 1])

    with center_col:
        with st.container(key="login_card", border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge("FRONTEND DEMO", icon=":material/science:", color="orange")
                st.badge("LOCAL UI ONLY", icon=":material/lock_open:", color="blue")

            st.title("NeuroMitra", icon=":material/neurology:", anchor=False)
            st.write(
                "Clinical wellness tracking, EEG waveform visualization, and caregiver "
                "alert triage frontend."
            )

            with st.form("login_form"):
                username = st.text_input(
                    "Username",
                    placeholder="Enter demo username",
                    key="login_username_input",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter demo password",
                    key="login_password_input",
                )
                submitted = st.form_submit_button(
                    "Login",
                    type="primary",
                    width="stretch",
                    icon=":material/login:",
                )

            if submitted:
                is_valid, error_msg = validate_demo_credentials(username, password)
                if is_valid:
                    st.session_state["is_authenticated"] = True
                    st.session_state["auth_user"] = username.strip()
                    st.rerun()
                else:
                    st.error(error_msg, title="Login Failed", icon=":material/error:")

            st.info(
                "Use these demo credentials to test the frontend:\n"
                "- **Username:** `demo`\n"
                "- **Password:** `neuromitra2026`",
                title="Demo Credentials (Testing Only)",
                icon=":material/key:",
            )

            st.warning(
                "Demo authentication is for frontend demonstration only and does not connect "
                "to a database or identity provider. It is **not** suitable for protecting "
                "real patient or clinical data.",
                title="Security Notice",
                icon=":material/shield:",
            )
