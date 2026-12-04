"""Login and Registration UI backed by persistent PBKDF2-hashed SQLite storage."""

from __future__ import annotations

import os

import streamlit as st

from backend.database import authenticate_user, init_db, register_user


def validate_demo_credentials(username: str, password: str) -> tuple[bool, str | None]:
    """Validate credentials against the persistent user database."""
    cleaned_user = username.strip()
    if not cleaned_user or not password:
        return False, "Please enter both a username and a password."

    ok, _, err = authenticate_user(cleaned_user, password)
    if ok:
        return True, None
    return False, err or "Incorrect username or password. Please try again."


def logout() -> None:
    """Clear all per-browser session data on logout."""
    st.session_state.clear()


def render_login_page() -> None:
    """Render the NeuroMitra healthcare Login & Registration screen."""
    init_db()
    _, center_col, _ = st.columns([1, 1.45, 1])

    with center_col:
        with st.container(key="login_card", border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge("NEUROMITRA", icon=":material/neurology:", color="blue")
                st.badge("LOCAL PERSISTENT AUTH", icon=":material/verified_user:", color="green")

            st.title("NeuroMitra", icon=":material/neurology:", anchor=False)
            st.write(
                "AI-Powered EEG Seizure Detection, Signal-Quality Screening, "
                "and Caregiver Alert System."
            )

            login_tab, register_tab = st.tabs(["Sign In", "Register Account"])

            with login_tab:
                with st.form("login_form"):
                    username = st.text_input(
                        "Username",
                        placeholder="Enter username (e.g. demo)",
                        key="login_username_input",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter password",
                        key="login_password_input",
                    )
                    submitted = st.form_submit_button(
                        "Sign In",
                        type="primary",
                        width="stretch",
                        icon=":material/login:",
                        key="login_submit",
                    )

                if submitted:
                    ok, user_info, err = authenticate_user(username, password)
                    if ok and user_info is not None:
                        st.session_state["is_authenticated"] = True
                        st.session_state["auth_user"] = user_info["username"]
                        st.session_state["auth_user_profile"] = user_info
                        st.rerun()
                    else:
                        st.error(err, title="Sign In Failed", icon=":material/error:")

                if os.getenv("NEUROMITRA_DEMO_MODE", "true").strip().lower() in {
                    "1", "true", "yes", "on"
                }:
                    st.info(
                        "Local testing account (stored as a salted PBKDF2 hash):\n"
                        "- **Username:** `demo`\n"
                        "- **Password:** `neuromitra2026`\n\n"
                        "Disable the demo account before deployment.",
                        title="Demo Credentials (Testing Only)",
                        icon=":material/key:",
                    )

            with register_tab:
                with st.form("register_form"):
                    reg_name = st.text_input("Full Name", placeholder="Dr. A. Sharma")
                    reg_username = st.text_input("Username", placeholder="Choose a username (min 3 chars)")
                    reg_email = st.text_input("Email (optional)", placeholder="clinician@hospital.org")
                    reg_role = st.selectbox(
                        "Role",
                        options=["Caregiver", "Researcher"],
                    )
                    reg_password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Minimum 8 characters",
                    )
                    reg_confirm = st.text_input(
                        "Confirm Password",
                        type="password",
                        placeholder="Re-enter password",
                    )
                    reg_submit = st.form_submit_button(
                        "Create Account",
                        type="primary",
                        width="stretch",
                        icon=":material/person_add:",
                    )

                if reg_submit:
                    if reg_password != reg_confirm:
                        st.error("Passwords do not match.", icon=":material/error:")
                    else:
                        ok, msg = register_user(
                            username=reg_username,
                            password=reg_password,
                            full_name=reg_name,
                            role=reg_role,
                            email=reg_email,
                        )
                        if ok:
                            st.success(
                                f"{msg} You can now switch to the **Sign In** tab and log in.",
                                icon=":material/check_circle:",
                            )
                        else:
                            st.error(msg, icon=":material/error:")

            st.caption(
                "Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes in SQLite. "
                "Admin accounts must be provisioned by an administrator. Research prototype — not for diagnosis."
            )

