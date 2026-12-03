"""Automated AppTest and unit tests for the NeuroMitra Streamlit frontend."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")

from nm_streamlit.api_client import (
    fetch_two_hour_risk,
    format_confidence_percent,
    normalize_classification,
)
from nm_streamlit.demo_data import generate_demo_signal


class NeuroMitraUnitTests(unittest.TestCase):
    def test_classification_normalization(self) -> None:
        self.assertEqual(normalize_classification("SEIZURE ALERT"), "SEIZURE ALERT")
        self.assertEqual(normalize_classification("ictal"), "SEIZURE ALERT")
        self.assertEqual(normalize_classification("normal"), "NORMAL")
        self.assertEqual(normalize_classification("noisy"), "UNCERTAIN")

    def test_confidence_formatting(self) -> None:
        self.assertEqual(format_confidence_percent(0.964), 96.4)
        self.assertEqual(format_confidence_percent(91.8), 91.8)
        self.assertIsNone(format_confidence_percent("bad"))

    def test_demo_signal_generation(self) -> None:
        sig = generate_demo_signal("seizure")
        self.assertEqual(sig["samplingRate"], 256)
        self.assertEqual(len(sig["channels"]), 4)
        self.assertEqual(len(sig["channels"][0]["samples"]), 2560)

    def test_two_hour_risk_rejects_unvalidated_backend_output(self) -> None:
        with patch(
            "nm_streamlit.api_client._request_json",
            return_value={"risk_score": 0.85, "status": "Risk elevated"},
        ):
            res = fetch_two_hour_risk("http://localhost:8000")
            self.assertEqual(res["state"], "unavailable")
            self.assertEqual(res["status_label"], "Unavailable")
            self.assertIsNone(res["risk_score"])


class NeuroMitraStreamlitAppTests(unittest.TestCase):
    def test_all_five_pages_render_without_exceptions(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        self.assertFalse(at.exception)

        for page_path in (
            "app_pages/eeg_monitoring.py",
            "app_pages/caregiver_alerts.py",
            "app_pages/model_performance.py",
            "app_pages/seizure_risk.py",
        ):
            at.switch_page(page_path).run()
            self.assertFalse(at.exception, f"Exception on {page_path}: {at.exception}")

    def test_overview_segment_and_model_switching(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.segmented_control(key="overview_demo_seg_pills").set_value("Normal").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nm_demo_segment_key"], "normal")

        at.segmented_control(key="sidebar_model_selector").set_value("Random Forest").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nm_active_model"], "rf")

    def test_caregiver_alert_dispatch(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        initial_count = len(at.session_state["nm_alerts"])
        at.button(key="overview_primary_action").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["nm_alerts"]), initial_count + 1)

    def test_two_hour_risk_remains_unavailable_in_demo_mode(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.switch_page("app_pages/seizure_risk.py").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nm_two_hour_risk"]["status_label"], "Unavailable")
        self.assertIsNone(at.session_state["nm_two_hour_risk"]["risk_score"])


if __name__ == "__main__":
    unittest.main()
