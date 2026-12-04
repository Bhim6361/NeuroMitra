"""Automated end-to-end tests for NeuroMitra backend, ML processing, DB, and Streamlit UI."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path

import httpx2
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from backend.database import (
    acknowledge_alert,
    authenticate_user,
    create_alert,
    create_caregiver,
    create_patient,
    get_caregivers_for_patient,
    init_db,
    link_patient_caregiver,
    list_alerts,
    list_analysis_records,
    list_patients,
    register_user,
    save_analysis_record,
)
from backend.main import app as fastapi_app
from backend.notifications import dispatch_caregiver_notification
from backend.signal_quality import assess_signal_quality
from ml.eeg_processor import (
    CATEGORY_NORMAL,
    CATEGORY_SEIZURE,
    CATEGORY_UNCERTAIN,
    load_cached_evaluation_report,
    parse_eeg_file,
    prepare_signal_matrix,
    preprocess_eeg_signal,
    run_eeg_analysis,
)


class TestNeuroMitraEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_neuromitra.db"
        os.environ["NEUROMITRA_DB_PATH"] = str(self.db_path)
        init_db(self.db_path)

    def tearDown(self) -> None:
        os.environ.pop("NEUROMITRA_DB_PATH", None)
        self.tmp_dir.cleanup()

    def test_auth_registration_and_hashed_passwords(self) -> None:
        ok, msg = register_user("dr_test", "secret123", "Dr. Test", "Researcher", "test@nm.org", db_path=self.db_path)
        self.assertTrue(ok, msg)
        auth_ok, user, _ = authenticate_user("dr_test", "secret123", db_path=self.db_path)
        self.assertTrue(auth_ok)
        self.assertEqual(user["username"], "dr_test")
        self.assertEqual(user["role"], "Researcher")
        bad_ok, _, _ = authenticate_user("dr_test", "wrongpass", db_path=self.db_path)
        self.assertFalse(bad_ok)
        admin_ok, admin_msg = register_user(
            "self_admin", "securepass123", "Self Admin", "Admin", db_path=self.db_path
        )
        self.assertFalse(admin_ok)
        self.assertIn("provisioned", admin_msg)

    def test_patient_caregiver_and_alerts_persistence(self) -> None:
        ok, pid, _ = create_patient("CHB99", "Test Patient", 22, "Female", "Notes", 256.0, "demo", db_path=self.db_path)
        self.assertTrue(ok)
        ok_c, cid, _ = create_caregiver("Test Caregiver", "Parent", "+1555", "cg@nm.org", "+1555", "Email", db_path=self.db_path)
        self.assertTrue(ok_c)
        link_patient_caregiver(pid, cid, is_primary=True, db_path=self.db_path)
        linked = get_caregivers_for_patient(pid, db_path=self.db_path)
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0]["full_name"], "Test Caregiver")

        notif = dispatch_caregiver_notification(channel="Email", recipient="cg@nm.org", subject="Test", message="Body")
        self.assertEqual(notif["mode"], "demonstration")

        aid = create_alert(
            patient_id=pid,
            segment_label="SEG-1",
            category=CATEGORY_SEIZURE,
            severity="High",
            message="Test alert",
            notification_channel=notif["channel"],
            notification_status=notif["status"],
            db_path=self.db_path,
        )
        alerts = list_alerts(pid, db_path=self.db_path)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["status"], "Active")

        ack_ok = acknowledge_alert(aid, "demo", "Checked", db_path=self.db_path)
        self.assertTrue(ack_ok)
        alerts_after = list_alerts(pid, db_path=self.db_path)
        self.assertEqual(alerts_after[0]["status"], "Acknowledged")

    def test_live_simulation_uses_eeg_scores_and_quality_gated_confirmation(self) -> None:
        from ml.live_simulation import (
            analyze_live_eeg_window,
            generate_live_eeg_window,
        )
        from mock_data import evaluate_consecutive_alert

        normal = analyze_live_eeg_window(
            generate_live_eeg_window("Normal", 0),
            sfreq=128.0,
            window_seconds=4,
            threshold=0.65,
        )
        noisy = analyze_live_eeg_window(
            generate_live_eeg_window("Noisy", 0),
            sfreq=128.0,
            window_seconds=4,
            threshold=0.65,
        )
        seizure_like = analyze_live_eeg_window(
            generate_live_eeg_window("Seizure-like", 0),
            sfreq=128.0,
            window_seconds=4,
            threshold=0.65,
        )

        self.assertLess(normal["probability"], 0.65)
        self.assertTrue(normal["quality_ok"])
        self.assertFalse(noisy["quality_ok"])
        self.assertGreaterEqual(seizure_like["probability"], 0.65)
        self.assertTrue(seizure_like["quality_ok"])

        windows = [
            {
                "probability": seizure_like["probability"],
                "quality_score": seizure_like["quality_score"],
                "quality_ok": seizure_like["quality_ok"],
            }
            for _ in range(3)
        ]
        self.assertEqual(
            evaluate_consecutive_alert(windows, 1, "probability", 0.65, 3),
            (False, 2),
        )
        self.assertEqual(
            evaluate_consecutive_alert(windows, 2, "probability", 0.65, 3),
            (True, 3),
        )
        blocked_noisy = [
            {"probability": 0.9, "quality_score": 0.95, "quality_ok": False}
        ]
        self.assertEqual(
            evaluate_consecutive_alert(blocked_noisy, 0, "probability", 0.65, 1),
            (False, 0),
        )

    def test_csv_validation_preprocessing_quality_and_inference(self) -> None:
        # Build synthetic 10s 2-channel CSV with missing values
        sfreq = 256.0
        n = int(sfreq * 10)
        t = np.arange(n) / sfreq
        ch1 = 20.0 * np.sin(2 * np.pi * 10.0 * t)
        ch2 = 15.0 * np.cos(2 * np.pi * 12.0 * t)
        ch1[10] = np.nan
        df = pd.DataFrame({"time": t, "Fp1-F7": ch1, "T7-P7": ch2})
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        parsed, err = parse_eeg_file("multi_ch.csv", csv_bytes)
        self.assertIsNone(err)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed["inferred_sfreq"], 256.0, delta=1.0)
        self.assertEqual(parsed["total_missing"], 1)

        matrix, used_ch, missing_cnt = prepare_signal_matrix(parsed["dataframe"], ["Fp1-F7", "T7-P7"], missing_strategy="linear")
        self.assertEqual(matrix.shape, (2, n))
        self.assertEqual(missing_cnt, 1)

        filtered, meta = preprocess_eeg_signal(matrix, 256.0)
        self.assertEqual(filtered.shape, (2, n))
        self.assertGreater(len(meta["steps"]), 0)

        qual_ok = assess_signal_quality(filtered, sampling_rate=256.0)
        self.assertTrue(qual_ok["is_valid"])

        qual_flat = assess_signal_quality(np.zeros((2, 512)), sampling_rate=256.0)
        self.assertFalse(qual_flat["is_valid"])
        self.assertEqual(qual_flat["quality"], "UNCERTAIN")

        res = run_eeg_analysis(matrix, 256.0)
        self.assertIn(res["overall_status"], (CATEGORY_NORMAL, CATEGORY_SEIZURE, CATEGORY_UNCERTAIN))
        self.assertEqual(res["total_windows"], len(res["segments"]))
        self.assertGreater(res["total_windows"], 0)

        patients = list_patients(db_path=self.db_path)
        analysis_id = save_analysis_record(
            upload_id=None,
            patient_id=patients[0]["id"],
            model_mode=res["model_mode"],
            model_name=res["model_name"],
            overall_status=res["overall_status"],
            overall_probability=res["overall_probability"],
            quality_score=res["quality_score"],
            total_windows=res["total_windows"],
            normal_windows=res["normal_windows"],
            seizure_windows=res["seizure_windows"],
            uncertain_windows=res["uncertain_windows"],
            preprocessing_config=res["preprocessing"],
            summary_text=res["summary_text"],
            segments=res["segments"],
            created_by="demo",
            db_path=self.db_path,
        )
        self.assertGreater(analysis_id, 0)
        self.assertGreaterEqual(len(list_analysis_records(db_path=self.db_path)), 1)

    def test_sample_eeg_csv_and_cached_eval(self) -> None:
        sample_path = Path("test_data/sample_eeg.csv")
        parsed, err = parse_eeg_file("sample_eeg.csv", sample_path.read_bytes())
        self.assertIsNone(err)
        matrix, _, _ = prepare_signal_matrix(parsed["dataframe"], parsed["eeg_channels"])
        res = run_eeg_analysis(matrix, parsed["inferred_sfreq"])
        # 10 rows is < 1 second, so quality check must safely fall back to UNCERTAIN
        self.assertEqual(res["overall_status"], CATEGORY_UNCERTAIN)

        cached = load_cached_evaluation_report()
        self.assertIsNotNone(cached)
        self.assertAlmostEqual(cached["roc_auc"], 0.7979, places=4)

    def test_alert_deduplication_and_event_metadata_persist(self) -> None:
        from backend.database import create_alert, list_alerts

        args = {
            "patient_id": None,
            "segment_label": "LIVE-chb01-3",
            "category": CATEGORY_SEIZURE,
            "severity": "High",
            "message": "Simulated event confirmed by EEG windows.",
            "notification_channel": "Local Demo Log",
            "notification_status": "Local Demonstration Mode — no message sent",
            "probability": 0.72,
            "quality_score": 0.96,
            "event_details": '{"patient_id":"chb01","simulated_data":true}',
            "source_key": "test-run-unique-event",
        }
        first_id = create_alert(**args, db_path=self.db_path)
        duplicate_id = create_alert(**args, db_path=self.db_path)
        self.assertEqual(first_id, duplicate_id)
        stored = list_alerts(db_path=self.db_path)
        self.assertEqual(len([row for row in stored if row["source_key"] == args["source_key"]]), 1)
        self.assertEqual(stored[0]["probability"], 0.72)
        self.assertIn("simulated_data", stored[0]["event_details"])

    def test_fastapi_endpoints(self) -> None:
        async def _check_api() -> None:
            transport = httpx2.ASGITransport(app=fastapi_app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                self.assertEqual((await client.get("/health")).status_code, 200)
                self.assertEqual((await client.get("/model-status")).status_code, 200)
                self.assertEqual((await client.get("/api/patients")).status_code, 200)
                self.assertEqual((await client.get("/api/capabilities")).status_code, 200)
                self.assertEqual((await client.get("/api/evaluation")).status_code, 200)
                self.assertEqual((await client.get("/api/settings")).status_code, 200)

                home_resp = await client.get("/")
                self.assertEqual(home_resp.status_code, 200)
                self.assertIn("NeuroMitra", home_resp.text)
                self.assertIn("White &amp; Green Glass", home_resp.text)

                js_resp = await client.get("/stitch-assets/app.js")
                self.assertEqual(js_resp.status_code, 200)

                login_resp = await client.post("/api/auth/login", json={"username": "demo", "password": "neuromitra2026"})
                self.assertEqual(login_resp.status_code, 200)

                t = np.arange(1024) / 256.0
                csv_bytes = (
                    pd.DataFrame({"time": t, "EEG": 15.0 * np.sin(2 * np.pi * 10.0 * t)})
                    .to_csv(index=False)
                    .encode("utf-8")
                )
                resp = await client.post(
                    "/api/analyze",
                    files={"file": ("test.csv", csv_bytes, "text/csv")},
                    data={"sampling_rate": "256"},
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                self.assertIn("overall_status", body)
                self.assertIn("segments", body)

        asyncio.run(_check_api())

    def test_streamlit_apptest_login_and_all_pages(self) -> None:
        from components import (
            confusion_matrix,
            eeg_trace,
            empty_state,
            event_log,
            metric_tile,
            notification_card,
            page_header,
            prob_chart,
            quality_meter,
            skeleton_loader,
            status_badge,
            timeline_strip,
        )
        import mock_data

        self.assertGreaterEqual(len(mock_data.get_patients_catalog()), 4)
        self.assertGreater(len(mock_data.get_live_windows("chb01", "chb01_03.edf")), 10)
        self.assertEqual(len(mock_data.get_rf_feature_importance()), 15)
        self.assertEqual(len(mock_data.get_uncertain_segments()), 4)
        self.assertTrue(all(callable(fn) for fn in (
            status_badge, metric_tile, eeg_trace, timeline_strip, prob_chart,
            confusion_matrix, notification_card, event_log, quality_meter,
            page_header, empty_state, skeleton_loader,
        )))

        app_file = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_file, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Initial Overview load exception: {at.exception}")
        self.assertNotIn("nav_page", at.session_state)
        at.text_input(key="login_username_input").set_value("demo")
        at.text_input(key="login_password_input").set_value("neuromitra2026")
        at.button(key="login_submit").click().run()
        self.assertFalse(at.exception, f"Sign in failed: {at.exception}")
        self.assertTrue(at.session_state["is_authenticated"])

        # Test patient selector, model selector, and theme toggle
        at.selectbox(key="sidebar_patient_selector").set_value("chb02").run()
        self.assertFalse(at.exception)
        at.toggle(key="sidebar_theme_toggle").set_value(False).run()
        self.assertFalse(at.exception)
        at.toggle(key="sidebar_theme_toggle").set_value(True).run()
        self.assertFalse(at.exception)

        # Visit all 9 navigation pages
        pages = [
            "Overview",
            "Live EEG Monitor",
            "2 Hours Before Detection",
            "Performance & Evaluation",
            "Model Insights",
            "Signal Quality Review",
            "Alerts & Caregiver",
            "Data & Pipeline",
            "Settings & About",
        ]
        for page_name in pages:
            at.radio(key="nav_page").set_value(page_name).run()
            self.assertFalse(at.exception, f"Exception on page '{page_name}': {at.exception}")

        # Exercise 2h simulation scrub & alert transition
        at.radio(key="nav_page").set_value("2 Hours Before Detection").run()
        at.slider(key="sim2h_scrub_slider").set_value(118).run()
        self.assertFalse(at.exception)

        # Exercise Signal Quality Review action
        at.radio(key="nav_page").set_value("Signal Quality Review").run()
        at.button(key="rev_normal").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["uncertain_reviews"]["SEG-U01"], "Marked Normal")


if __name__ == "__main__":
    unittest.main()
