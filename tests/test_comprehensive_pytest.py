"""Comprehensive pytest verification suite for NeuroMitra."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import py_compile
import tempfile
from pathlib import Path

import httpx2
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend.database import init_db
from backend.main import app as fastapi_app
from backend.signal_quality import assess_signal_quality
from ml.eeg_processor import (
    CATEGORY_NORMAL,
    CATEGORY_SEIZURE,
    CATEGORY_UNCERTAIN,
    FEATURE_NAMES,
    extract_features,
    get_model_info,
    load_cached_evaluation_report,
    parse_eeg_file,
    prepare_signal_matrix,
    preprocess_eeg_signal,
    run_eeg_analysis,
)
import mock_data

ROOT = Path(__file__).resolve().parent.parent


def test_python_syntax_all_source_files() -> None:
    targets = [ROOT / "app.py", ROOT / "mock_data.py"]
    for folder in ("components", "backend", "ml"):
        targets.extend((ROOT / folder).glob("*.py"))
    for py_file in targets:
        py_compile.compile(str(py_file), doraise=True)


def test_required_dependencies_importable() -> None:
    for mod in (
        "streamlit",
        "plotly",
        "pandas",
        "numpy",
        "scipy",
        "sklearn",
        "mne",
        "joblib",
        "fastapi",
        "uvicorn",
        "requests",
        "dotenv",
    ):
        assert importlib.import_module(mod) is not None


def test_csv_validation_and_error_handling() -> None:
    assert parse_eeg_file("", b"a,b\n1,2")[0] is None
    assert parse_eeg_file("empty.csv", b"")[0] is None
    assert parse_eeg_file("bin.csv", b"\x00\x01\x02")[0] is None
    assert parse_eeg_file("bad.txt", b"1,2,3")[0] is None
    assert parse_eeg_file("nonnum.csv", b"label\nfoo\nbar")[0] is None


def test_preprocessing_bandpass_notch_windowing_and_features() -> None:
    sfreq = 256.0
    duration = 10.0  # 10s -> 4s window with 2s step (50% overlap) = 4 windows
    n = int(sfreq * duration)
    t = np.arange(n) / sfreq
    # Mix 10 Hz EEG + 50 Hz line noise + DC offset
    sig = 50.0 + 20.0 * np.sin(2 * np.pi * 10.0 * t) + 15.0 * np.sin(2 * np.pi * 50.0 * t)
    df = pd.DataFrame({"time": t, "Fp1-F7": sig, "F7-T7": sig * 0.8})
    df.loc[5, "Fp1-F7"] = np.nan

    parsed, err = parse_eeg_file("synthetic.csv", df.to_csv(index=False).encode("utf-8"))
    assert err is None and parsed is not None
    assert parsed["total_missing"] == 1
    assert abs(parsed["inferred_sfreq"] - 256.0) < 1.0

    matrix, used_ch, missing_cnt = prepare_signal_matrix(parsed["dataframe"], ["Fp1-F7", "F7-T7"], missing_strategy="linear")
    assert matrix.shape == (2, n)
    assert missing_cnt == 1

    filtered, meta = preprocess_eeg_signal(matrix, sfreq, bandpass=(0.5, 40.0), notch_freq=50.0)
    assert filtered.shape == (2, n)
    assert any("bandpass" in s.lower() for s in meta["steps"])
    assert any("notch" in s.lower() for s in meta["steps"])
    assert abs(float(np.mean(filtered))) < 1.0  # DC removed

    feats = extract_features(filtered[:, : int(4 * sfreq)], sfreq)
    assert len(feats) == len(FEATURE_NAMES) == 21
    assert all(np.isfinite(feats))

    res = run_eeg_analysis(matrix, sfreq, window_seconds=4, step_seconds=2)
    assert res["total_windows"] == 4
    assert res["model_available"] is False  # No seizure_model.pkl -> Demonstration Mode
    assert res["model_mode"] == "demonstration"
    assert res["overall_status"] in (CATEGORY_NORMAL, CATEGORY_SEIZURE, CATEGORY_UNCERTAIN)


def test_signal_quality_artefact_categories() -> None:
    sfreq = 256.0
    t = np.arange(int(sfreq * 4)) / sfreq
    clean = 20.0 * np.sin(2 * np.pi * 10.0 * t)
    assert assess_signal_quality(clean, sfreq)["is_valid"] is True

    flat = np.zeros_like(t)
    q_flat = assess_signal_quality(flat, sfreq)
    assert q_flat["quality"] == "UNCERTAIN"
    assert any("Flat" in i for i in q_flat["issues"])

    clipped = np.clip(90.0 * np.sin(2 * np.pi * 2.0 * t), -40.0, 40.0)
    q_clip = assess_signal_quality(clipped, sfreq)
    assert q_clip["quality"] == "UNCERTAIN"

    hf_noise = 5.0 * np.sin(2 * np.pi * 10.0 * t) + 50.0 * np.sin(2 * np.pi * 55.0 * t)
    q_hf = assess_signal_quality(hf_noise, sfreq)
    assert q_hf["quality"] == "UNCERTAIN"


def test_consecutive_window_rule_and_threshold_logic() -> None:
    windows = [
        {"cnn_prob": 0.40, "quality_score": 0.95},
        {"cnn_prob": 0.70, "quality_score": 0.95},
        {"cnn_prob": 0.75, "quality_score": 0.95},
        {"cnn_prob": 0.80, "quality_score": 0.95},
        {"cnn_prob": 0.85, "quality_score": 0.40},  # Low quality gated!
    ]
    assert mock_data.evaluate_consecutive_alert(windows, 1, "cnn_prob", 0.65, 1) == (True, 1)
    assert mock_data.evaluate_consecutive_alert(windows, 1, "cnn_prob", 0.65, 2) == (False, 1)
    assert mock_data.evaluate_consecutive_alert(windows, 3, "cnn_prob", 0.65, 3) == (True, 3)
    assert mock_data.evaluate_consecutive_alert(windows, 3, "cnn_prob", 0.65, 4) == (False, 3)
    assert mock_data.evaluate_consecutive_alert(windows, 3, "cnn_prob", 0.78, 3) == (False, 1)
    assert mock_data.evaluate_consecutive_alert(windows, 4, "cnn_prob", 0.65, 1) == (False, 0)


def test_evaluation_calculations_and_exports() -> None:
    report = load_cached_evaluation_report()
    assert report is not None
    assert report["patients"] == 18
    assert report["windows"] == 142573
    assert abs(report["roc_auc"] - 0.7979) < 1e-4

    # Cross-check precision & recall against confusion matrix numbers
    for row in report["thresholds"]:
        calc_prec = row["tp"] / (row["tp"] + row["fp"])
        calc_rec = row["tp"] / (row["tp"] + row["fn"])
        assert abs(calc_prec - row["precision"]) <= 0.011
        assert abs(calc_rec - row["recall"]) <= 0.011

    eval_data = mock_data.get_lopo_evaluations()
    csv_text = pd.DataFrame(eval_data["demo_lopo_rows"]).to_csv(index=False)
    assert "sensitivity" in csv_text and "chb01" in csv_text
    json_text = json.dumps(eval_data)
    assert "cached_real_eval" in json_text


def test_streamlit_all_nine_pages_and_interactions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEUROMITRA_DB_PATH", str(tmp_path / "streamlit_flow.db"))
    monkeypatch.setenv("NEUROMITRA_DEMO_MODE", "true")
    app_file = str(ROOT / "app.py")
    at = AppTest.from_file(app_file, default_timeout=30)
    at.run()
    assert not at.exception
    assert "nav_page" not in at.session_state
    at.text_input(key="login_username_input").set_value("demo")
    at.text_input(key="login_password_input").set_value("neuromitra2026")
    at.button(key="login_submit").click().run()
    assert not at.exception
    assert at.session_state["is_authenticated"]
    assert at.session_state["auth_user_profile"]["role"] == "Admin"

    # 1. Overview: Quick Action opens the EEG-driven live simulation.
    at.button(key="qa_start_sim").click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Live EEG Monitor"

    # Live EEG is analyzed from its generated signal; a k=1 run creates a persisted alert.
    at.selectbox(key="live_sim_scenario").set_value("Seizure-like").run()
    at.slider(key="setting_threshold").set_value(0.65).run()
    at.slider(key="setting_k_rule").set_value(1).run()
    at.button(key="live_start_btn").click().run()
    assert not at.exception
    assert at.session_state["live_windows"][-1]["probability"] >= 0.65
    assert at.session_state["live_latest_alert_id"] > 0

    at.button(key="live_view_event").click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Alerts & Caregiver"
    assert at.session_state["selected_alert_event"] == at.session_state["live_latest_alert_id"]

    # 2. 2h Simulation: test threshold, k-rule, start/pause/reset/scrub/loading, <2h, empty, error
    at.radio(key="nav_page").set_value("2 Hours Before Detection").run()
    at.slider(key="sim2h_thr").set_value(0.65).run()
    at.slider(key="sim2h_k").set_value(3).run()
    at.button(key="sim2h_start_btn").click().run()
    assert at.session_state["sim2h_state"] in ("Playing", "Alert fired", "Finished")
    at.button(key="sim2h_pause_btn").click().run()
    assert at.session_state["sim2h_state"] == "Paused"
    at.button(key="sim2h_reset_btn").click().run()
    assert at.session_state["sim2h_state"] == "Idle"
    at.button(key="sim2h_scrub_btn").click().run()
    assert not at.exception
    assert at.session_state["sim2h_state"] in ("Playing", "Alert fired", "Finished")
    at.button(key="sim2h_loading_btn").click().run()
    assert at.session_state["sim2h_state"] == "Loading"

    at.selectbox(key="sim2h_scenario").set_value("Short Recording (< 2h available — 42 min)").run()
    assert not at.exception
    at.selectbox(key="sim2h_scenario").set_value("Empty Recording (0 windows)").run()
    assert not at.exception
    assert at.session_state["sim2h_state"] == "Empty recording"
    at.selectbox(key="sim2h_scenario").set_value("Missing File (Error state)").run()
    assert not at.exception
    assert at.session_state["sim2h_state"] == "Error"

    # 3. Live EEG Monitor
    at.radio(key="nav_page").set_value("Live EEG Monitor").run()
    assert not at.exception
    at.slider(key="live_scrub_slider").set_value(90).run()
    assert not at.exception

    # 4. Performance & Evaluation
    at.radio(key="nav_page").set_value("Performance & Evaluation").run()
    assert not at.exception

    # 5. Model Insights
    at.radio(key="nav_page").set_value("Model Insights").run()
    assert not at.exception

    # 6. Signal Quality Review: Mark Normal, Mark Seizure, Skip
    at.radio(key="nav_page").set_value("Signal Quality Review").run()
    assert not at.exception
    at.button(key="rev_normal").click().run()
    assert at.session_state["uncertain_reviews"]["SEG-U01"] == "Marked Normal"
    at.button(key="rev_skip").click().run()
    assert not at.exception

    # 7. Alerts & Caregiver: Desktop + Mobile view + Acknowledge
    at.radio(key="nav_page").set_value("Alerts & Caregiver").run()
    assert not at.exception
    at.button(key="alerts_ack_active").click().run()
    assert not at.exception
    at.segmented_control(key="caregiver_view_mode").set_value("Mobile Caregiver View (390px)").run()
    assert not at.exception

    # 8. Data & Pipeline: search & filter
    at.radio(key="nav_page").set_value("Data & Pipeline").run()
    assert not at.exception
    at.text_input(key="dp_search").set_value("chb01").run()
    assert not at.exception

    # 9. Settings & About: Theme toggle & persistence
    at.radio(key="nav_page").set_value("Settings & About").run()
    assert not at.exception
    at.toggle(key="sidebar_theme_toggle").set_value(False).run()
    assert at.session_state["nm_theme"] == "light"
    at.toggle(key="sidebar_theme_toggle").set_value(True).run()
    assert at.session_state["nm_theme"] == "dark"

    at.button(key="logout_btn").click().run()
    assert not at.exception
    assert "is_authenticated" not in at.session_state
    assert "nav_page" not in at.session_state


def test_fastapi_and_stitch_ui_routes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["NEUROMITRA_DB_PATH"] = str(Path(tmp) / "pytest_api.db")
        init_db()

        async def _check() -> None:
            transport = httpx2.ASGITransport(app=fastapi_app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                assert (await client.get("/health")).status_code == 200
                assert (await client.get("/")).status_code == 200
                assert (await client.get("/stitch-assets/app.js")).status_code == 200
                assert (await client.get("/model-status")).json()["model_available"] == get_model_info()["model_available"]

        try:
            asyncio.run(_check())
        finally:
            os.environ.pop("NEUROMITRA_DB_PATH", None)
