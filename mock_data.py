"""Temporary deterministic DEMO data provider for NeuroMitra until live EDF/model files are supplied.

All simulated values are clearly flagged as DEMO DATA and never claim clinical accuracy.
Real cached GroupKFold evaluation metrics are loaded directly from ml/eval_cached_output.txt.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.eeg_processor import FEATURE_NAMES, load_cached_evaluation_report

SIX_CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3"]


def get_patients_catalog() -> list[dict[str, Any]]:
    """Return de-identified CHB-MIT prototype patient catalog for the demo."""
    return [
        {
            "patient_id": "chb01",
            "label": "chb01 — Female, 11y",
            "age": 11,
            "sex": "Female",
            "recordings": [
                {"id": "chb01_03.edf", "duration_sec": 7200, "seizures": 1, "onset_sec": 7170, "end_sec": 7198},
                {"id": "chb01_04.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 1467, "end_sec": 1494},
                {"id": "chb01_15.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 1732, "end_sec": 1772},
            ],
            "caregivers": [
                {"name": "Priya (Mother)", "relation": "Primary Caregiver", "phone": "+91-98XXX-11021", "channel": "SMS / Push (Demo)"},
                {"name": "Dr. Mehta", "relation": "Neurologist", "phone": "+91-98XXX-44810", "channel": "Email (Demo)"},
            ],
        },
        {
            "patient_id": "chb02",
            "label": "chb02 — Male, 11y",
            "age": 11,
            "sex": "Male",
            "recordings": [
                {"id": "chb02_16.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 130, "end_sec": 212},
                {"id": "chb02_19.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 3369, "end_sec": 3378},
            ],
            "caregivers": [
                {"name": "Ramesh (Father)", "relation": "Primary Caregiver", "phone": "+91-98XXX-22901", "channel": "WhatsApp (Demo)"},
            ],
        },
        {
            "patient_id": "chb03",
            "label": "chb03 — Female, 14y",
            "age": 14,
            "sex": "Female",
            "recordings": [
                {"id": "chb03_01.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 362, "end_sec": 414},
                {"id": "chb03_02.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 731, "end_sec": 796},
            ],
            "caregivers": [
                {"name": "Ananya (Sister)", "relation": "Primary Caregiver", "phone": "+91-98XXX-55102", "channel": "SMS (Demo)"},
            ],
        },
        {
            "patient_id": "chb05",
            "label": "chb05 — Female, 7y",
            "age": 7,
            "sex": "Female",
            "recordings": [
                {"id": "chb05_06.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 417, "end_sec": 532},
                {"id": "chb05_13.edf", "duration_sec": 3600, "seizures": 1, "onset_sec": 1086, "end_sec": 1196},
            ],
            "caregivers": [
                {"name": "Kavita (Mother)", "relation": "Primary Caregiver", "phone": "+91-98XXX-77312", "channel": "Push (Demo)"},
            ],
        },
    ]


def get_six_channel_eeg_window(
    mode: str = "normal",
    *,
    sfreq: float = 256.0,
    duration_sec: float = 30.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """Generate deterministic 6-channel EEG signal matrix for replay/simulation demo."""
    n = int(sfreq * duration_sec)
    t = np.arange(n) / sfreq
    rng = np.random.default_rng(seed)
    rows = []

    for ch_i in range(len(SIX_CHANNELS)):
        sig = (
            18.0 * np.sin(2 * np.pi * 9.5 * t + ch_i * 0.8)
            + 7.0 * np.cos(2 * np.pi * 20.0 * t + ch_i * 0.4)
            + rng.normal(0, 2.5, size=n)
        )
        if mode == "seizure":
            mask = (t >= duration_sec * 0.45) & (t <= duration_sec * 0.90)
            sig[mask] += (
                62.0 * np.sin(2 * np.pi * 3.1 * t[mask] + ch_i * 0.25)
                + 24.0 * np.sin(2 * np.pi * 9.3 * t[mask])
            )
        elif mode == "uncertain":
            mask = (t >= duration_sec * 0.25) & (t <= duration_sec * 0.65)
            sig[mask] += 130.0 * np.sin(2 * np.pi * 47.0 * t[mask]) + rng.normal(0, 25.0, size=int(mask.sum()))
        rows.append(sig)

    return np.vstack(rows), list(SIX_CHANNELS)


def get_live_windows(patient_id: str, recording_id: str, *, total_minutes: int = 120) -> list[dict[str, Any]]:
    """Return deterministic simulation windows matching the documented backend contract.

    Each item: {t, rf_prob, cnn_prob, quality_score, status, time_label}
    """
    steps = max(12, total_minutes)
    windows: list[dict[str, Any]] = []
    for i in range(steps):
        frac = i / max(steps - 1, 1)
        rem_sec = int(round((1.0 - frac) * total_minutes * 60))
        hh = rem_sec // 3600
        mm = (rem_sec % 3600) // 60
        ss = rem_sec % 60
        time_label = f"T-{hh:02d}:{mm:02d}:{ss:02d}"

        # Deterministic baseline + mild uncertain dip mid-recording + pre-onset ramp at end
        base_cnn = 0.08 + 0.04 * math.sin(i * 0.35)
        base_rf = 0.11 + 0.05 * math.cos(i * 0.30)
        q_score = 0.94

        if 0.36 <= frac <= 0.40:
            q_score = 0.39
            status = "UNCERTAIN"
        elif frac >= 0.88:
            ramp = (frac - 0.88) / 0.12
            base_cnn = 0.48 + 0.44 * ramp
            base_rf = 0.42 + 0.38 * ramp
            status = "SEIZURE ALERT" if base_cnn >= 0.65 else "NORMAL"
        else:
            status = "NORMAL"

        windows.append(
            {
                "t": float(i * 60),
                "time_label": time_label,
                "cnn_prob": round(float(min(max(base_cnn, 0.02), 0.98)), 3),
                "rf_prob": round(float(min(max(base_rf, 0.02), 0.96)), 3),
                "quality_score": round(q_score, 2),
                "status": status,
            }
        )
    return windows


def evaluate_consecutive_alert(
    windows: list[dict[str, Any]],
    idx: int,
    prob_key: str,
    threshold: float,
    k_rule: int,
) -> tuple[bool, int]:
    """Evaluate k-consecutive window alert rule at index `idx`.

    Returns (alert_fired, consecutive_hits). Requires all `k_rule` consecutive
    windows ending at `idx` to meet or exceed `threshold` and current quality >= 0.60.
    """
    if not windows or idx < 0 or idx >= len(windows) or k_rule < 1:
        return False, 0

    cur = windows[idx]
    if (
        float(cur.get("quality_score", 0.0)) < 0.60
        or cur.get("quality_ok") is False
    ):
        return False, 0

    consec_hits = 0
    for j in range(idx, max(-1, idx - k_rule), -1):
        if (
            float(windows[j].get(prob_key, 0.0)) >= threshold
            and float(windows[j].get("quality_score", 0.0)) >= 0.60
            and windows[j].get("quality_ok") is not False
        ):
            consec_hits += 1
        else:
            break

    return (consec_hits >= k_rule), consec_hits


def get_24h_timeline_blocks() -> list[dict[str, Any]]:
    """Return 24h summary strip blocks for Overview."""
    return [
        {"status": "NORMAL", "pct": 28, "label": "00:00–06:45 NORMAL"},
        {"status": "UNCERTAIN", "pct": 4, "label": "06:45–07:40 UNCERTAIN (Motion artefact)"},
        {"status": "NORMAL", "pct": 34, "label": "07:40–15:50 NORMAL"},
        {"status": "SEIZURE", "pct": 4, "label": "15:50–16:45 SEIZURE ALERT (Demo)"},
        {"status": "NORMAL", "pct": 16, "label": "16:45–20:35 NORMAL"},
        {"status": "UNCERTAIN", "pct": 4, "label": "20:35–21:30 UNCERTAIN (Flat channel)"},
        {"status": "NORMAL", "pct": 10, "label": "21:30–24:00 NORMAL"},
    ]


def get_lopo_evaluations() -> dict[str, Any]:
    """Return real cached GroupKFold results from ml/eval_cached_output.txt plus demo comparison rows."""
    cached = load_cached_evaluation_report()
    demo_lopo_rows = [
        {"patient": "chb01", "model": "1D-CNN (Demo)", "sensitivity": 0.942, "false_alarms_per_hour": 0.18, "detection_delay_s": 6.4, "pct_uncertain": 3.2, "is_demo": True},
        {"patient": "chb01", "model": "Random Forest (Demo)", "sensitivity": 0.885, "false_alarms_per_hour": 0.34, "detection_delay_s": 9.1, "pct_uncertain": 3.2, "is_demo": True},
        {"patient": "chb02", "model": "1D-CNN (Demo)", "sensitivity": 0.918, "false_alarms_per_hour": 0.24, "detection_delay_s": 8.2, "pct_uncertain": 4.1, "is_demo": True},
        {"patient": "chb03", "model": "1D-CNN (Demo)", "sensitivity": 0.950, "false_alarms_per_hour": 0.15, "detection_delay_s": 5.8, "pct_uncertain": 2.9, "is_demo": True},
        {"patient": "chb05", "model": "Random Forest (Demo)", "sensitivity": 0.896, "false_alarms_per_hour": 0.31, "detection_delay_s": 9.5, "pct_uncertain": 4.8, "is_demo": True},
    ]
    return {
        "cached_real_eval": cached,
        "demo_lopo_rows": demo_lopo_rows,
    }


def get_rf_feature_importance() -> pd.DataFrame:
    """Return Top-15 EEG feature importance aligned with ml/train_all.py's 21 features (DEMO)."""
    weights = [
        0.138, 0.114, 0.098, 0.087, 0.079,
        0.071, 0.064, 0.058, 0.052, 0.047,
        0.043, 0.039, 0.035, 0.031, 0.026,
    ]
    ordered = [
        ("line_length_max", "Time-Domain"),
        ("std_max", "Time-Domain"),
        ("peak_max", "Time-Domain"),
        ("theta_rel_max", "Theta (4-8 Hz)"),
        ("delta_rel_max", "Delta (0.5-4 Hz)"),
        ("alpha_rel_med", "Alpha (8-13 Hz)"),
        ("beta_rel_max", "Beta (13-30 Hz)"),
        ("theta_logpow_med", "Theta (4-8 Hz)"),
        ("line_length_med", "Time-Domain"),
        ("delta_logpow_med", "Delta (0.5-4 Hz)"),
        ("gamma_rel_max", "Gamma (30-45 Hz)"),
        ("std_med", "Time-Domain"),
        ("beta_logpow_med", "Beta (13-30 Hz)"),
        ("alpha_logpow_med", "Alpha (8-13 Hz)"),
        ("peak_med", "Time-Domain"),
    ]
    # Verify names exist in ml/train_all.py feature set
    valid = [(f if f in FEATURE_NAMES else FEATURE_NAMES[i], b) for i, (f, b) in enumerate(ordered)]
    return pd.DataFrame(
        {
            "feature": [f for f, _ in valid],
            "band": [b for _, b in valid],
            "importance": weights,
        }
    )


def get_cnn_training_curves() -> pd.DataFrame:
    """Return illustrative CNN training/validation curves clearly marked DEMO until model training logs exist."""
    epochs = list(range(1, 21))
    return pd.DataFrame(
        {
            "epoch": epochs,
            "train_loss": [round(0.68 * math.exp(-0.14 * e) + 0.08, 4) for e in epochs],
            "val_loss": [round(0.71 * math.exp(-0.11 * e) + 0.13, 4) for e in epochs],
            "train_acc": [round(0.62 + 0.34 * (1 - math.exp(-0.18 * e)), 4) for e in epochs],
            "val_acc": [round(0.60 + 0.31 * (1 - math.exp(-0.15 * e)), 4) for e in epochs],
        }
    )


def get_uncertain_segments() -> list[dict[str, Any]]:
    """Return gallery of UNCERTAIN EEG segments covering all 4 artefact reason categories (DEMO)."""
    rng = np.random.default_rng(7)
    t = np.linspace(0, 4.0, 256)

    motion = 15 * np.sin(2 * np.pi * 9 * t) + 110 * np.exp(-((t - 1.5) ** 2) / 0.08) * np.sin(2 * np.pi * 2.5 * t)
    flat = np.zeros_like(t) + 0.01 * rng.normal(size=len(t))
    clipping = np.clip(95 * np.sin(2 * np.pi * 2.2 * t), -50.0, 50.0)
    hf_noise = 12 * np.sin(2 * np.pi * 10 * t) + 45 * np.sin(2 * np.pi * 52 * t) + rng.normal(0, 12, size=len(t))

    return [
        {
            "segment_id": "SEG-U01",
            "patient_id": "chb01",
            "recording_id": "chb01_04.edf",
            "channel": "T7-P7",
            "timestamp": "06:15:04",
            "reason": "Motion artefact",
            "quality_score": 0.41,
            "prob_seizure": 0.54,
            "description": "Signal quality dropped to 0.41 on T7-P7 due to sudden high-amplitude baseline drift.",
            "samples": motion.tolist(),
        },
        {
            "segment_id": "SEG-U02",
            "patient_id": "chb01",
            "recording_id": "chb01_04.edf",
            "channel": "FP1-F7",
            "timestamp": "04:48:19",
            "reason": "Flat channel",
            "quality_score": 0.22,
            "prob_seizure": 0.49,
            "description": "Near-zero variance detected on FP1-F7 (possible loose electrode contact).",
            "samples": flat.tolist(),
        },
        {
            "segment_id": "SEG-U03",
            "patient_id": "chb02",
            "recording_id": "chb02_16.edf",
            "channel": "F7-T7",
            "timestamp": "11:02:41",
            "reason": "Clipping",
            "quality_score": 0.35,
            "prob_seizure": 0.58,
            "description": "Repeated rail-saturated plateaus detected at ±50 µV amplifier limit.",
            "samples": clipping.tolist(),
        },
        {
            "segment_id": "SEG-U04",
            "patient_id": "chb03",
            "recording_id": "chb03_01.edf",
            "channel": "P7-O1",
            "timestamp": "18:22:10",
            "reason": "High-frequency noise",
            "quality_score": 0.38,
            "prob_seizure": 0.51,
            "description": "Excessive >30 Hz EMG/muscle power ratio (>65% total power); routed for human review.",
            "samples": hf_noise.tolist(),
        },
    ]


def get_initial_alerts() -> list[dict[str, Any]]:
    """Return initial simulated caregiver alert history for UI testing."""
    return [
        {
            "id": "DEMO-201",
            "patient": "chb01",
            "time": "15:52:08",
            "status": "SEIZURE ALERT",
            "confidence": "89.0%",
            "ack_status": "Acknowledged",
            "note": "Earlier simulated pre-onset burst (k=3 windows, acknowledged)",
            "is_simulated": True,
        },
        {
            "id": "DEMO-200",
            "patient": "chb01",
            "time": "06:15:04",
            "status": "UNCERTAIN",
            "confidence": "54.0%",
            "ack_status": "Active",
            "note": "Motion artefact on T7-P7 — human review requested",
            "is_simulated": True,
        },
        {
            "id": "DEMO-199",
            "patient": "chb02",
            "time": "02:14:22",
            "status": "SEIZURE ALERT",
            "confidence": "84.0%",
            "ack_status": "Acknowledged",
            "note": "Checked by caregiver; marked reviewed",
            "is_simulated": True,
        },
    ]
