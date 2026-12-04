"""Deterministic demo data for NeuroMitra Streamlit frontend.

Used ONLY when the FastAPI backend is unavailable or unconfigured.
All demo datasets are visibly labeled as DEMO DATA in the UI.
"""

from __future__ import annotations

import math
from typing import Any

DEMO_CHANNELS: list[str] = ["Fp1-F7", "F7-T7", "T7-P7", "P7-O1"]


def generate_demo_signal(
    preset_key: str,
    sampling_rate: int = 256,
    duration_sec: float = 10.0,
) -> dict[str, Any]:
    """Generate deterministic multi-channel demo EEG samples in microvolts (uV)."""
    total_samples = int(sampling_rate * duration_sec)
    channels: list[dict[str, Any]] = []

    for ch_index, name in enumerate(DEMO_CHANNELS):
        samples: list[float] = []
        for i in range(total_samples):
            t = i / sampling_rate
            # Baseline resting alpha (9.5 Hz) + beta (21 Hz) rhythm
            uv = (
                math.sin(t * 2.0 * math.pi * 9.5 + ch_index * 1.4) * 18.0
                + math.cos(t * 2.0 * math.pi * 21.0 + ch_index * 0.7) * 7.0
            )
            if preset_key == "seizure" and 2.8 <= t <= 7.6:
                # Rhythmic ~3 Hz spike-and-wave ictal burst
                uv += (
                    math.sin(t * 2.0 * math.pi * 3.0 + ch_index * 0.4) * 58.0
                    + math.sin(t * 2.0 * math.pi * 9.0 + ch_index * 0.2) * 22.0
                )
            elif preset_key == "uncertain" and 1.8 <= t <= 7.4:
                # High-frequency EMG / motion artefact burst
                uv += (
                    math.sin(t * 97.0 + ch_index * 3.1)
                    + math.cos(t * 143.0 + i * 0.15)
                ) * 46.0
            samples.append(round(uv, 3))
        channels.append({"name": name, "samples": samples})

    highlight_windows: list[dict[str, Any]] = []
    if preset_key == "seizure":
        highlight_windows = [
            {"startSec": 2.8, "endSec": 7.6, "type": "seizure", "label": "Ictal Burst"}
        ]
    elif preset_key == "uncertain":
        highlight_windows = [
            {"startSec": 1.8, "endSec": 7.4, "type": "uncertain", "label": "Motion Artefact"}
        ]

    return {
        "samplingRate": sampling_rate,
        "durationSec": duration_sec,
        "highlightWindows": highlight_windows,
        "channels": channels,
    }


DEMO_MODELS: dict[str, dict[str, Any]] = {
    "cnn": {
        "id": "cnn",
        "label": "Compact CNN",
        "sensitivity": 96.4,
        "sens_sub": "+4.6% vs Random Forest",
        "pass_rate": 95.8,
        "far_value": 0.3,
        "far_sub": "0.3 false alarms / hr",
        "delay_sec": 1.8,
        "delay_pill": "↗ 1.6s faster",
        "uncertain_rate": 4.2,
        "tag": "Holdout test",
    },
    "rf": {
        "id": "rf",
        "label": "Random Forest",
        "sensitivity": 91.8,
        "sens_sub": "Interpretable baseline",
        "pass_rate": 95.8,
        "far_value": 0.8,
        "far_sub": "0.8 false alarms / hr",
        "delay_sec": 3.4,
        "delay_pill": "Baseline",
        "uncertain_rate": 4.2,
        "tag": "Holdout test",
    },
}


DEMO_SEGMENTS: dict[str, dict[str, Any]] = {
    "normal": {
        "id": "demo-normal",
        "short_label": "Normal",
        "name": "Segment #01 · Baseline",
        "classification": "NORMAL",
        "desc": "No seizure pattern detected. Clean interictal resting alpha/beta rhythm.",
        "confidence_by_model": {"rf": 92.1, "cnn": 97.8},
        "gate_label": "96.5% Pass",
        "window_label": "00:00–00:10s",
        "primary_action": "Test Caregiver Alert",
        "signal": generate_demo_signal("normal"),
    },
    "seizure": {
        "id": "demo-seizure",
        "short_label": "Seizure",
        "name": "Segment #02 · Ictal Onset",
        "classification": "SEIZURE ALERT",
        "desc": "Rhythmic 3 Hz spike-wave burst detected across Fp1-F7 and T7-P7.",
        "confidence_by_model": {"rf": 89.2, "cnn": 96.4},
        "gate_label": "93.0% Pass",
        "window_label": "00:10–00:20s",
        "primary_action": "Notify Caregiver",
        "signal": generate_demo_signal("seizure"),
    },
    "uncertain": {
        "id": "demo-uncertain",
        "short_label": "Uncertain",
        "name": "Segment #03 · Artefact",
        "classification": "UNCERTAIN",
        "desc": "Poor or noisy signal detected. Prediction gated; human review requested.",
        "confidence_by_model": {"rf": 41.0, "cnn": 44.5},
        "gate_label": "38.0% Low",
        "window_label": "00:20–00:30s",
        "primary_action": "Request Human Review",
        "signal": generate_demo_signal("uncertain"),
    },
}


DEMO_INITIAL_ALERTS: list[dict[str, Any]] = [
    {
        "id": "demo-alert-1",
        "backend_id": None,
        "timestamp": "07:01:12",
        "segment_name": "Segment #02 · Ictal Onset",
        "source": "Demo Preset",
        "model_label": "Compact CNN",
        "confidence": "96.4%",
        "classification": "SEIZURE ALERT",
        "dispatch_status": "Caregiver SMS & push alert dispatched",
        "review_status": "Pending Review",
        "review_note": "",
    }
]
