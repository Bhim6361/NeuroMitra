"""Deterministic EEG signal fixtures for the clearly labelled live demo."""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.signal_quality import assess_signal_quality
from ml.eeg_processor import run_eeg_analysis
from mock_data import SIX_CHANNELS, get_six_channel_eeg_window


LIVE_SCENARIOS = ("Normal", "Noisy", "Seizure-like")


def generate_live_eeg_window(
    scenario: str,
    window_index: int,
    *,
    sfreq: float = 128.0,
    duration_sec: int = 4,
) -> np.ndarray:
    """Generate a repeatable window whose label describes the synthetic EEG pattern."""
    if scenario not in LIVE_SCENARIOS:
        raise ValueError(f"Unsupported live EEG scenario: {scenario}")
    if window_index < 0:
        raise ValueError("window_index must be non-negative.")

    seed = 43 + window_index
    if scenario == "Normal":
        signal, _ = get_six_channel_eeg_window(
            "normal", sfreq=sfreq, duration_sec=duration_sec, seed=seed
        )
        return signal
    if scenario == "Noisy":
        signal, _ = get_six_channel_eeg_window(
            "uncertain", sfreq=sfreq, duration_sec=duration_sec, seed=seed
        )
        return signal

    sample_count = int(round(sfreq * duration_sec))
    times = np.arange(sample_count, dtype=float) / sfreq
    rng = np.random.default_rng(seed)
    channels = []
    for channel_index in range(len(SIX_CHANNELS)):
        phase = channel_index * 0.12 + window_index * 0.08
        rhythmic_activity = 80.0 * np.sin(2.0 * np.pi * 3.0 * times + phase)
        background = 1.0 * np.sin(2.0 * np.pi * 16.0 * times + phase / 2.0)
        channels.append(rhythmic_activity + background + rng.normal(0.0, 0.2, sample_count))
    return np.vstack(channels)


def analyze_live_eeg_window(
    signal: np.ndarray,
    *,
    sfreq: float,
    window_seconds: int,
    threshold: float,
) -> dict[str, Any]:
    """Run the existing EEG feature/inference pipeline and gate raw signal quality."""
    raw_quality = assess_signal_quality(signal, sampling_rate=sfreq)
    result = run_eeg_analysis(
        signal,
        sfreq,
        window_seconds=window_seconds,
        step_seconds=max(1, window_seconds // 2),
        threshold_override=threshold,
        uncertain_margin=0.0,
    )
    segment = result["segments"][-1]
    return {
        "probability": segment["probability"],
        "quality_score": float(raw_quality.get("quality_score", 0.0)),
        "quality_ok": bool(raw_quality.get("is_valid", False)),
        "quality_issues": list(raw_quality.get("issues", [])),
        "category": segment["category"],
        "model_mode": result["model_mode"],
        "model_name": result["model_name"],
    }
