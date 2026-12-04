"""Causal time-domain and frequency-domain feature extraction for seizure forecasting."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import welch

FORECAST_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
)

FORECAST_FEATURE_NAMES: tuple[str, ...] = (
    "mean",
    "std",
    "variance",
    "rms",
    "line_length",
    "signal_energy",
    "peak_to_peak",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "rel_delta",
    "rel_theta",
    "rel_alpha",
    "rel_beta",
    "rel_gamma",
    "spectral_entropy",
)


def _trapezoid(y: np.ndarray, x: np.ndarray, axis: int = 1) -> np.ndarray:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, x, axis=axis)


def extract_forecast_features_from_window(segment: np.ndarray, sfreq: float) -> list[float]:
    """Extract 18 channel-aggregated causal EEG features from a (n_channels, n_samples) window."""
    if segment.ndim != 2 or segment.shape[0] == 0 or segment.shape[1] < 4:
        raise ValueError("Window segment must be 2D (n_channels, n_samples) with >= 4 samples.")
    if sfreq <= 0 or not np.isfinite(sfreq):
        raise ValueError("sfreq must be positive and finite.")

    mean_ch = np.mean(segment, axis=1)
    std_ch = np.std(segment, axis=1)
    var_ch = np.var(segment, axis=1)
    rms_ch = np.sqrt(np.mean(np.square(segment), axis=1))
    line_len_ch = np.mean(np.abs(np.diff(segment, axis=1)), axis=1)
    energy_ch = np.sum(np.square(segment), axis=1) / float(segment.shape[1])
    ptp_ch = np.ptp(segment, axis=1)

    nperseg = min(segment.shape[1], max(8, int(sfreq * 4)))
    freqs, power = welch(segment, fs=sfreq, axis=1, nperseg=nperseg)

    total_mask = (freqs >= 0.5) & (freqs <= 45.0)
    if np.sum(total_mask) >= 2:
        total_power_ch = np.maximum(_trapezoid(power[:, total_mask], freqs[total_mask], axis=1), 1e-12)
    else:
        total_power_ch = np.ones(segment.shape[0], dtype=float)

    abs_powers: list[float] = []
    rel_powers: list[float] = []
    for _name, low, high in FORECAST_BANDS:
        mask = (freqs >= low) & (freqs < high)
        if np.sum(mask) >= 2:
            bp_ch = _trapezoid(power[:, mask], freqs[mask], axis=1)
        else:
            bp_ch = np.zeros(segment.shape[0], dtype=float)
        abs_powers.append(float(np.median(bp_ch)))
        rel_powers.append(float(np.median(bp_ch / total_power_ch)))

    # Spectral entropy over 0.5-45 Hz normalized PSD
    if np.sum(total_mask) >= 2:
        psd_sub = power[:, total_mask]
        psd_sum = np.maximum(np.sum(psd_sub, axis=1, keepdims=True), 1e-12)
        p_norm = np.clip(psd_sub / psd_sum, 1e-12, 1.0)
        ent_ch = -np.sum(p_norm * np.log2(p_norm), axis=1) / np.log2(p_norm.shape[1])
        spectral_entropy = float(np.median(ent_ch))
    else:
        spectral_entropy = 0.0

    return [
        float(np.median(mean_ch)),
        float(np.median(std_ch)),
        float(np.median(var_ch)),
        float(np.median(rms_ch)),
        float(np.median(line_len_ch)),
        float(np.median(energy_ch)),
        float(np.median(ptp_ch)),
        *abs_powers,
        *rel_powers,
        spectral_entropy,
    ]


def extract_forecast_feature_matrix(
    windows: Sequence[np.ndarray],
    sfreq: float,
) -> np.ndarray:
    """Extract (n_windows, 18) feature matrix from preprocessed EEG windows."""
    if not windows:
        raise ValueError("Cannot extract features from an empty window list.")
    rows = [extract_forecast_features_from_window(w, sfreq) for w in windows]
    return np.asarray(rows, dtype=np.float32)
