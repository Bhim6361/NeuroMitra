"""EEG signal quality assessment for single- and multi-channel segments."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def assess_signal_quality(signal, sampling_rate: float = 256) -> dict:
    """Perform technical EEG signal validation and compute a quality score (0.0-1.0).

    Supports 1D (samples,) or 2D (channels, samples) inputs. Preserves backward-compatible
    keys ('quality', 'is_valid', 'issues', 'statistics') and adds 'quality_score'.
    """
    try:
        arr = np.asarray(signal, dtype=float)
        if arr.size == 0:
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "quality_score": 0.0,
                "issues": ["Empty signal"],
                "statistics": {},
            }

        if sampling_rate <= 0:
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "quality_score": 0.0,
                "issues": ["Invalid sampling rate"],
                "statistics": {},
            }

        if arr.ndim == 1:
            arr_2d = arr.reshape(1, -1)
        elif arr.ndim == 2:
            arr_2d = arr
        else:
            arr_2d = arr.reshape(1, -1)

        n_channels, n_samples = arr_2d.shape
        if not np.all(np.isfinite(arr_2d)):
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "quality_score": 0.0,
                "issues": ["Invalid signal values (NaN/Inf)"],
                "statistics": {"samples": n_samples, "channels": n_channels, "sampling_rate": sampling_rate},
            }

        if n_samples < sampling_rate:
            return {
                "quality": "UNCERTAIN",
                "is_valid": False,
                "quality_score": 0.25,
                "issues": ["Signal too short (< 1 second)"],
                "statistics": {
                    "samples": n_samples,
                    "channels": n_channels,
                    "sampling_rate": sampling_rate,
                    "duration_seconds": n_samples / sampling_rate,
                },
            }

        issues: list[str] = []
        penalty = 0.0

        ch_stds = np.std(arr_2d, axis=1)
        flat_channels = int(np.sum(ch_stds < 1e-8))
        if flat_channels == n_channels:
            issues.append("Flat or constant signal")
            penalty += 0.8
        elif flat_channels > 0:
            issues.append(f"Flat channel detected ({flat_channels}/{n_channels})")
            penalty += 0.45

        max_abs = float(np.max(np.abs(arr_2d)))
        if max_abs > 1e6:
            issues.append("Unusually large signal values")
            penalty += 0.7

        # Clipping / rail saturation check: consecutive identical extrema
        diffs = np.diff(arr_2d, axis=1)
        zero_diff_frac = float(np.mean(np.abs(diffs) < 1e-12))
        if zero_diff_frac > 0.25 and flat_channels < n_channels:
            issues.append("Possible amplifier clipping / repeated samples")
            penalty += 0.45

        # Motion artefact / extreme jump check via robust z-score (MAD)
        med = np.median(arr_2d, axis=1, keepdims=True)
        mad = np.median(np.abs(arr_2d - med), axis=1, keepdims=True) + 1e-9
        robust_z = np.max(np.abs(arr_2d - med) / (1.4826 * mad))
        if robust_z > 25.0:
            issues.append("High-amplitude motion artefact spike")
            penalty += 0.35

        # Spectral noise checks (high-frequency >30 Hz muscle noise or 50/60 Hz line noise)
        high_freq_ratio = 0.0
        if n_samples >= max(32, int(sampling_rate)):
            freqs, psd = welch(
                arr_2d,
                fs=sampling_rate,
                axis=1,
                nperseg=min(n_samples, max(32, int(sampling_rate * 2))),
            )
            total_mask = (freqs >= 0.5) & (freqs <= min(sampling_rate / 2.0, 65.0))
            hf_mask = (freqs >= 30.0) & (freqs <= min(sampling_rate / 2.0, 65.0))
            total_pow = float(np.sum(psd[:, total_mask])) + 1e-12
            if np.any(hf_mask):
                hf_pow = float(np.sum(psd[:, hf_mask]))
                high_freq_ratio = hf_pow / total_pow
                if high_freq_ratio > 0.65:
                    issues.append("High-frequency EMG / muscle noise")
                    penalty += 0.35

        quality_score = round(float(np.clip(1.0 - penalty, 0.0, 1.0)), 3)
        is_valid = len(issues) == 0 and quality_score >= 0.6

        return {
            "quality": "VALID_FOR_FURTHER_CHECK" if is_valid else "UNCERTAIN",
            "is_valid": is_valid,
            "quality_score": quality_score,
            "issues": issues,
            "statistics": {
                "samples": int(n_samples),
                "channels": int(n_channels),
                "sampling_rate": float(sampling_rate),
                "duration_seconds": round(n_samples / float(sampling_rate), 3),
                "standard_deviation": round(float(np.mean(ch_stds)), 6),
                "max_abs_amplitude": round(max_abs, 4),
                "high_freq_ratio": round(high_freq_ratio, 4),
            },
        }
    except (ValueError, TypeError):
        return {
            "quality": "UNCERTAIN",
            "is_valid": False,
            "quality_score": 0.0,
            "issues": ["Invalid input"],
            "statistics": {},
        }



