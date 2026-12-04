"""Causal EEG preprocessing pipeline shared between forecasting training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt

from backend.signal_quality import assess_signal_quality
from ml.preprocessing import (
    EEGValidationError,
    parse_eeg_csv_bytes,
    preprocess_eeg_dataframe,
    resample_signal_matrix,
)

DEFAULT_TARGET_SFREQ = 128.0
DEFAULT_LOWCUT_HZ = 0.5
DEFAULT_HIGHCUT_HZ = 45.0
DEFAULT_NOTCH_HZ = 60.0  # CHB-MIT recordings are 60 Hz US power line; configurable for 50 Hz
DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_STEP_SECONDS = 15.0


@dataclass(frozen=True)
class ForecastPreprocessingConfig:
    """Documented signal-processing parameters kept identical across train & inference."""

    target_sfreq: float = DEFAULT_TARGET_SFREQ
    bandpass_low_hz: float = DEFAULT_LOWCUT_HZ
    bandpass_high_hz: float = DEFAULT_HIGHCUT_HZ
    notch_hz: float | None = DEFAULT_NOTCH_HZ
    notch_q: float = 30.0
    window_seconds: float = DEFAULT_WINDOW_SECONDS
    step_seconds: float = DEFAULT_STEP_SECONDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sfreq": self.target_sfreq,
            "bandpass_low_hz": self.bandpass_low_hz,
            "bandpass_high_hz": self.bandpass_high_hz,
            "notch_hz": self.notch_hz,
            "notch_q": self.notch_q,
            "window_seconds": self.window_seconds,
            "step_seconds": self.step_seconds,
        }


def apply_bandpass_and_notch(
    signal_matrix: np.ndarray,
    sfreq: float,
    config: ForecastPreprocessingConfig,
) -> np.ndarray:
    """Apply zero-phase bandpass (0.5-45 Hz) and optional notch filter per window/signal."""
    if signal_matrix.ndim != 2 or signal_matrix.shape[0] == 0 or signal_matrix.shape[1] < 16:
        raise EEGValidationError("Signal is too short for EEG bandpass filtering.")

    nyquist = sfreq / 2.0
    low = max(0.05, config.bandpass_low_hz)
    high = min(config.bandpass_high_hz, nyquist - 0.5)
    if high <= low:
        raise EEGValidationError(
            f"Sampling frequency ({sfreq:g} Hz) is too low for bandpass ({low}-{config.bandpass_high_hz} Hz)."
        )

    sos = butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, signal_matrix, axis=1)

    if config.notch_hz is not None and 0 < config.notch_hz < nyquist - 0.5:
        b, a = iirnotch(config.notch_hz, config.notch_q, fs=sfreq)
        # Convert to second-order sections style via sosfiltfilt or filtfilt
        from scipy.signal import filtfilt

        filtered = filtfilt(b, a, filtered, axis=1)

    if not np.all(np.isfinite(filtered)):
        raise EEGValidationError("Non-finite values produced during EEG filtering.")
    return filtered


def load_edf_recording(
    edf_path: str | Path,
    *,
    selected_channels: list[str] | None = None,
) -> tuple[np.ndarray, float, list[str]]:
    """Load an EDF EEG recording using mne without fabricating channels or sampling rates."""
    path = Path(edf_path)
    if not path.is_file():
        raise FileNotFoundError(f"EDF file not found: {path}")

    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "The 'mne' package is required to load .edf files. Install it with: pip install mne"
        ) from exc

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
    if selected_channels:
        missing = [c for c in selected_channels if c not in raw.ch_names]
        if missing:
            raise EEGValidationError(f"Requested EDF channel(s) not found: {', '.join(missing)}")
        raw.pick(selected_channels)
    else:
        raw.pick("eeg")

    if len(raw.ch_names) == 0:
        raise EEGValidationError(f"No EEG channels found in EDF file: {path.name}")

    sfreq = float(raw.info["sfreq"])
    if sfreq <= 0 or not np.isfinite(sfreq):
        raise EEGValidationError(f"Invalid sampling frequency ({sfreq}) in EDF file: {path.name}")

    data = raw.get_data()
    return np.asarray(data, dtype=np.float64), sfreq, list(raw.ch_names)


def preprocess_for_forecasting(
    signal_matrix: np.ndarray,
    *,
    sampling_frequency: float | None,
    channel_names: list[str],
    config: ForecastPreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Validate, resample, filter, and segment an EEG matrix into causal windows."""
    cfg = config or ForecastPreprocessingConfig()

    if sampling_frequency is None or not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise EEGValidationError(
            "A valid positive sampling_frequency is required for 2-hour seizure forecasting."
        )

    if signal_matrix.ndim != 2 or signal_matrix.shape[0] == 0 or signal_matrix.shape[1] == 0:
        raise EEGValidationError("EEG signal matrix must be non-empty 2D (channels, samples).")

    # Assess signal quality on each channel before filtering
    issues: list[str] = []
    for idx, ch in enumerate(channel_names):
        q = assess_signal_quality(signal_matrix[idx], sampling_rate=float(sampling_frequency))
        for item in q.get("issues", []):
            issues.append(f"{ch}: {item}")

    resampled = resample_signal_matrix(
        signal_matrix,
        source_sfreq=float(sampling_frequency),
        target_sfreq=cfg.target_sfreq,
    )
    filtered = apply_bandpass_and_notch(resampled, cfg.target_sfreq, cfg)

    win_samples = int(round(cfg.window_seconds * cfg.target_sfreq))
    step_samples = max(1, int(round(cfg.step_seconds * cfg.target_sfreq)))
    if filtered.shape[1] < win_samples:
        raise EEGValidationError(
            f"Recording duration ({filtered.shape[1] / cfg.target_sfreq:.1f}s) is shorter than "
            f"required forecasting window ({cfg.window_seconds:g}s)."
        )

    windows: list[np.ndarray] = []
    window_bounds: list[tuple[float, float]] = []
    for start in range(0, filtered.shape[1] - win_samples + 1, step_samples):
        end = start + win_samples
        seg = filtered[:, start:end]
        if not np.all(np.isfinite(seg)):
            continue
        windows.append(seg)
        window_bounds.append((start / cfg.target_sfreq, end / cfg.target_sfreq))

    if not windows:
        raise EEGValidationError("No finite forecasting windows could be extracted.")

    return {
        "windows": windows,
        "window_bounds": window_bounds,
        "channel_names": channel_names,
        "sampling_frequency": cfg.target_sfreq,
        "signal_quality": {
            "quality": "UNCERTAIN" if issues else "VALID_FOR_FURTHER_CHECK",
            "is_valid": len(issues) == 0,
            "issues": issues,
        },
    }


def preprocess_csv_bytes_for_forecasting(
    raw_bytes: bytes,
    *,
    filename: str | None,
    sampling_frequency: float | None,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    missing_strategy: str = "interpolate",
    config: ForecastPreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Parse, validate, and preprocess an uploaded CSV for forecasting inference."""
    df, _ = parse_eeg_csv_bytes(raw_bytes, filename=filename)
    pre = preprocess_eeg_dataframe(
        df,
        selected_channels=selected_channels,
        time_column=time_column,
        sampling_frequency=sampling_frequency,
        missing_strategy=missing_strategy,
    )
    result = preprocess_for_forecasting(
        pre.signal_matrix,
        sampling_frequency=pre.sampling_frequency,
        channel_names=pre.channel_names,
        config=config,
    )
    result["sample_count"] = pre.sample_count
    result["cleaning_stats"] = pre.cleaning_stats
    return result
