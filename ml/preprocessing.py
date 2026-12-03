"""EEG validation, cleaning, windowing, and feature extraction (separate from ML inference)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import resample, resample_poly, welch

from backend.signal_quality import assess_signal_quality

FEATURE_NAMES: tuple[str, ...] = (
    "std",
    "mean_abs",
    "peak",
    "line_length",
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
)

FREQUENCY_BANDS: tuple[tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 45.0),
)

VALID_MISSING_STRATEGIES = {"drop", "ffill", "interpolate", "reject"}


class EEGValidationError(ValueError):
    """Raised when an uploaded EEG CSV or signal fails structural/numeric validation."""


@dataclass
class PreprocessedEEG:
    """Container for validated and preprocessed EEG signal data and metadata."""

    signal_matrix: np.ndarray  # shape: (n_channels, n_samples)
    channel_names: list[str]
    sample_count: int
    channel_count: int
    sampling_frequency: float | None
    duration_seconds: float | None
    signal_quality: dict[str, Any]
    cleaning_stats: dict[str, Any]


def _trapezoid_integral(y: np.ndarray, x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Integrate along axis using NumPy 2 trapezoid or fallback trapz."""
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return trapz_fn(y, x, axis=axis)


def parse_eeg_csv_bytes(
    raw_bytes: bytes,
    *,
    filename: str | None = None,
    max_bytes: int = 25 * 1024 * 1024,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate raw uploaded CSV bytes and return a DataFrame with file metadata."""
    if filename is not None and not filename.lower().endswith(".csv"):
        raise EEGValidationError("Invalid file extension. Only .csv files are accepted.")

    if not raw_bytes:
        raise EEGValidationError("The uploaded CSV file is empty (0 bytes).")

    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise EEGValidationError(f"File exceeds maximum allowed size of {max_mb:.1f} MB.")

    if b"\x00" in raw_bytes:
        raise EEGValidationError("Binary data detected. Please upload a plain-text CSV file.")

    text: str | None = None
    decoded_encoding: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            decoded_encoding = encoding
            break
        except UnicodeDecodeError:
            continue

    if text is None or not text.strip():
        raise EEGValidationError("The uploaded CSV file could not be decoded or contains only whitespace.")

    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError as exc:
        raise EEGValidationError("No columns or data were found in the uploaded CSV file.") from exc
    except pd.errors.ParserError as exc:
        raise EEGValidationError(f"Malformed CSV structure: {exc}") from exc
    except Exception as exc:
        raise EEGValidationError(f"Unable to parse CSV file: {exc}") from exc

    if df.shape[1] == 0:
        raise EEGValidationError("The uploaded CSV file has 0 columns.")

    df.columns = [str(col).strip() for col in df.columns]
    if any(col == "" for col in df.columns):
        raise EEGValidationError("CSV contains empty column headers.")
    if len(set(df.columns)) != len(df.columns):
        raise EEGValidationError("CSV contains duplicate column names.")

    if df.shape[0] == 0:
        raise EEGValidationError("CSV contains headers but 0 data rows.")

    metadata = {
        "filename": filename,
        "size_bytes": len(raw_bytes),
        "encoding": decoded_encoding,
        "raw_row_count": int(df.shape[0]),
        "raw_column_count": int(df.shape[1]),
        "all_columns": df.columns.tolist(),
    }
    return df, metadata


def _looks_like_time_or_index_column(col_name: str) -> bool:
    """Return True when a column name clearly denotes time or sample indexing."""
    lowered = col_name.strip().lower()
    return lowered in {
        "time",
        "time_s",
        "time_sec",
        "seconds",
        "timestamp",
        "sample",
        "sample_index",
        "index",
        "unnamed: 0",
    }


def _select_and_clean_channels(
    df: pd.DataFrame,
    *,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    missing_strategy: str = "interpolate",
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Select EEG signal columns without inventing channels, coerce numerics, and clean NaN/Inf."""
    strategy = missing_strategy.strip().lower()
    if strategy not in VALID_MISSING_STRATEGIES:
        raise EEGValidationError(
            f"Unsupported missing_strategy '{missing_strategy}'. "
            f"Choose one of: {', '.join(sorted(VALID_MISSING_STRATEGIES))}."
        )

    if time_column is not None and time_column not in df.columns:
        raise EEGValidationError(f"Specified time column '{time_column}' was not found in CSV.")

    if selected_channels:
        missing_cols = [c for c in selected_channels if c not in df.columns]
        if missing_cols:
            raise EEGValidationError(
                f"Requested channel column(s) not found in CSV: {', '.join(missing_cols)}"
            )
        channel_names = list(dict.fromkeys(selected_channels))
    else:
        candidate_cols = [
            col for col in df.columns
            if col != time_column and not _looks_like_time_or_index_column(col)
        ]
        if not candidate_cols:
            candidate_cols = [col for col in df.columns if col != time_column]

        channel_names = []
        for col in candidate_cols:
            series = df[col]
            if pd.api.types.is_bool_dtype(series):
                continue
            numeric_preview = pd.to_numeric(series, errors="coerce")
            finite_count = int(np.isfinite(numeric_preview.to_numpy(dtype=float)).sum())
            non_null_raw = int(series.notna().sum())
            # Require at least one finite value and majority parseable when non-null values exist
            if finite_count > 0 and (non_null_raw == 0 or finite_count / non_null_raw >= 0.5):
                channel_names.append(col)

    if not channel_names:
        raise EEGValidationError(
            "No valid numeric EEG channel columns were found in the uploaded CSV."
        )

    numeric_df = pd.DataFrame(index=df.index)
    non_numeric_coerced = 0
    raw_nan_count = 0
    inf_count = 0

    for col in channel_names:
        raw_series = df[col]
        if pd.api.types.is_bool_dtype(raw_series):
            raise EEGValidationError(f"Channel column '{col}' contains boolean values instead of EEG numbers.")

        raw_na = int(raw_series.isna().sum())
        coerced = pd.to_numeric(raw_series, errors="coerce")
        coerced_na = int(coerced.isna().sum())
        non_numeric_coerced += max(0, coerced_na - raw_na)
        raw_nan_count += raw_na

        arr = coerced.to_numpy(dtype=float)
        inf_mask = np.isinf(arr)
        inf_count += int(inf_mask.sum())
        coerced = coerced.replace([np.inf, -np.inf], np.nan)

        if coerced.dropna().empty:
            raise EEGValidationError(
                f"Channel column '{col}' contains no finite numeric values."
            )

        numeric_df[col] = coerced

    total_bad_values = int(numeric_df.isna().sum().sum())
    if strategy == "reject" and total_bad_values > 0:
        raise EEGValidationError(
            f"Detected {total_bad_values} missing/non-numeric/infinite value(s) across EEG channels."
        )

    if strategy == "drop":
        cleaned_df = numeric_df.dropna(axis=0, how="any")
    elif strategy == "ffill":
        cleaned_df = numeric_df.ffill().bfill()
    else:  # interpolate
        cleaned_df = numeric_df.interpolate(method="linear", axis=0, limit_direction="both")

    if cleaned_df.empty:
        raise EEGValidationError("No valid EEG samples remain after handling missing/infinite values.")

    if not np.all(np.isfinite(cleaned_df.to_numpy(dtype=float))):
        raise EEGValidationError("Non-finite values remain after EEG cleaning.")

    # Transpose to (n_channels, n_samples) to match ml/train_all.py convention
    signal_matrix = cleaned_df.to_numpy(dtype=np.float64).T
    cleaning_stats = {
        "missing_strategy": strategy,
        "raw_nan_count": raw_nan_count,
        "non_numeric_coerced_count": non_numeric_coerced,
        "infinite_values_replaced": inf_count,
        "total_invalid_values_handled": total_bad_values,
        "rows_before_cleaning": int(len(numeric_df)),
        "rows_after_cleaning": int(cleaned_df.shape[0]),
    }
    return signal_matrix, channel_names, cleaning_stats


def _assess_multichannel_quality(
    signal_matrix: np.ndarray,
    channel_names: list[str],
    sampling_frequency: float | None,
) -> dict[str, Any]:
    """Validate signal quality across channels without inventing sampling rates."""
    if signal_matrix.size == 0 or signal_matrix.shape[1] == 0:
        return {
            "quality": "UNCERTAIN",
            "is_valid": False,
            "issues": ["Empty signal"],
            "sampling_frequency_provided": sampling_frequency is not None,
            "per_channel": {},
        }

    issues: list[str] = []
    per_channel: dict[str, Any] = {}

    if sampling_frequency is None:
        # Perform technical checks that do not require an invented sampling rate
        for idx, ch in enumerate(channel_names):
            ch_data = signal_matrix[idx]
            std_dev = float(np.std(ch_data))
            ch_issues: list[str] = []
            if not np.all(np.isfinite(ch_data)):
                ch_issues.append("Non-finite values detected")
            if std_dev < 1e-8:
                ch_issues.append("Flat or constant signal")
            if np.any(np.abs(ch_data) > 1e6):
                ch_issues.append("Unusually large signal values")
            if ch_data.size < 2:
                ch_issues.append("Signal too short")
            per_channel[ch] = {
                "quality": "UNCERTAIN" if ch_issues else "VALID_FOR_FURTHER_CHECK",
                "is_valid": not ch_issues,
                "issues": ch_issues,
                "statistics": {
                    "samples": int(ch_data.size),
                    "sampling_rate": None,
                    "standard_deviation": std_dev,
                },
            }
            for item in ch_issues:
                issues.append(f"{ch}: {item}")

        return {
            "quality": "UNCERTAIN" if issues else "VALID_FOR_FURTHER_CHECK",
            "is_valid": not issues,
            "issues": issues,
            "sampling_frequency_provided": False,
            "per_channel": per_channel,
        }

    if sampling_frequency <= 0 or not np.isfinite(sampling_frequency):
        return {
            "quality": "UNCERTAIN",
            "is_valid": False,
            "issues": ["Invalid sampling frequency"],
            "sampling_frequency_provided": True,
            "per_channel": {},
        }

    for idx, ch in enumerate(channel_names):
        res = assess_signal_quality(signal_matrix[idx], sampling_rate=sampling_frequency)
        per_channel[ch] = res
        for item in res.get("issues", []):
            issues.append(f"{ch}: {item}")

    return {
        "quality": "UNCERTAIN" if issues else "VALID_FOR_FURTHER_CHECK",
        "is_valid": not issues,
        "issues": issues,
        "sampling_frequency_provided": True,
        "per_channel": per_channel,
    }


def preprocess_eeg_dataframe(
    df: pd.DataFrame,
    *,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    sampling_frequency: float | None = None,
    missing_strategy: str = "interpolate",
) -> PreprocessedEEG:
    """Validate and preprocess an EEG DataFrame while preserving real channel/frequency metadata."""
    if sampling_frequency is not None:
        if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
            raise EEGValidationError("Sampling frequency must be a positive finite number.")

    signal_matrix, channel_names, cleaning_stats = _select_and_clean_channels(
        df,
        selected_channels=selected_channels,
        time_column=time_column,
        missing_strategy=missing_strategy,
    )

    sample_count = int(signal_matrix.shape[1])
    channel_count = int(signal_matrix.shape[0])
    duration_seconds = (
        float(sample_count / sampling_frequency)
        if sampling_frequency is not None
        else None
    )

    quality = _assess_multichannel_quality(signal_matrix, channel_names, sampling_frequency)

    return PreprocessedEEG(
        signal_matrix=signal_matrix,
        channel_names=channel_names,
        sample_count=sample_count,
        channel_count=channel_count,
        sampling_frequency=float(sampling_frequency) if sampling_frequency is not None else None,
        duration_seconds=duration_seconds,
        signal_quality=quality,
        cleaning_stats=cleaning_stats,
    )


def resample_signal_matrix(
    signal_matrix: np.ndarray,
    source_sfreq: float,
    target_sfreq: float,
) -> np.ndarray:
    """Resample a (n_channels, n_samples) array from source_sfreq to target_sfreq."""
    if source_sfreq <= 0 or target_sfreq <= 0:
        raise EEGValidationError("Both source and target sampling frequencies must be positive.")

    if abs(source_sfreq - target_sfreq) < 1e-6:
        return signal_matrix

    src_int = int(round(source_sfreq))
    tgt_int = int(round(target_sfreq))
    if abs(source_sfreq - src_int) < 1e-3 and abs(target_sfreq - tgt_int) < 1e-3:
        divisor = gcd(src_int, tgt_int)
        up = tgt_int // divisor
        down = src_int // divisor
        return resample_poly(signal_matrix, up=up, down=down, axis=1)

    target_samples = max(1, int(round(signal_matrix.shape[1] * (target_sfreq / source_sfreq))))
    return resample(signal_matrix, target_samples, axis=1)


def extract_features(segment: np.ndarray, sfreq: float) -> list[float]:
    """Extract the 9 fixed-size EEG features matching ml/train_all.py."""
    if segment.ndim != 2 or segment.shape[0] == 0 or segment.shape[1] < 2:
        raise EEGValidationError("Segment must be a 2D array (n_channels, n_samples) with >= 2 samples.")

    std = np.std(segment, axis=1)
    mean_abs = np.mean(np.abs(segment), axis=1)
    peak = np.ptp(segment, axis=1)
    line_length = np.mean(np.abs(np.diff(segment, axis=1)), axis=1)

    nperseg = min(segment.shape[1], max(2, int(sfreq * 2)))
    freqs, power = welch(segment, fs=sfreq, axis=1, nperseg=nperseg)

    band_features: list[float] = []
    for low, high in FREQUENCY_BANDS:
        mask = (freqs >= low) & (freqs < high)
        if np.sum(mask) >= 2:
            band_features.append(float(np.mean(_trapezoid_integral(power[:, mask], freqs[mask], axis=1))))
        else:
            band_features.append(0.0)

    return [
        float(np.median(std)),
        float(np.median(mean_abs)),
        float(np.median(peak)),
        float(np.median(line_length)),
        *band_features,
    ]


def segment_and_extract_features(
    signal_matrix: np.ndarray,
    *,
    sfreq: float,
    window_seconds: float = 4.0,
    step_seconds: float | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Slice signal_matrix into overlapping windows and extract features per window."""
    if sfreq <= 0 or not np.isfinite(sfreq):
        raise EEGValidationError("A positive finite sampling frequency is required for windowing.")
    if window_seconds <= 0:
        raise EEGValidationError("window_seconds must be positive.")

    if step_seconds is None:
        step_seconds = window_seconds / 2.0
    if step_seconds <= 0:
        raise EEGValidationError("step_seconds must be positive.")

    window_samples = int(round(window_seconds * sfreq))
    step_samples = max(1, int(round(step_seconds * sfreq)))

    if signal_matrix.shape[1] < window_samples:
        raise EEGValidationError(
            f"Signal has {signal_matrix.shape[1]} samples at {sfreq:g} Hz, which is shorter than "
            f"the required {window_seconds:g}s window ({window_samples} samples)."
        )

    features: list[list[float]] = []
    windows_meta: list[dict[str, Any]] = []
    window_idx = 0

    for start in range(0, signal_matrix.shape[1] - window_samples + 1, step_samples):
        end = start + window_samples
        segment = signal_matrix[:, start:end]
        if not np.all(np.isfinite(segment)):
            continue
        features.append(extract_features(segment, sfreq))
        windows_meta.append(
            {
                "window_index": window_idx,
                "start_sample": int(start),
                "end_sample": int(end),
                "start_sec": round(start / sfreq, 4),
                "end_sec": round(end / sfreq, 4),
            }
        )
        window_idx += 1

    if not features:
        raise EEGValidationError("No valid finite windows could be extracted from the EEG signal.")

    return np.asarray(features, dtype=np.float32), windows_meta
