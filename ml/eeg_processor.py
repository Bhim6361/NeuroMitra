"""EEG validation, preprocessing, feature extraction, and AI inference for NeuroMitra."""

from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, filtfilt, welch

from backend.signal_quality import assess_signal_quality

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ml" / "seizure_model.pkl"
EVAL_OUTPUT_PATH = BASE_DIR / "ml" / "eval_cached_output.txt"

WINDOW = 4
STEP = 2
EPS = 1e-12
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]
FEATURE_NAMES = (
    [f"{n}_{s}" for n in ("std", "peak", "line_length") for s in ("med", "max")]
    + [f"{b}_{s}" for b in BAND_NAMES for s in ("logpow_med", "rel_med", "rel_max")]
)

CATEGORY_NORMAL = "NORMAL"
CATEGORY_SEIZURE = "POSSIBLE SEIZURE ACTIVITY"
CATEGORY_UNCERTAIN = "UNCERTAIN"


def _trapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return fn(y, x, axis=1)


def extract_features(segment: np.ndarray, sfreq: float) -> list[float]:
    """Extract the 21 time-domain and Welch spectral band-power features used by ml/train_all.py."""
    if segment.ndim == 1:
        segment = segment.reshape(1, -1)

    std = np.std(segment, axis=1)
    peak = np.ptp(segment, axis=1)
    line_length = np.mean(np.abs(np.diff(segment, axis=1)), axis=1)

    feats: list[float] = []
    for arr in (std, peak, line_length):
        feats.extend([float(np.median(arr)), float(np.max(arr))])

    freqs, power = welch(
        segment,
        fs=sfreq,
        axis=1,
        nperseg=min(segment.shape[1], max(16, int(sfreq * 2))),
    )
    total_mask = (freqs >= 0.5) & (freqs < min(45.0, sfreq / 2.0))
    if not np.any(total_mask):
        total_mask = np.ones_like(freqs, dtype=bool)
    total = _trapz(power[:, total_mask], freqs[total_mask]) + EPS

    for low, high in BANDS:
        eff_high = min(high, sfreq / 2.0)
        mask = (freqs >= low) & (freqs < eff_high)
        if np.any(mask):
            bp = _trapz(power[:, mask], freqs[mask]) + EPS
        else:
            bp = np.full(segment.shape[0], EPS, dtype=float)
        rel = bp / total
        feats.extend(
            [
                float(np.median(np.log10(bp))),
                float(np.median(rel)),
                float(np.max(rel)),
            ]
        )

    return feats


def parse_eeg_file(
    filename: str,
    raw_bytes: bytes,
    *,
    default_sfreq: float = 256.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and parse a CSV or EDF EEG upload without assuming fixed column names."""
    if not filename:
        return None, "No file selected."
    if not raw_bytes:
        return None, "Uploaded file is empty (0 bytes)."

    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        if b"\x00" in raw_bytes:
            return None, "Binary bytes detected inside CSV file."

        text = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None or not text.strip():
            return None, "Could not decode CSV file as text."

        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            return None, f"Invalid CSV format: {exc}"

        if df.empty or df.shape[1] == 0:
            return None, "CSV file contains no data rows or columns."

        df.columns = [str(c).strip() for c in df.columns]
        numeric_cols: list[str] = []
        time_candidates: list[str] = []
        column_report: list[dict[str, Any]] = []

        for col in df.columns:
            series = df[col]
            converted = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            missing_cnt = int(converted.isna().sum())
            non_na = converted.dropna()
            is_num = len(non_na) > 0 and (len(non_na) / max(len(series), 1)) >= 0.5
            is_time_like = col.lower() in {"time", "t", "timestamp", "sec", "seconds", "sample", "index"}

            if is_num:
                if is_time_like:
                    time_candidates.append(col)
                else:
                    numeric_cols.append(col)

            column_report.append(
                {
                    "Column": col,
                    "Type": str(series.dtype),
                    "Numeric Signal Candidate": "Yes" if (is_num and not is_time_like) else "No",
                    "Missing / Non-Numeric": missing_cnt,
                }
            )

        if not numeric_cols and time_candidates:
            numeric_cols = list(time_candidates)

        if not numeric_cols:
            return None, "No numeric EEG signal columns detected in CSV."

        inferred_sfreq = float(default_sfreq)
        if time_candidates:
            t_vals = pd.to_numeric(df[time_candidates[0]], errors="coerce").dropna().to_numpy()
            if len(t_vals) >= 2:
                diffs = np.diff(t_vals)
                pos_diffs = diffs[diffs > 0]
                if len(pos_diffs) > 0:
                    dt = float(np.median(pos_diffs))
                    if 1e-5 < dt < 10.0:
                        inferred_sfreq = round(1.0 / dt, 2)

        return {
            "format": "csv",
            "dataframe": df,
            "all_columns": df.columns.tolist(),
            "eeg_channels": numeric_cols,
            "time_column": time_candidates[0] if time_candidates else None,
            "inferred_sfreq": inferred_sfreq,
            "num_samples": int(len(df)),
            "total_missing": int(df.isna().sum().sum()),
            "column_report": column_report,
        }, None

    if ext == ".edf":
        import mne

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
            try:
                raw.pick("eeg")
            except Exception:
                pass
            sfreq = float(raw.info["sfreq"])
            data = raw.get_data() * 1e6  # V -> uV for consistent display
            ch_names = list(raw.ch_names)
            times = raw.times
            df = pd.DataFrame({"time": times})
            for idx, ch in enumerate(ch_names):
                df[ch] = data[idx]
            column_report = [
                {
                    "Column": ch,
                    "Type": "float64",
                    "Numeric Signal Candidate": "Yes",
                    "Missing / Non-Numeric": int(df[ch].isna().sum()),
                }
                for ch in ch_names
            ]
            return {
                "format": "edf",
                "dataframe": df,
                "all_columns": df.columns.tolist(),
                "eeg_channels": ch_names,
                "time_column": "time",
                "inferred_sfreq": sfreq,
                "num_samples": int(len(df)),
                "total_missing": int(df.isna().sum().sum()),
                "column_report": column_report,
            }, None
        except Exception as exc:
            return None, f"Could not parse EDF file via MNE: {exc}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return None, f"Unsupported file format '{ext}'. Please upload .csv or .edf."


def prepare_signal_matrix(
    df: pd.DataFrame,
    selected_channels: list[str],
    *,
    missing_strategy: str = "linear",
) -> tuple[np.ndarray, list[str], int]:
    """Extract selected channels as (n_channels, n_samples) array and handle missing values."""
    if not selected_channels:
        raise ValueError("Select at least one EEG channel.")

    sub = df[selected_channels].copy()
    for col in selected_channels:
        sub[col] = pd.to_numeric(sub[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    missing_count = int(sub.isna().sum().sum())
    if missing_strategy == "drop":
        sub = sub.dropna()
    elif missing_strategy == "ffill":
        sub = sub.ffill().bfill().fillna(0.0)
    else:  # linear interpolation
        sub = sub.interpolate(method="linear", limit_direction="both").ffill().bfill().fillna(0.0)

    if sub.empty:
        raise ValueError("No valid samples remain after missing-value handling.")

    matrix = sub.to_numpy(dtype=float).T  # shape (n_channels, n_samples)
    return matrix, selected_channels, missing_count


def preprocess_eeg_signal(
    signal_matrix: np.ndarray,
    sfreq: float,
    *,
    remove_dc: bool = True,
    bandpass: tuple[float, float] | None = (0.5, 40.0),
    notch_freq: float | None = 50.0,
    use_mne_filter: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply DC removal, bandpass filtering, and notch filtering using MNE / SciPy."""
    data = np.asarray(signal_matrix, dtype=float).copy()
    if data.ndim == 1:
        data = data.reshape(1, -1)

    n_channels, n_samples = data.shape
    applied_steps: list[str] = []

    if remove_dc:
        data = data - np.mean(data, axis=1, keepdims=True)
        applied_steps.append("DC offset removal (mean centering)")

    nyq = sfreq / 2.0

    # Filtering requires enough samples (avoid filtfilt padlen errors on tiny signals)
    if bandpass is not None and n_samples >= 24 and nyq > 1.5:
        low, high = bandpass
        eff_low = max(0.1, min(low, nyq * 0.4))
        eff_high = min(high, nyq * 0.92)
        if eff_low < eff_high:
            if use_mne_filter and n_samples >= max(64, int(sfreq)):
                try:
                    import mne

                    data = mne.filter.filter_data(
                        data,
                        sfreq=sfreq,
                        l_freq=eff_low,
                        h_freq=eff_high,
                        method="iir",
                        verbose=False,
                    )
                    applied_steps.append(f"MNE IIR bandpass ({eff_low:.1f}-{eff_high:.1f} Hz)")
                except Exception:
                    sos = butter(4, [eff_low, eff_high], btype="bandpass", fs=sfreq, output="sos")
                    data = sosfiltfilt(sos, data, axis=1)
                    applied_steps.append(f"SciPy Butterworth bandpass ({eff_low:.1f}-{eff_high:.1f} Hz)")
            else:
                sos = butter(4, [eff_low, eff_high], btype="bandpass", fs=sfreq, output="sos")
                data = sosfiltfilt(sos, data, axis=1)
                applied_steps.append(f"SciPy Butterworth bandpass ({eff_low:.1f}-{eff_high:.1f} Hz)")

    if notch_freq is not None and notch_freq > 0 and notch_freq < nyq * 0.95 and n_samples >= 24:
        b, a = iirnotch(w0=notch_freq, Q=30.0, fs=sfreq)
        data = filtfilt(b, a, data, axis=1)
        applied_steps.append(f"SciPy IIR notch ({notch_freq:.0f} Hz)")

    return data, {
        "sampling_rate": float(sfreq),
        "n_channels": int(n_channels),
        "n_samples": int(n_samples),
        "steps": applied_steps,
    }


def get_model_info() -> dict[str, Any]:
    """Return trained model status without faking availability."""
    if not MODEL_PATH.exists():
        return {
            "model_available": False,
            "mode": "demonstration",
            "model_name": "Heuristic Demonstration Scorer (No Trained Model Loaded)",
            "message": (
                f"Trained model file not found at '{MODEL_PATH}'. "
                "Running in clearly labelled Demonstration Mode. "
                "To enable trained ML inference, train or place 'seizure_model.pkl' in ml/."
            ),
        }
    try:
        bundle = joblib.load(MODEL_PATH)
        return {
            "model_available": True,
            "mode": "trained",
            "model_name": type(bundle["model"]).__name__,
            "threshold": float(bundle.get("threshold", 0.5)),
            "window_seconds": int(bundle.get("window_seconds", WINDOW)),
            "step_seconds": int(bundle.get("step_seconds", STEP)),
            "sampling_frequency": float(bundle.get("sampling_frequency", 128.0)),
            "feature_names": list(bundle.get("feature_names", FEATURE_NAMES)),
            "message": "Trained ML model loaded from ml/seizure_model.pkl.",
        }
    except Exception as exc:
        return {
            "model_available": False,
            "mode": "demonstration",
            "model_name": "Heuristic Demonstration Scorer (Model Load Error)",
            "message": f"Failed to load ml/seizure_model.pkl ({exc}). Falling back to Demonstration Mode.",
        }


def _resample_if_needed(segment: np.ndarray, src_sfreq: float, dst_sfreq: float) -> np.ndarray:
    if abs(src_sfreq - dst_sfreq) < 1e-3 or segment.shape[1] < 4:
        return segment
    up = int(round(dst_sfreq))
    down = int(round(src_sfreq))
    if up <= 0 or down <= 0:
        return segment
    g = int(np.gcd(up, down))
    return resample_poly(segment, up // g, down // g, axis=1)


def _demonstration_score(feats: list[float]) -> float:
    """Transparent heuristic activity score (0.0-1.0) ONLY for Demonstration Mode.

    Clearly NOT a trained ML prediction or clinical classifier. Uses normalized
    line-length and theta/delta/alpha spectral ratios to showcase the UI pipeline.
    """
    feat_map = dict(zip(FEATURE_NAMES, feats))
    ll_ratio = feat_map.get("line_length_max", 0.0) / (feat_map.get("std_med", 1.0) + 1e-6)
    slow_wave = feat_map.get("theta_rel_max", 0.0) + feat_map.get("delta_rel_max", 0.0)
    raw_score = 0.20 * min(ll_ratio / 0.8, 1.0) + 0.70 * min(slow_wave, 1.0)
    return round(float(np.clip(raw_score, 0.05, 0.95)), 4)


def run_eeg_analysis(
    signal_matrix: np.ndarray,
    sfreq: float,
    *,
    window_seconds: int = WINDOW,
    step_seconds: int = STEP,
    threshold_override: float | None = None,
    uncertain_margin: float = 0.10,
    remove_dc: bool = True,
    bandpass: tuple[float, float] | None = (0.5, 40.0),
    notch_freq: float | None = 50.0,
) -> dict[str, Any]:
    """Run full preprocessing, segmentation, signal-quality gating, and inference."""
    processed, prep_meta = preprocess_eeg_signal(
        signal_matrix,
        sfreq,
        remove_dc=remove_dc,
        bandpass=bandpass,
        notch_freq=notch_freq,
    )

    model_info = get_model_info()
    bundle = None
    if model_info["model_available"]:
        bundle = joblib.load(MODEL_PATH)
        win_sec = int(bundle.get("window_seconds", window_seconds))
        step_sec = int(bundle.get("step_seconds", step_seconds))
        target_sfreq = float(bundle.get("sampling_frequency", 128.0))
        threshold = float(threshold_override if threshold_override is not None else bundle.get("threshold", 0.5))
    else:
        win_sec = int(window_seconds)
        step_sec = int(step_seconds)
        target_sfreq = float(sfreq)
        threshold = float(threshold_override if threshold_override is not None else 0.50)

    n_channels, n_samples = processed.shape
    win_samples = max(1, int(round(win_sec * sfreq)))
    step_samples = max(1, int(round(step_sec * sfreq)))

    # Build sliding windows; if signal is shorter than 1 window, evaluate whole slice as 1 window
    windows: list[tuple[int, int]] = []
    if n_samples < win_samples:
        windows.append((0, n_samples))
    else:
        for start in range(0, n_samples - win_samples + 1, step_samples):
            windows.append((start, start + win_samples))

    segments_out: list[dict[str, Any]] = []
    probs_valid: list[float] = []
    quality_scores: list[float] = []

    for idx, (start, end) in enumerate(windows):
        seg = processed[:, start:end]
        start_sec = round(start / sfreq, 2)
        end_sec = round(end / sfreq, 2)

        qual = assess_signal_quality(seg, sampling_rate=sfreq)
        q_score = float(qual.get("quality_score", 0.0))
        q_issues = list(qual.get("issues", []))
        quality_scores.append(q_score)

        # Compute features if window has >= 16 samples
        if seg.shape[1] >= 16:
            seg_for_model = _resample_if_needed(seg, sfreq, target_sfreq) if bundle is not None else seg
            eff_sfreq = target_sfreq if bundle is not None else sfreq
            feats = extract_features(seg_for_model, eff_sfreq)
            feat_dict = {k: round(v, 5) for k, v in zip(FEATURE_NAMES, feats)}
        else:
            feats = [0.0] * len(FEATURE_NAMES)
            feat_dict = {}
            q_issues.append("Segment shorter than minimum analysis window")

        if not qual.get("is_valid", False) or seg.shape[1] < max(16, int(sfreq)):
            category = CATEGORY_UNCERTAIN
            prob: float | None = None
        else:
            if bundle is not None:
                prob = round(float(bundle["model"].predict_proba([feats])[0, 1]), 4)
            else:
                prob = _demonstration_score(feats)

            probs_valid.append(prob)
            if abs(prob - threshold) < uncertain_margin:
                category = CATEGORY_UNCERTAIN
                q_issues.append(f"Borderline probability ({prob:.2f} near threshold {threshold:.2f})")
            elif prob >= threshold:
                category = CATEGORY_SEIZURE
            else:
                category = CATEGORY_NORMAL

        segments_out.append(
            {
                "segment_index": idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "category": category,
                "probability": prob,
                "quality_score": q_score,
                "quality_issues": q_issues,
                "features": feat_dict,
            }
        )

    normal_cnt = sum(1 for s in segments_out if s["category"] == CATEGORY_NORMAL)
    seizure_cnt = sum(1 for s in segments_out if s["category"] == CATEGORY_SEIZURE)
    uncertain_cnt = sum(1 for s in segments_out if s["category"] == CATEGORY_UNCERTAIN)

    if seizure_cnt > 0:
        overall_status = CATEGORY_SEIZURE
    elif uncertain_cnt == len(segments_out) or uncertain_cnt > normal_cnt:
        overall_status = CATEGORY_UNCERTAIN
    else:
        overall_status = CATEGORY_NORMAL

    overall_prob = round(float(max(probs_valid)), 4) if probs_valid else None
    mean_quality = round(float(np.mean(quality_scores)), 3) if quality_scores else 0.0

    mode_label = "Trained Model (ml/seizure_model.pkl)" if bundle is not None else "DEMONSTRATION MODE (No trained model loaded)"
    summary_text = (
        f"{mode_label}: Analyzed {len(segments_out)} window(s) at {sfreq:.0f} Hz across {n_channels} channel(s). "
        f"Overall: {overall_status} "
        f"(Normal: {normal_cnt}, Possible Seizure: {seizure_cnt}, Uncertain: {uncertain_cnt})."
    )

    return {
        "model_mode": model_info["mode"],
        "model_name": model_info["model_name"],
        "model_available": model_info["model_available"],
        "model_message": model_info["message"],
        "threshold": threshold,
        "overall_status": overall_status,
        "overall_probability": overall_prob,
        "quality_score": mean_quality,
        "total_windows": len(segments_out),
        "normal_windows": normal_cnt,
        "seizure_windows": seizure_cnt,
        "uncertain_windows": uncertain_cnt,
        "preprocessing": prep_meta,
        "processed_signal": processed,
        "segments": segments_out,
        "summary_text": summary_text,
    }


def load_cached_evaluation_report() -> dict[str, Any] | None:
    """Parse real GroupKFold evaluation output from ml/eval_cached_output.txt if present."""
    if not EVAL_OUTPUT_PATH.exists():
        return None
    text = EVAL_OUTPUT_PATH.read_text(encoding="utf-8", errors="ignore")
    roc_match = re.search(r"ROC-AUC:\s*([0-9.]+)", text)
    pr_match = re.search(r"PR-AUC:\s*([0-9.]+)", text)
    win_match = re.search(r"Windows:\s*(\d+)", text)
    pat_match = re.search(r"Patients:\s*(\d+)", text)
    seiz_match = re.search(r"Seizure windows:\s*(\d+)", text)

    thresholds: list[dict[str, Any]] = []
    blocks = re.split(r"===== Threshold:\s*([0-9.]+)\s*=====", text)
    for i in range(1, len(blocks), 2):
        thr_val = float(blocks[i])
        body = blocks[i + 1]
        cm_match = re.search(r"\[\[\s*(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\]\]", body)
        recall_1 = re.search(r"\n\s*1\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)", body)
        if cm_match:
            tn, fp, fn, tp = (int(cm_match.group(k)) for k in range(1, 5))
            thresholds.append(
                {
                    "threshold": thr_val,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "precision": float(recall_1.group(1)) if recall_1 else None,
                    "recall": float(recall_1.group(2)) if recall_1 else None,
                    "f1": float(recall_1.group(3)) if recall_1 else None,
                }
            )

    return {
        "source_file": str(EVAL_OUTPUT_PATH.relative_to(BASE_DIR)),
        "windows": int(win_match.group(1)) if win_match else None,
        "patients": int(pat_match.group(1)) if pat_match else None,
        "seizure_windows": int(seiz_match.group(1)) if seiz_match else None,
        "roc_auc": float(roc_match.group(1)) if roc_match else None,
        "pr_auc": float(pr_match.group(1)) if pr_match else None,
        "thresholds": thresholds,
        "raw_text": text,
    }
