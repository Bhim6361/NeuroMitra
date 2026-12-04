"""ML model loading and seizure-detection inference service for NeuroMitra."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.preprocessing import (
    EEGValidationError,
    FEATURE_NAMES,
    preprocess_eeg_dataframe,
    resample_signal_matrix,
    segment_and_extract_features,
)

VALID_LABELS = ("NORMAL", "SEIZURE ALERT", "UNCERTAIN")


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw)
        return val if np.isfinite(val) else default
    except ValueError:
        return default


def get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", "ml/seizure_model.pkl"))


def get_forecast_model_path() -> Path:
    return Path(os.getenv("FORECAST_MODEL_PATH", "ml/models/seizure_forecasting_model.pkl"))


def get_thresholds() -> tuple[float, float]:
    """Return (normal_max_threshold, seizure_alert_threshold)."""
    normal_max = _get_env_float("NORMAL_MAX_THRESHOLD", 0.30)
    seizure_alert = _get_env_float("SEIZURE_ALERT_THRESHOLD", 0.70)
    if not (0.0 <= normal_max < seizure_alert <= 1.0):
        return 0.30, 0.70
    return normal_max, seizure_alert


@dataclass
class LoadedModelBundle:
    model: Any
    window_seconds: float
    sampling_frequency: float
    feature_names: list[str]
    model_path: str
    model_version: str


def inspect_model_bundle(model_path: Path | None = None) -> tuple[LoadedModelBundle | None, dict[str, Any]]:
    """Inspect and validate the trained seizure-detection bundle without faking outputs."""
    path = model_path or get_model_path()
    normal_max, seizure_alert = get_thresholds()

    forecast_path = get_forecast_model_path()
    forecast_available = forecast_path.is_file()

    base_status: dict[str, Any] = {
        "prediction_available": False,
        "status": "not_configured",
        "model_path": str(path),
        "model_type": None,
        "model_version": None,
        "window_seconds": None,
        "sampling_frequency": None,
        "feature_names": None,
        "thresholds": {
            "normal_max_probability": normal_max,
            "seizure_alert_min_probability": seizure_alert,
        },
        "forecasting_available": forecast_available,
        "forecasting_status": "ready" if forecast_available else "not_configured",
        "forecasting_note": (
            "Forecasting model file found."
            if forecast_available
            else "Two-hour seizure forecasting is unavailable because no separately trained and validated forecasting model exists."
        ),
        "error": None,
    }

    if not path.is_file():
        return None, base_status

    try:
        bundle = joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        base_status["status"] = "invalid"
        base_status["error"] = f"Failed to load model bundle: {exc}"
        return None, base_status

    if not isinstance(bundle, dict):
        base_status["status"] = "invalid"
        base_status["error"] = "Model bundle must be a dictionary matching ml/train_all.py format."
        return None, base_status

    required_keys = {"model", "window_seconds", "feature_names", "sampling_frequency"}
    missing_keys = required_keys - set(bundle.keys())
    if missing_keys:
        base_status["status"] = "invalid"
        base_status["error"] = f"Model bundle missing required keys: {', '.join(sorted(missing_keys))}"
        return None, base_status

    model = bundle["model"]
    if not hasattr(model, "predict"):
        base_status["status"] = "invalid"
        base_status["error"] = "Loaded 'model' object does not implement predict()."
        return None, base_status

    try:
        window_seconds = float(bundle["window_seconds"])
        sampling_frequency = float(bundle["sampling_frequency"])
    except (TypeError, ValueError):
        base_status["status"] = "invalid"
        base_status["error"] = "Invalid numeric window_seconds or sampling_frequency in model bundle."
        return None, base_status

    if window_seconds <= 0 or sampling_frequency <= 0:
        base_status["status"] = "invalid"
        base_status["error"] = "window_seconds and sampling_frequency must be positive."
        return None, base_status

    feature_names = [str(f) for f in bundle["feature_names"]]
    if feature_names != list(FEATURE_NAMES):
        base_status["status"] = "invalid"
        base_status["error"] = (
            f"Model feature_names {feature_names} do not match expected {list(FEATURE_NAMES)}."
        )
        return None, base_status

    model_version = str(
        bundle.get("model_version")
        or bundle.get("version")
        or f"{type(model).__name__}-chbmit-v1"
    )
    loaded = LoadedModelBundle(
        model=model,
        window_seconds=window_seconds,
        sampling_frequency=sampling_frequency,
        feature_names=feature_names,
        model_path=str(path),
        model_version=model_version,
    )
    base_status.update(
        {
            "prediction_available": True,
            "status": "ready",
            "model_type": type(model).__name__,
            "model_version": model_version,
            "window_seconds": window_seconds,
            "sampling_frequency": sampling_frequency,
            "feature_names": feature_names,
            "error": None,
        }
    )
    return loaded, base_status


def _extract_seizure_probabilities(model: Any, features: np.ndarray) -> np.ndarray | None:
    """Return probability of class 1 (seizure) when predict_proba is supported."""
    if not hasattr(model, "predict_proba"):
        return None

    probs = np.asarray(model.predict_proba(features), dtype=float)
    if probs.ndim != 2 or probs.shape[0] != features.shape[0]:
        return None

    classes = getattr(model, "classes_", None)
    if classes is not None:
        class_list = list(classes)
        if 1 in class_list:
            pos_idx = class_list.index(1)
            return probs[:, pos_idx]
        if probs.shape[1] == 1:
            return np.zeros(features.shape[0], dtype=float) if class_list[0] == 0 else np.ones(features.shape[0], dtype=float)

    if probs.shape[1] >= 2:
        return probs[:, 1]
    return None


def predict_from_signal_matrix(
    signal_matrix: np.ndarray,
    *,
    sampling_frequency: float | None,
    channel_names: list[str] | None = None,
    signal_quality: dict[str, Any] | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run seizure-detection inference on a validated (n_channels, n_samples) array."""
    bundle, model_status = inspect_model_bundle(model_path)
    if bundle is None:
        return {
            "prediction_available": False,
            "status": model_status["status"],
            "prediction_label": None,
            "confidence": None,
            "seizure_probability": None,
            "signal_quality_ok": bool(signal_quality.get("is_valid")) if signal_quality else None,
            "window_count": 0,
            "windows": [],
            "message": (
                model_status.get("error")
                or "Trained seizure detection model is not configured."
            ),
            "model_info": model_status,
        }

    if sampling_frequency is None or not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        return {
            "prediction_available": True,
            "status": "uncertain_input",
            "prediction_label": "UNCERTAIN",
            "confidence": None,
            "seizure_probability": None,
            "signal_quality_ok": False,
            "window_count": 0,
            "windows": [],
            "message": (
                "Sampling frequency was not provided. Cannot safely resample or extract frequency-band "
                "features without a verified sampling rate; falling back to UNCERTAIN."
            ),
            "model_info": model_status,
        }

    if signal_quality is not None and not signal_quality.get("is_valid", False):
        return {
            "prediction_available": True,
            "status": "completed",
            "prediction_label": "UNCERTAIN",
            "confidence": None,
            "seizure_probability": None,
            "signal_quality_ok": False,
            "window_count": 0,
            "windows": [],
            "message": (
                "Signal quality check failed ("
                + "; ".join(signal_quality.get("issues", ["Poor or noisy signal"]))
                + "). Falling back to UNCERTAIN."
            ),
            "model_info": model_status,
        }

    try:
        prepared_matrix = resample_signal_matrix(
            signal_matrix,
            source_sfreq=float(sampling_frequency),
            target_sfreq=bundle.sampling_frequency,
        )
        features, windows_meta = segment_and_extract_features(
            prepared_matrix,
            sfreq=bundle.sampling_frequency,
            window_seconds=bundle.window_seconds,
            step_seconds=bundle.window_seconds / 2.0,
        )
    except EEGValidationError as exc:
        return {
            "prediction_available": True,
            "status": "completed",
            "prediction_label": "UNCERTAIN",
            "confidence": None,
            "seizure_probability": None,
            "signal_quality_ok": False,
            "window_count": 0,
            "windows": [],
            "message": f"Signal could not be segmented for inference: {exc}",
            "model_info": model_status,
        }

    normal_max, seizure_alert = get_thresholds()
    probs = _extract_seizure_probabilities(bundle.model, features)
    window_results: list[dict[str, Any]] = []

    if probs is not None:
        for meta, prob in zip(windows_meta, probs):
            p = float(np.clip(prob, 0.0, 1.0))
            if p >= seizure_alert:
                w_label = "SEIZURE ALERT"
                w_conf = p
            elif p <= normal_max:
                w_label = "NORMAL"
                w_conf = 1.0 - p
            else:
                w_label = "UNCERTAIN"
                w_conf = p
            window_results.append(
                {
                    **meta,
                    "prediction_label": w_label,
                    "seizure_probability": round(p, 4),
                    "confidence": round(w_conf, 4),
                }
            )

        max_prob = float(np.max(probs))
        mean_prob = float(np.mean(probs))
        if any(w["prediction_label"] == "SEIZURE ALERT" for w in window_results):
            final_label = "SEIZURE ALERT"
            final_conf = round(max_prob, 4)
        elif any(w["prediction_label"] == "UNCERTAIN" for w in window_results):
            final_label = "UNCERTAIN"
            final_conf = round(max_prob, 4)
        else:
            final_label = "NORMAL"
            final_conf = round(1.0 - max_prob, 4)
        seizure_prob_out: float | None = round(max_prob, 4)
        summary_msg = (
            f"Evaluated {len(window_results)} window(s) ({bundle.window_seconds:g}s each at "
            f"{bundle.sampling_frequency:g} Hz). Max seizure probability: {max_prob:.2%}, "
            f"mean: {mean_prob:.2%}."
        )
    else:
        raw_preds = np.asarray(bundle.model.predict(features))
        for meta, pred in zip(windows_meta, raw_preds):
            w_label = "SEIZURE ALERT" if int(pred) == 1 else "NORMAL"
            window_results.append(
                {
                    **meta,
                    "prediction_label": w_label,
                    "seizure_probability": None,
                    "confidence": None,
                }
            )
        final_label = (
            "SEIZURE ALERT"
            if any(w["prediction_label"] == "SEIZURE ALERT" for w in window_results)
            else "NORMAL"
        )
        final_conf = None
        seizure_prob_out = None
        summary_msg = f"Evaluated {len(window_results)} window(s) using discrete model predictions."

    return {
        "prediction_available": True,
        "status": "completed",
        "prediction_label": final_label,
        "confidence": final_conf,
        "seizure_probability": seizure_prob_out,
        "signal_quality_ok": True,
        "channel_names": channel_names or [f"ch_{i}" for i in range(signal_matrix.shape[0])],
        "window_count": len(window_results),
        "windows": window_results,
        "message": summary_msg,
        "model_info": model_status,
    }


def predict_from_dataframe(
    df,
    *,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    sampling_frequency: float | None = None,
    missing_strategy: str = "interpolate",
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Preprocess an EEG DataFrame and run model inference."""
    preprocessed = preprocess_eeg_dataframe(
        df,
        selected_channels=selected_channels,
        time_column=time_column,
        sampling_frequency=sampling_frequency,
        missing_strategy=missing_strategy,
    )
    result = predict_from_signal_matrix(
        preprocessed.signal_matrix,
        sampling_frequency=preprocessed.sampling_frequency,
        channel_names=preprocessed.channel_names,
        signal_quality=preprocessed.signal_quality,
        model_path=model_path,
    )
    result["preprocessing"] = {
        "channel_names": preprocessed.channel_names,
        "channel_count": preprocessed.channel_count,
        "sample_count": preprocessed.sample_count,
        "sampling_frequency": preprocessed.sampling_frequency,
        "duration_seconds": preprocessed.duration_seconds,
        "signal_quality": preprocessed.signal_quality,
        "cleaning_stats": preprocessed.cleaning_stats,
    }
    return result
