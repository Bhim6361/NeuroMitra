"""Inference engine for 2-hour-ahead (120-minute) EEG seizure risk forecasting."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.forecast_features import FORECAST_FEATURE_NAMES, extract_forecast_feature_matrix
from ml.forecast_preprocessing import (
    ForecastPreprocessingConfig,
    preprocess_csv_bytes_for_forecasting,
    preprocess_for_forecasting,
)
from ml.preprocessing import EEGValidationError

DEFAULT_FORECAST_MODEL_PATH = Path("ml/models/seizure_forecasting_model.pkl")

FORECAST_LIMITATIONS = (
    "Research prototype only: estimates seizure risk over the next 120 minutes from the end of "
    "the analysed EEG window. Does not diagnose epilepsy or guarantee whether a seizure will occur."
)


def get_forecast_model_path() -> Path:
    return Path(os.getenv("FORECAST_MODEL_PATH", str(DEFAULT_FORECAST_MODEL_PATH)))


def get_forecast_model_status(model_path: Path | None = None) -> dict[str, Any]:
    """Check whether a genuine trained forecasting model bundle exists and is valid."""
    path = model_path or get_forecast_model_path()
    if not path.is_file():
        return {
            "forecast_available": False,
            "status": "model_not_trained",
            "message": "A validated forecasting model is not available.",
            "model_path": str(path),
            "forecast_horizon_minutes": 120,
        }

    try:
        bundle = joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        return {
            "forecast_available": False,
            "status": "model_invalid",
            "message": f"Forecasting model file could not be loaded: {exc}",
            "model_path": str(path),
            "forecast_horizon_minutes": 120,
        }

    required = {"model", "feature_names", "sampling_frequency", "window_duration", "forecast_horizon"}
    if not isinstance(bundle, dict) or not required.issubset(bundle.keys()):
        return {
            "forecast_available": False,
            "status": "model_invalid",
            "message": "Forecasting model bundle is missing required metadata.",
            "model_path": str(path),
            "forecast_horizon_minutes": 120,
        }

    if list(bundle["feature_names"]) != list(FORECAST_FEATURE_NAMES):
        return {
            "forecast_available": False,
            "status": "model_invalid",
            "message": "Forecasting model feature_names do not match expected causal feature set.",
            "model_path": str(path),
            "forecast_horizon_minutes": 120,
        }

    return {
        "forecast_available": True,
        "status": "ready",
        "message": "Validated forecasting model is loaded and ready.",
        "model_path": str(path),
        "model_type": bundle.get("model_type") or type(bundle["model"]).__name__,
        "model_version": bundle.get("version") or "unknown",
        "forecast_horizon_minutes": int(bundle.get("forecast_horizon", 120)),
        "sampling_frequency": float(bundle["sampling_frequency"]),
        "window_duration": float(bundle["window_duration"]),
        "window_step": float(bundle.get("window_step", 15.0)),
        "threshold": float(bundle.get("threshold", 0.5)),
        "training_dataset": bundle.get("training_dataset"),
        "validation_metrics": bundle.get("validation_metrics"),
        "test_metrics": bundle.get("test_metrics"),
        "training_date": bundle.get("training_date"),
        "feature_names": list(bundle["feature_names"]),
    }


def _build_prep_config_from_bundle(bundle: dict[str, Any]) -> ForecastPreprocessingConfig:
    raw_cfg = bundle.get("preprocessing_config") or {}
    return ForecastPreprocessingConfig(
        target_sfreq=float(raw_cfg.get("target_sfreq", bundle.get("sampling_frequency", 128.0))),
        bandpass_low_hz=float(raw_cfg.get("bandpass_low_hz", 0.5)),
        bandpass_high_hz=float(raw_cfg.get("bandpass_high_hz", 45.0)),
        notch_hz=raw_cfg.get("notch_hz", 60.0),
        notch_q=float(raw_cfg.get("notch_q", 30.0)),
        window_seconds=float(raw_cfg.get("window_seconds", bundle.get("window_duration", 30.0))),
        step_seconds=float(raw_cfg.get("step_seconds", bundle.get("window_step", 15.0))),
    )


def _score_and_classify_windows(
    bundle: dict[str, Any],
    windows: list[np.ndarray],
    sfreq: float,
    signal_quality: dict[str, Any],
) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    horizon = int(bundle.get("forecast_horizon", 120))
    model_version = str(bundle.get("version") or "unknown")

    if not signal_quality.get("is_valid", False):
        return {
            "forecast_available": True,
            "forecast_status": "UNCERTAIN",
            "forecast_horizon_minutes": horizon,
            "model_score": None,
            "uncertainty": "Signal quality checks failed; human review required.",
            "model_version": model_version,
            "timestamp": now_iso,
            "signal_quality": signal_quality,
            "window_count": 0,
            "limitations": FORECAST_LIMITATIONS,
        }

    X = extract_forecast_feature_matrix(windows, sfreq)
    expected_n = len(bundle["feature_names"])
    if X.shape[1] != expected_n:
        raise EEGValidationError(
            f"Extracted feature count ({X.shape[1]}) does not match model ({expected_n})."
        )

    model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))
    margin = float(bundle.get("uncertain_margin", 0.10))

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=float)[:, 1]
        # Latest causal window & aggregate score
        score = float(np.max(probs))
        low_cut = max(0.0, threshold - margin)
        high_cut = min(1.0, threshold + margin)
        if score >= high_cut:
            status_label = "ELEVATED_RISK"
            uncertainty_info = "Score exceeds validation upper threshold; not a guaranteed seizure."
        elif score <= low_cut:
            status_label = "LOWER_RISK"
            uncertainty_info = "Score is below validation lower threshold."
        else:
            status_label = "UNCERTAIN"
            uncertainty_info = (
                f"Score ({score:.3f}) falls inside uncertainty band [{low_cut:.2f}, {high_cut:.2f}]."
            )
    else:
        preds = np.asarray(model.predict(X), dtype=int)
        score = None
        status_label = "ELEVATED_RISK" if int(np.any(preds == 1)) else "LOWER_RISK"
        uncertainty_info = "Model does not expose probability scores."

    return {
        "forecast_available": True,
        "forecast_status": status_label,
        "forecast_horizon_minutes": horizon,
        "model_score": round(score, 4) if score is not None else None,
        "uncertainty": uncertainty_info,
        "model_version": model_version,
        "timestamp": now_iso,
        "signal_quality": signal_quality,
        "window_count": len(windows),
        "feature_summary": {
            name: round(float(val), 6)
            for name, val in zip(FORECAST_FEATURE_NAMES, X[-1])
        },
        "limitations": FORECAST_LIMITATIONS,
    }


def run_forecast_from_signal_matrix(
    signal_matrix: np.ndarray,
    *,
    sampling_frequency: float | None,
    channel_names: list[str],
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run 2-hour seizure forecasting inference on a validated signal matrix."""
    status = get_forecast_model_status(model_path)
    if not status.get("forecast_available"):
        return {
            "forecast_available": False,
            "forecast_status": "MODEL_UNAVAILABLE",
            "status": status["status"],
            "message": status["message"],
            "forecast_horizon_minutes": 120,
            "model_score": None,
            "uncertainty": "No validated forecasting model loaded.",
            "model_version": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "signal_quality": None,
            "limitations": FORECAST_LIMITATIONS,
        }

    bundle = joblib.load(Path(status["model_path"]))
    prep_cfg = _build_prep_config_from_bundle(bundle)
    prep = preprocess_for_forecasting(
        signal_matrix,
        sampling_frequency=sampling_frequency,
        channel_names=channel_names,
        config=prep_cfg,
    )
    return _score_and_classify_windows(
        bundle,
        prep["windows"],
        prep["sampling_frequency"],
        prep["signal_quality"],
    )


def run_forecast_from_csv_bytes(
    raw_bytes: bytes,
    *,
    filename: str | None,
    sampling_frequency: float | None,
    selected_channels: list[str] | None = None,
    time_column: str | None = None,
    missing_strategy: str = "interpolate",
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Run 2-hour seizure forecasting inference directly on uploaded CSV bytes."""
    status = get_forecast_model_status(model_path)
    if not status.get("forecast_available"):
        return {
            "forecast_available": False,
            "forecast_status": "MODEL_UNAVAILABLE",
            "status": status["status"],
            "message": status["message"],
            "forecast_horizon_minutes": 120,
            "model_score": None,
            "uncertainty": "No validated forecasting model loaded.",
            "model_version": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "signal_quality": None,
            "limitations": FORECAST_LIMITATIONS,
        }

    bundle = joblib.load(Path(status["model_path"]))
    prep_cfg = _build_prep_config_from_bundle(bundle)
    prep = preprocess_csv_bytes_for_forecasting(
        raw_bytes,
        filename=filename,
        sampling_frequency=sampling_frequency,
        selected_channels=selected_channels,
        time_column=time_column,
        missing_strategy=missing_strategy,
        config=prep_cfg,
    )
    res = _score_and_classify_windows(
        bundle,
        prep["windows"],
        prep["sampling_frequency"],
        prep["signal_quality"],
    )
    res["channel_names"] = prep["channel_names"]
    res["sample_count"] = prep["sample_count"]
    return res
