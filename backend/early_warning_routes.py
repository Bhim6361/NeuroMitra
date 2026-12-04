"""FastAPI routes for 120-minute EDF early seizure warning (research prototype)."""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Any

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from ml.early_warning.features import EEGError
from ml.early_warning.inference import ModelUnavailable, load_bundle, predict_edf

early_warning_router = APIRouter(tags=["early-warning"])
MAX_BYTES = 500 * 1024 * 1024

RESEARCH_DISCLAIMER = (
    "NeuroMitra is an experimental research prototype. "
    "It is not clinically validated and does not replace professional medical care."
)


def _fail(
    status_code: int,
    message: str,
    *,
    status_key: str = "prediction_unavailable",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "status": status_key,
            "prediction_type": "early_seizure_warning",
            "prediction_horizon_minutes": 120,
            "is_clinically_validated": False,
            "message": message,
            "error": message,
            "disclaimer": RESEARCH_DISCLAIMER,
        },
    )


@early_warning_router.get(
    "/early-warning/model-status",
    summary="Check 120-minute EDF early-warning model availability",
)
def early_warning_model_status() -> dict[str, Any]:
    """Report whether the EDF early-warning model is trained, demo-gated, or unavailable."""
    try:
        bundle = load_bundle()
        demo = bundle.get("data_source") != "chbmit"
        validated = bool(bundle.get("validated", False))
        return {
            "model_available": True,
            "model_status": "demo_model_experimental" if demo else ("validated" if validated else "trained_unvalidated"),
            "demo_model": demo,
            "is_clinically_validated": validated,
            "prediction_horizon_minutes": int(bundle.get("config", {}).get("sph", 7200) // 60),
            "message": (
                "Synthetic demo model loaded (NEUROMITRA_EW_ALLOW_DEMO=1). Outputs have no medical meaning."
                if demo
                else bundle.get("verdict", "Trained early-warning model loaded.")
            ),
        }
    except ModelUnavailable as exc:
        msg = str(exc)
        status_key = "model_not_trained" if "not been trained" in msg.lower() else "prediction_unavailable"
        return {
            "model_available": False,
            "model_status": status_key,
            "demo_model": False,
            "is_clinically_validated": False,
            "prediction_horizon_minutes": 120,
            "message": msg,
        }


@early_warning_router.post(
    "/predict-early-seizure",
    summary="Run 120-minute early seizure warning on an uploaded EDF recording",
)
def predict_early_seizure(file: UploadFile = File(...)) -> Any:
    if not (file.filename or "").lower().endswith(".edf"):
        return _fail(400, "Upload an .edf file", status_key="invalid_eeg_input")

    fd, path = tempfile.mkstemp(suffix=".edf")
    try:
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    return _fail(413, "File too large", status_key="invalid_eeg_input")
                out.write(chunk)

        result = predict_edf(path)
        demo = bool(result.get("demo_model"))
        validated = bool(result.get("validated", False))
        elevated = result.get("risk_level") == "elevated"

        if demo:
            model_status = "demo_model_experimental"
            warning_message = (
                "Synthetic demo model active (random noise training). "
                "Output demonstrates pipeline plumbing only and has no medical meaning."
            )
        elif elevated:
            model_status = "trained_experimental" if not validated else "validated"
            warning_message = (
                "Elevated 2-hour seizure risk pattern detected (research prototype). "
                "Caregiver review recommended; not clinically validated."
            )
        else:
            model_status = "trained_experimental" if not validated else "validated"
            warning_message = (
                "No elevated preictal risk pattern detected in the analyzed window. "
                "A low score does not rule out a seizure."
            )

        result.update(
            {
                "status": "ok",
                "model_status": model_status,
                "is_clinically_validated": validated,
                "warning_message": warning_message,
                "disclaimer": RESEARCH_DISCLAIMER,
            }
        )
        return result
    except ModelUnavailable as exc:
        msg = str(exc)
        status_key = "model_not_trained" if "not been trained" in msg.lower() else "prediction_unavailable"
        return _fail(503, msg, status_key=status_key)
    except EEGError as exc:
        msg = str(exc)
        low = msg.lower()
        status_key = (
            "insufficient_eeg_history"
            if ("at least" in low or "usable eeg" in low)
            else "invalid_eeg_input"
        )
        return _fail(422, msg, status_key=status_key)
    except Exception:
        logging.exception("early-warning prediction failed")
        return _fail(500, "Prediction failed; see server log", status_key="prediction_unavailable")
    finally:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
