import os
import joblib
from fastapi import APIRouter, HTTPException

router = APIRouter()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "ml", "seizure_model.pkl")


@router.get("/model-status")
def model_status():

    if not os.path.exists(MODEL_PATH):
        return {
            "model_available": False,
            "status": "not_trained",
            "message": "Trained EEG model is not available yet."
        }

    try:
        bundle = joblib.load(MODEL_PATH)

        return {
            "model_available": True,
            "status": "ready",
            "window_seconds": bundle["window_seconds"],
            "sampling_frequency": bundle["sampling_frequency"],
            "features": bundle["feature_names"]
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Model loading failed."
        )
