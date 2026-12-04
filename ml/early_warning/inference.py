"""Safe model loading and prediction. The model path is server-side only (joblib is pickle)."""
import os
from pathlib import Path
import joblib
from .config import Config
from .edf import open_edf, read_segment
from .features import EEGError, feature_names, history_vector
from .train import DEFAULT_OUT


class ModelUnavailable(RuntimeError):
    pass


def load_bundle(path=None):
    path = Path(path or os.getenv("NEUROMITRA_EW_MODEL", DEFAULT_OUT))
    if not path.is_file():
        raise ModelUnavailable("Early-warning model has not been trained yet")
    try:
        b = joblib.load(path)
        ok = b["feature_names"] == feature_names() and b["model"].n_features_in_ == len(feature_names())
        Config(**b["config"])
    except Exception as exc:
        raise ModelUnavailable("Early-warning model file is unreadable") from exc
    if not ok:
        raise ModelUnavailable("Model features do not match this code; retrain")
    if b["data_source"] != "chbmit" and os.getenv("NEUROMITRA_EW_ALLOW_DEMO") != "1":
        raise ModelUnavailable("Only a synthetic demo model exists; set NEUROMITRA_EW_ALLOW_DEMO=1 to use it")
    return b


def predict_array(data, sfreq, bundle):
    cfg = Config(**bundle["config"])
    v = history_vector(data, sfreq, cfg).astype("float32")
    score = float(bundle["model"].predict_proba(v[None])[0, list(bundle["model"].classes_).index(1)])
    high = score >= bundle["threshold"]
    demo = bundle["data_source"] != "chbmit"
    return dict(
        success=True, prediction_type="early_seizure_warning",
        risk_score=round(score, 4), threshold=round(bundle["threshold"], 4),
        risk_level="elevated" if high else "not_elevated",
        prediction_horizon_minutes=cfg.sph // 60, seizure_prediction_period_minutes=cfg.sop // 60,
        history_analyzed_minutes=cfg.history // 60,
        alarm=None,  # an alarm needs k-of-n consecutive predictions; one upload gives one
        demo_model=demo, validated=bundle["validated"],
        validation_summary="Synthetic demo model: output has no medical meaning." if demo else bundle["verdict"],
        disclaimer="Research prototype. Not a medical device. A low score does not rule out a seizure.")


def predict_edf(path):
    bundle = load_bundle()
    cfg = Config(**bundle["config"])
    raw = open_edf(path)
    dur = raw.n_times / raw.info["sfreq"]
    if dur < cfg.history * cfg.min_coverage:
        raise EEGError(f"Recording must be at least {int(cfg.history * cfg.min_coverage / 60)} minutes long")
    data, sf = read_segment(raw, max(0, dur - cfg.history), dur)
    return predict_array(data, sf, bundle)
