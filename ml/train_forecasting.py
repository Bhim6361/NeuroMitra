"""Patient-independent 2-hour-ahead seizure forecasting model training pipeline.

Note: Requires a real continuous EEG dataset (such as CHB-MIT Scalp EEG Database)
with seizure onset/end annotations. Never fabricates recordings or seizure labels.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.forecast_features import FORECAST_FEATURE_NAMES, extract_forecast_feature_matrix
from ml.forecast_labels import (
    ForecastLabelConfig,
    SeizureEvent,
    generate_window_labels,
)
from ml.forecast_preprocessing import (
    ForecastPreprocessingConfig,
    load_edf_recording,
    preprocess_for_forecasting,
)

DEFAULT_CHBMIT_DIR = os.path.expanduser("~/NeuroMitra/physionet.org/files/chbmit/1.0.0")
DEFAULT_FORECAST_MODEL_PATH = Path("ml/models/seizure_forecasting_model.pkl")


def parse_chbmit_summary(summary_path: str | Path) -> dict[str, list[tuple[int, int]]]:
    """Parse seizure start/end times (in seconds) from a CHB-MIT *-summary.txt file."""
    content = Path(summary_path).read_text(encoding="latin-1")
    blocks = re.split(r"(?=File Name:)", content)
    annotations: dict[str, list[tuple[int, int]]] = {}
    for block in blocks:
        name = re.search(r"File Name:\s*(\S+)", block)
        if not name:
            continue
        starts = re.findall(r"Seizure(?:\s+\d+)? Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure(?:\s+\d+)? End Time:\s*(\d+)", block)
        annotations[name.group(1)] = [(int(a), int(b)) for a, b in zip(starts, ends)]
    return annotations


def build_chbmit_forecasting_dataset(
    data_dir: str | Path = DEFAULT_CHBMIT_DIR,
    *,
    prep_config: ForecastPreprocessingConfig | None = None,
    label_config: ForecastLabelConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Load real CHB-MIT EDF files and construct leak-free 120-minute forecasting windows."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"CHB-MIT dataset directory not found at '{root}'. "
            "Download the CHB-MIT Scalp EEG Database from PhysioNet "
            "(https://physionet.org/content/chbmit/1.0.0/) and place it at that path "
            "or pass --data-dir."
        )

    p_cfg = prep_config or ForecastPreprocessingConfig()
    l_cfg = label_config or ForecastLabelConfig()

    X_parts: list[np.ndarray] = []
    y_parts: list[int] = []
    groups: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    patients_used = 0
    recordings_used = 0

    for patient_dir in sorted(glob.glob(str(root / "chb*"))):
        if not os.path.isdir(patient_dir):
            continue
        patient_id = os.path.basename(patient_dir)
        summaries = sorted(glob.glob(str(Path(patient_dir) / "*-summary.txt")))
        if not summaries:
            continue

        annotations = parse_chbmit_summary(summaries[0])
        patients_used += 1
        cumulative_offset_sec = 0.0

        for filename, seizure_pairs in sorted(annotations.items()):
            edf_path = Path(patient_dir) / filename
            if not edf_path.is_file():
                continue

            signal_matrix, sfreq, ch_names = load_edf_recording(edf_path)
            duration_sec = signal_matrix.shape[1] / sfreq

            prep = preprocess_for_forecasting(
                signal_matrix,
                sampling_frequency=sfreq,
                channel_names=ch_names,
                config=p_cfg,
            )
            windows = prep["windows"]
            rel_bounds = prep["window_bounds"]
            abs_bounds = [
                (cumulative_offset_sec + s, cumulative_offset_sec + e)
                for s, e in rel_bounds
            ]
            events = [
                SeizureEvent(
                    start_sec=cumulative_offset_sec + s,
                    end_sec=cumulative_offset_sec + e,
                    patient_id=patient_id,
                    recording_id=filename,
                )
                for s, e in seizure_pairs
            ]
            labels = generate_window_labels(abs_bounds, events, l_cfg)

            valid_indices = [i for i, lbl in enumerate(labels) if lbl is not None]
            if valid_indices:
                valid_windows = [windows[i] for i in valid_indices]
                feats = extract_forecast_feature_matrix(valid_windows, p_cfg.target_sfreq)
                X_parts.append(feats)
                for idx_pos, win_idx in enumerate(valid_indices):
                    lbl = labels[win_idx]
                    assert lbl is not None
                    y_parts.append(lbl)
                    groups.append(patient_id)
                    meta_rows.append(
                        {
                            "patient_id": patient_id,
                            "recording_id": filename,
                            "start_sec": abs_bounds[win_idx][0],
                            "end_sec": abs_bounds[win_idx][1],
                        }
                    )

            recordings_used += 1
            cumulative_offset_sec += duration_sec

    if not X_parts:
        raise ValueError(
            "No valid preictal/interictal forecasting windows were produced from the dataset."
        )

    X = np.vstack(X_parts).astype(np.float32)
    y = np.asarray(y_parts, dtype=np.int64)
    groups_arr = np.asarray(groups)
    dataset_info = {
        "dataset_name": "CHB-MIT Scalp EEG Database",
        "data_dir": str(root),
        "patients_processed": patients_used,
        "recordings_processed": recordings_used,
        "total_windows": int(len(y)),
        "preictal_windows": int(np.sum(y == 1)),
        "interictal_windows": int(np.sum(y == 0)),
    }
    return X, y, groups_arr, meta_rows, dataset_info


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    *,
    threshold: float = 0.5,
    step_seconds: float = 15.0,
) -> dict[str, Any]:
    """Compute balanced classification & false-alarm metrics (never accuracy alone)."""
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sensitivity = float(recall_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_scores)) if has_both else None
    pr_auc = float(average_precision_score(y_true, y_scores)) if has_both else None

    interictal_hours = (float(np.sum(y_true == 0)) * step_seconds) / 3600.0
    false_alarms_per_hour = float(fp / interictal_hours) if interictal_hours > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "sensitivity": round(sensitivity, 4),
        "recall": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "false_alarms_per_hour": round(false_alarms_per_hour, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _select_validation_threshold(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    """Select threshold on validation split maximizing F1-score."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.85, 14):
        preds = (val_scores >= thresh).astype(int)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def _patient_wise_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices strictly by patient/group into train, validation, and test sets."""
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(
            f"At least 3 distinct patients/groups are required for patient-independent "
            f"train/val/test splitting (found {len(unique_groups)})."
        )

    outer = GroupShuffleSplit(n_splits=50, test_size=0.25, random_state=42)
    for train_val_idx, test_idx in outer.split(X, y, groups):
        if len(np.unique(y[train_val_idx])) == 2 and len(np.unique(y[test_idx])) == 2:
            break
    else:
        raise ValueError("Could not find a patient-wise test split containing both classes.")

    inner = GroupShuffleSplit(n_splits=50, test_size=0.25, random_state=42)
    sub_X, sub_y, sub_groups = X[train_val_idx], y[train_val_idx], groups[train_val_idx]
    for tr_rel, val_rel in inner.split(sub_X, sub_y, sub_groups):
        if len(np.unique(sub_y[tr_rel])) == 2 and len(np.unique(sub_y[val_rel])) == 2:
            return train_val_idx[tr_rel], train_val_idx[val_rel], test_idx

    raise ValueError("Could not find a patient-wise validation split containing both classes.")


def train_and_evaluate_forecasting_models(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    prep_config: ForecastPreprocessingConfig | None = None,
    label_config: ForecastLabelConfig | None = None,
    dataset_info: dict[str, Any] | None = None,
    output_path: str | Path = DEFAULT_FORECAST_MODEL_PATH,
) -> dict[str, Any]:
    """Train baseline models, compare on patient-wise validation, evaluate on holdout test, and save."""
    p_cfg = prep_config or ForecastPreprocessingConfig()
    l_cfg = label_config or ForecastLabelConfig()

    train_idx, val_idx, test_idx = _patient_wise_train_val_test_split(X, y, groups)

    candidates = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=42,
        ),
    }

    comparison: dict[str, Any] = {}
    best_name = ""
    best_model = None
    best_val_metrics: dict[str, Any] = {}
    best_score = -1.0
    best_thresh = 0.5

    for name, clf in candidates.items():
        clf.fit(X[train_idx], y[train_idx])
        val_probs = clf.predict_proba(X[val_idx])[:, 1]
        thresh = _select_validation_threshold(y[val_idx], val_probs)
        val_metrics = compute_forecast_metrics(
            y[val_idx],
            val_probs,
            threshold=thresh,
            step_seconds=p_cfg.step_seconds,
        )
        comparison[name] = val_metrics

        selection_metric = (
            val_metrics["pr_auc"]
            if val_metrics["pr_auc"] is not None
            else val_metrics["f1_score"]
        )
        if selection_metric > best_score:
            best_score = selection_metric
            best_name = name
            best_model = clf
            best_val_metrics = val_metrics
            best_thresh = thresh

    assert best_model is not None
    test_probs = best_model.predict_proba(X[test_idx])[:, 1]
    test_metrics = compute_forecast_metrics(
        y[test_idx],
        test_probs,
        threshold=best_thresh,
        step_seconds=p_cfg.step_seconds,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    version = f"forecast-{best_name.lower()}-v1"
    bundle = {
        "model": best_model,
        "model_type": best_name,
        "version": version,
        "feature_names": list(FORECAST_FEATURE_NAMES),
        "sampling_frequency": p_cfg.target_sfreq,
        "window_duration": p_cfg.window_seconds,
        "window_step": p_cfg.step_seconds,
        "forecast_horizon": int(l_cfg.horizon_minutes),
        "sph_minutes": float(l_cfg.sph_minutes),
        "preprocessing_config": p_cfg.to_dict(),
        "threshold": best_thresh,
        "uncertain_margin": 0.10,
        "training_dataset": dataset_info or {},
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "model_comparison": comparison,
        "training_date": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, out_path)
    return {"model_path": str(out_path), "bundle": bundle}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train NeuroMitra 2-hour seizure forecasting model.")
    parser.add_argument("--data-dir", default=DEFAULT_CHBMIT_DIR, help="Path to CHB-MIT dataset directory")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_FORECAST_MODEL_PATH),
        help="Output path for trained forecasting bundle",
    )
    args = parser.parse_args(argv)

    X, y, groups, _meta, info = build_chbmit_forecasting_dataset(args.data_dir)
    result = train_and_evaluate_forecasting_models(
        X,
        y,
        groups,
        dataset_info=info,
        output_path=args.output,
    )
    print("Saved forecasting model to:", result["model_path"])
    print("Validation metrics:", result["bundle"]["validation_metrics"])
    print("Holdout test metrics:", result["bundle"]["test_metrics"])


if __name__ == "__main__":
    main()
