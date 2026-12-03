import os
import re
import glob
import numpy as np
import mne
import joblib

from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    classification_report, precision_recall_curve,
    average_precision_score, roc_auc_score, recall_score
)

DATA = os.path.expanduser("~/NeuroMitra/physionet.org/files/chbmit/1.0.0")
CACHE = "ml/features_cache.npz"

WINDOW = 4
STEP = 2
NORMAL_SKIP = 10
EPS = 1e-12
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]


def read_annotations(summary):
    annotations = {}
    with open(summary, encoding="latin-1") as f:
        content = f.read()
    for block in re.split(r"(?=File Name:)", content):
        name = re.search(r"File Name:\s*(\S+)", block)
        if not name:
            continue
        starts = re.findall(r"Seizure(?:\s+\d+)? Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure(?:\s+\d+)? End Time:\s*(\d+)", block)
        annotations[name.group(1)] = [(int(a), int(b)) for a, b in zip(starts, ends)]
    return annotations


def trapz(y, x):
    return (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(y, x, axis=1)


def extract_features(segment, sfreq):
    std = np.std(segment, axis=1)
    peak = np.ptp(segment, axis=1)
    line_length = np.mean(np.abs(np.diff(segment, axis=1)), axis=1)

    feats = []
    # median = global activity, max = focal activity on any channel
    for arr in (std, peak, line_length):
        feats += [np.median(arr), np.max(arr)]

    freqs, power = welch(
        segment, fs=sfreq, axis=1,
        nperseg=min(segment.shape[1], int(sfreq * 2))
    )
    total_mask = (freqs >= 0.5) & (freqs < 45)
    total = trapz(power[:, total_mask], freqs[total_mask]) + EPS

    for low, high in BANDS:
        mask = (freqs >= low) & (freqs < high)
        bp = trapz(power[:, mask], freqs[mask]) + EPS
        rel = bp / total
        feats += [np.median(np.log10(bp)), np.median(rel), np.max(rel)]

    return feats


FEATURE_NAMES = (
    [f"{n}_{s}" for n in ("std", "peak", "line_length") for s in ("med", "max")]
    + [f"{b}_{s}" for b in BAND_NAMES for s in ("logpow_med", "rel_med", "rel_max")]
)


def build_dataset():
    X, y, groups = [], [], []
    for patient_path in sorted(glob.glob(DATA + "/chb*")):
        if not os.path.isdir(patient_path):
            continue
        patient = os.path.basename(patient_path)
        # chb21 is the same subject as chb01 -> same group to avoid leakage
        group = "chb01" if patient == "chb21" else patient

        summaries = glob.glob(patient_path + "/*-summary.txt")
        if not summaries:
            print("Skipping: no summary:", patient)
            continue
        annotations = read_annotations(summaries[0])

        for filename, seizures in annotations.items():
            filepath = os.path.join(patient_path, filename)
            if not os.path.isfile(filepath):
                continue
            print("Processing:", patient, filename)
            try:
                raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
                raw.pick("eeg")
                raw.resample(128, verbose=False)
                signal = raw.get_data()
                sfreq = raw.info["sfreq"]
                window, step = int(WINDOW * sfreq), int(STEP * sfreq)

                for start in range(0, signal.shape[1] - window + 1, step):
                    s_sec, e_sec = start / sfreq, (start + window) / sfreq
                    label = int(any(s_sec < se and e_sec > ss for ss, se in seizures))
                    if label == 0 and (start // step) % NORMAL_SKIP != 0:
                        continue
                    segment = signal[:, start:start + window]
                    if not np.isfinite(segment).all():
                        continue
                    X.append(extract_features(segment, sfreq))
                    y.append(label)
                    groups.append(group)
                del raw, signal
            except Exception as error:
                print("ERROR:", filepath, error)

    return (np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(groups))


os.makedirs("ml", exist_ok=True)

if os.path.exists(CACHE):
    d = np.load(CACHE, allow_pickle=True)
    X, y, groups = d["X"], d["y"], d["groups"]
    print("Loaded cached features:", X.shape)
else:
    X, y, groups = build_dataset()
    np.savez(CACHE, X=X, y=y, groups=groups)

print("\n========== DATASET SUMMARY ==========")
print("Patients:", len(np.unique(groups)))
print("Feature shape:", X.shape)
print("Normal windows:", int(np.sum(y == 0)))
print("Seizure windows:", int(np.sum(y == 1)))
if len(np.unique(y)) != 2:
    raise ValueError("Both seizure and normal samples are required.")


def make_model():
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )


# ---- Patient-wise cross-validation: every patient is tested exactly once ----
n_splits = min(5, len(np.unique(groups)))
oof_prob = np.zeros(len(y))
for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups), 1):
    m = make_model().fit(X[tr], y[tr])
    oof_prob[te] = m.predict_proba(X[te])[:, 1]
    print(f"Fold {fold}: test patients = {sorted(set(groups[te]))}")

print("\nROC-AUC:", round(roc_auc_score(y, oof_prob), 4))
print("PR-AUC :", round(average_precision_score(y, oof_prob), 4))

# ---- Threshold tuning (F2 favors recall over precision) ----
prec, rec, thr = precision_recall_curve(y, oof_prob)
f2 = 5 * prec * rec / (4 * prec + rec + EPS)
best = int(np.argmax(f2[:-1]))
threshold = float(thr[best])
print(f"\nBest threshold (F2): {threshold:.3f}")

for name, t in [("Default 0.5", 0.5), ("Tuned", threshold)]:
    pred = (oof_prob >= t).astype(int)
    print(f"\n--- {name} threshold ({t:.3f}) ---")
    print(classification_report(y, pred, zero_division=0))

# ---- Per-patient seizure recall (shows how uneven performance is) ----
print("Per-patient seizure recall (tuned threshold):")
pred = (oof_prob >= threshold).astype(int)
for g in np.unique(groups):
    mask = (groups == g) & (y == 1)
    if mask.sum():
        print(f"  {g}: {recall_score(y[mask], pred[mask]):.2f}  ({mask.sum()} seizure windows)")

# ---- Final model on all data ----
final = make_model().fit(X, y)
joblib.dump({
    "model": final,
    "threshold": threshold,          # use: proba >= threshold
    "window_seconds": WINDOW,
    "step_seconds": STEP,
    "feature_names": FEATURE_NAMES,
    "sampling_frequency": 128,
}, "ml/seizure_model.pkl")
print("\nSUCCESS: ml/seizure_model.pkl saved!")
