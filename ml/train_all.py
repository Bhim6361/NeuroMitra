
import os
import re
import glob
import numpy as np
import mne
import joblib

from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, accuracy_score

DATA = os.path.expanduser(
    "~/NeuroMitra/physionet.org/files/chbmit/1.0.0"
)

WINDOW = 4
STEP = 2
NORMAL_SKIP = 10

X, y, groups = [], [], []

def read_annotations(summary):
    annotations = {}

    with open(summary, encoding="latin-1") as f:
        content = f.read()

    blocks = re.split(r"(?=File Name:)", content)

    for block in blocks:
        name = re.search(r"File Name:\s*(\S+)", block)
        if not name:
            continue

        starts = re.findall(
            r"Seizure(?:\s+\d+)? Start Time:\s*(\d+)",
            block
        )
        ends = re.findall(
            r"Seizure(?:\s+\d+)? End Time:\s*(\d+)",
            block
        )

        annotations[name.group(1)] = [
            (int(a), int(b))
            for a, b in zip(starts, ends)
        ]

    return annotations


def extract_features(segment, sfreq):
    # Fixed-size features, independent of channel count
    std = np.std(segment, axis=1)
    mean_abs = np.mean(np.abs(segment), axis=1)
    peak = np.ptp(segment, axis=1)
    line_length = np.mean(
        np.abs(np.diff(segment, axis=1)), axis=1
    )

    freqs, power = welch(
        segment, fs=sfreq, axis=1, nperseg=min(
            segment.shape[1], int(sfreq * 2)
        )
    )

    bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]

    band_features = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        band_features.append(
            np.mean(np.trapezoid(power[:, mask], freqs[mask], axis=1))
            if np.sum(mask) >= 2 else 0.0
        )

    return [
        np.median(std),
        np.median(mean_abs),
        np.median(peak),
        np.median(line_length),
        *band_features
    ]


patient_count = 0
recording_count = 0

for patient_path in sorted(glob.glob(DATA + "/chb*")):

    if not os.path.isdir(patient_path):
        continue

    patient = os.path.basename(patient_path)
    summaries = glob.glob(patient_path + "/*-summary.txt")

    if not summaries:
        print("Skipping: no summary:", patient)
        continue

    annotations = read_annotations(summaries[0])
    patient_count += 1

    for filename, seizures in annotations.items():

        filepath = os.path.join(patient_path, filename)

        if not os.path.isfile(filepath):
            continue

        print("Processing:", patient, filename)

        try:
            raw = mne.io.read_raw_edf(
                filepath, preload=True, verbose=False
            )
            raw.pick("eeg")
            raw.resample(128, verbose=False)

            signal = raw.get_data()
            sfreq = raw.info["sfreq"]

            window = int(WINDOW * sfreq)
            step = int(STEP * sfreq)

            for start in range(0, signal.shape[1] - window + 1, step):
                end = start + window

                start_sec = start / sfreq
                end_sec = end / sfreq

                label = int(any(
                    start_sec < seizure_end
                    and end_sec > seizure_start
                    for seizure_start, seizure_end in seizures
                ))

                # Reduce normal samples, retain every seizure window
                if label == 0 and (start // step) % NORMAL_SKIP != 0:
                    continue

                segment = signal[:, start:end]

                if not np.isfinite(segment).all():
                    continue

                X.append(extract_features(segment, sfreq))
                y.append(label)
                groups.append(patient)

            recording_count += 1
            del raw, signal

        except Exception as error:
            print("ERROR:", filepath, error)

print("\n========== DATASET SUMMARY ==========")
print("Patients processed:", patient_count)
print("Recordings processed:", recording_count)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
groups = np.asarray(groups)

print("Feature shape:", X.shape)
print("Normal windows:", np.sum(y == 0))
print("Seizure windows:", np.sum(y == 1))

if len(np.unique(y)) != 2:
    raise ValueError("Both seizure and normal samples are required.")

# Patient-wise split: no patient appears in both sets
splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.25,
    random_state=42
)

for train_idx, test_idx in splitter.split(X, y, groups):
    if (len(np.unique(y[train_idx])) == 2 and
            len(np.unique(y[test_idx])) == 2):
        break
else:
    raise ValueError(
        "Could not find a patient-wise split containing both classes."
    )

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")
model.fit(X[train_idx], y[train_idx])

predictions = model.predict(X[test_idx])

print("\nAccuracy:", accuracy_score(y[test_idx], predictions))
print(classification_report(
    y[test_idx], predictions, zero_division=0
))

os.makedirs("ml", exist_ok=True)

joblib.dump({
    "model": model,
    "window_seconds": WINDOW,
    "feature_names": [
        "std", "mean_abs", "peak", "line_length",
        "delta", "theta", "alpha", "beta", "gamma"
    ],
    "sampling_frequency": 128
}, "ml/seizure_model.pkl")

print("\nSUCCESS: ml/seizure_model.pkl saved!")
