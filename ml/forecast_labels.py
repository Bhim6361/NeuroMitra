"""Leak-free 2-hour-ahead (120-minute) seizure forecasting label generation.

Temporal relationship for each analysis window ending at time t_end (seconds):
- Future prediction interval: (t_end + sph_seconds, t_end + sph_seconds + horizon_seconds]
  where horizon_seconds = 120 * 60 (7200s) and sph_seconds is the Seizure Prediction Horizon
  (default 300s = 5 minutes, ensuring predictions occur strictly before seizure onset).
- Excluded intervals (label = None, never included in train/val/test):
  1. Ictal intervals: [seizure_start, seizure_end]
  2. Postictal exclusion intervals: (seizure_end, seizure_end + postictal_seconds]
  3. Ambiguous buffer intervals: windows neither clearly preictal nor far enough into
     the interictal baseline (within interictal_margin_seconds of any seizure).
- Positive (PREICTAL = 1):
  Window ends strictly before seizure onset (t_end <= seizure_start - sph_seconds) AND
  seizure_start falls inside (t_end + sph_seconds, t_end + sph_seconds + horizon_seconds].
- Negative (INTERICTAL = 0):
  Window does not overlap any ictal/postictal interval AND its entire future horizon
  plus safety margin is seizure-free (no seizure within [t_start - postictal_seconds,
  t_end + interictal_margin_seconds]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

LABEL_INTERICTAL = 0
LABEL_PREICTAL = 1


@dataclass(frozen=True)
class SeizureEvent:
    """Annotated seizure event in recording-relative or continuous timeline seconds."""

    start_sec: float
    end_sec: float
    patient_id: str | None = None
    recording_id: str | None = None

    def __post_init__(self) -> None:
        if self.end_sec < self.start_sec:
            raise ValueError(
                f"SeizureEvent end_sec ({self.end_sec}) must be >= start_sec ({self.start_sec})."
            )


@dataclass(frozen=True)
class ForecastLabelConfig:
    """Configuration for 120-minute-ahead seizure forecasting label generation."""

    horizon_minutes: float = 120.0
    sph_minutes: float = 5.0
    postictal_minutes: float = 30.0
    interictal_margin_minutes: float = 240.0

    def __post_init__(self) -> None:
        if self.horizon_minutes <= 0:
            raise ValueError("horizon_minutes must be positive.")
        if self.sph_minutes < 0:
            raise ValueError("sph_minutes must be >= 0.")
        if self.postictal_minutes < 0:
            raise ValueError("postictal_minutes must be >= 0.")
        if self.interictal_margin_minutes < self.horizon_minutes + self.sph_minutes:
            raise ValueError(
                "interictal_margin_minutes must be >= horizon_minutes + sph_minutes "
                "to prevent preictal/interictal overlap."
            )

    @property
    def horizon_sec(self) -> float:
        return self.horizon_minutes * 60.0

    @property
    def sph_sec(self) -> float:
        return self.sph_minutes * 60.0

    @property
    def postictal_sec(self) -> float:
        return self.postictal_minutes * 60.0

    @property
    def interictal_margin_sec(self) -> float:
        return self.interictal_margin_minutes * 60.0


def merge_overlapping_seizures(events: Sequence[SeizureEvent]) -> list[SeizureEvent]:
    """Sort and merge overlapping or adjacent seizure events on the same timeline."""
    if not events:
        return []
    ordered = sorted(events, key=lambda e: (e.start_sec, e.end_sec))
    merged: list[SeizureEvent] = [ordered[0]]
    for ev in ordered[1:]:
        prev = merged[-1]
        if ev.start_sec <= prev.end_sec:
            merged[-1] = SeizureEvent(
                start_sec=prev.start_sec,
                end_sec=max(prev.end_sec, ev.end_sec),
                patient_id=prev.patient_id or ev.patient_id,
                recording_id=prev.recording_id or ev.recording_id,
            )
        else:
            merged.append(ev)
    return merged


def label_forecast_window(
    window_start_sec: float,
    window_end_sec: float,
    seizures: Sequence[SeizureEvent],
    config: ForecastLabelConfig | None = None,
) -> int | None:
    """Assign 1 (PREICTAL), 0 (INTERICTAL), or None (EXCLUDED) for a single EEG window.

    Uses ONLY the window bounds [window_start_sec, window_end_sec] and ground-truth
    seizure timestamps to compute the training/evaluation label; never exposes future
    EEG data to features.
    """
    if window_end_sec <= window_start_sec:
        raise ValueError("window_end_sec must be > window_start_sec.")

    cfg = config or ForecastLabelConfig()
    merged = merge_overlapping_seizures(seizures)

    # 1. Exclude any window overlapping an ictal or postictal interval
    for sz in merged:
        if window_end_sec > sz.start_sec and window_start_sec < (sz.end_sec + cfg.postictal_sec):
            return None

    # 2. Check if any seizure onset falls in the future 120-minute prediction interval
    pred_start = window_end_sec + cfg.sph_sec
    pred_end = pred_start + cfg.horizon_sec
    for sz in merged:
        if pred_start < sz.start_sec <= pred_end:
            return LABEL_PREICTAL

    # 3. Exclude windows inside the SPH or ambiguous pre-seizure margin
    for sz in merged:
        if window_end_sec < sz.start_sec <= (window_end_sec + cfg.interictal_margin_sec):
            return None

    return LABEL_INTERICTAL


def generate_window_labels(
    windows: Sequence[tuple[float, float]],
    seizures: Sequence[SeizureEvent],
    config: ForecastLabelConfig | None = None,
) -> list[int | None]:
    """Generate forecasting labels for a sequence of (start_sec, end_sec) windows."""
    cfg = config or ForecastLabelConfig()
    merged = merge_overlapping_seizures(seizures)
    return [label_forecast_window(start, end, merged, cfg) for start, end in windows]
