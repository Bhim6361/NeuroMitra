"""Definitions for the 120-minute early-warning task. All times in seconds.

t = prediction timestamp = end of the history window. Only data before t is used.

SPH  (prediction horizon)       : minimum alarm-to-onset gap, 120 min.
SOP  (seizure prediction period): onset is expected in [t+SPH, t+SPH+SOP].
Preictal (label 1)              : SPH <= onset - t <= SPH+SOP, for a leading seizure.
Interictal (label 0)            : history and t are >= INTERICTAL_GAP from every seizure.
Seizure exclusion               : ictal + POSTICTAL after offset (never used, never alarmed).
Everything else (label -1)      : ambiguous; not used for training.
Prediction window               : HISTORY of EEG ending at t, cut into EPOCH-long pieces.
"""
from dataclasses import dataclass, asdict

CHANNELS = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
            "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
            "FZ-CZ", "CZ-PZ")
BANDS = (("delta", .5, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, 45))


@dataclass(frozen=True)
class Config:
    sfreq: int = 256
    epoch: int = 30
    history: int = 600
    step: int = 300
    min_coverage: float = 0.9
    sph: int = 7200
    sop: int = 1800
    postictal: int = 14400
    interictal_gap: int = 14400
    alarm_k: int = 3          # alarm if k of the last n predictions exceed threshold
    alarm_n: int = 5

    def to_dict(self):
        return asdict(self)
