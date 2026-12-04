"""Features shared by training and inference. Input signals are in microvolts."""
import re
from math import gcd
import numpy as np
from scipy.signal import resample_poly, welch
from .config import BANDS, CHANNELS

BASE = ("mean", "std", "var", "rms", "line_length") + tuple(f"{b[0]}_logpow" for b in BANDS)
AGG = ("avg", "sd", "slope")


class EEGError(ValueError):
    """Invalid or unusable EEG input."""


def feature_names():
    return [f"{c}|{f}|{a}" for a in AGG for c in CHANNELS for f in BASE]


def pick_channels(data, names):
    """Reorder to CHANNELS. Handles MNE's '-0'/'-1' suffix on duplicated CHB-MIT labels."""
    index = {}
    for i, n in enumerate(names):
        key = re.sub(r"-[01]$", "", n.upper().replace("EEG ", "").replace(" ", ""))
        index.setdefault(key, i)
    missing = [c for c in CHANNELS if c not in index]
    if missing:
        raise EEGError(f"Missing required channels: {', '.join(missing)}")
    return data[[index[c] for c in CHANNELS]]


def epoch_features(x, sfreq, cfg):
    """(n_channels, n_samples) -> (n_channels, len(BASE))."""
    if not np.isfinite(x).all():
        raise EEGError("EEG contains NaN or infinite samples")
    sfreq = int(round(sfreq))
    if sfreq < 100:
        raise EEGError("Sampling rate must be at least 100 Hz")
    if sfreq != cfg.sfreq:
        g = gcd(sfreq, cfg.sfreq)
        x = resample_poly(x, cfg.sfreq // g, sfreq // g, axis=1)
    mean = x.mean(1)
    c = x - mean[:, None]
    f, p = welch(c, cfg.sfreq, nperseg=cfg.sfreq * 4, axis=1)
    bands = [np.log10(p[:, (f >= lo) & (f < hi)].sum(1) * (f[1] - f[0]) + 1e-12) for _, lo, hi in BANDS]
    return np.stack([mean, c.std(1), c.var(1), np.sqrt((x ** 2).mean(1)),
                     np.abs(np.diff(x, axis=1)).mean(1), *bands], axis=1)


def aggregate(epochs, cfg):
    """List of epoch feature arrays (oldest first) -> one fixed-length vector."""
    need = int(np.ceil(cfg.min_coverage * cfg.history / cfg.epoch))
    if len(epochs) < need:
        raise EEGError(f"Need at least {need * cfg.epoch} s of usable EEG, got {len(epochs) * cfg.epoch} s")
    a = np.stack(epochs)
    pos = np.linspace(-.5, .5, len(a))
    slope = np.tensordot(pos, a - a.mean(0), 1) / (pos ** 2).sum()
    return np.concatenate([a.mean(0).ravel(), a.std(0).ravel(), slope.ravel()])


def history_vector(data, sfreq, cfg):
    """Feature vector from the LAST cfg.history seconds of a channel-ordered array."""
    n = int(round(cfg.epoch * sfreq))
    data = data[:, -int(round(cfg.history * sfreq)):]
    starts = range(data.shape[1] % n, data.shape[1] - n + 1, n)
    eps = [data[:, i:i + n] for i in starts]
    # drop flat (disconnected) epochs
    return aggregate([epoch_features(e, sfreq, cfg) for e in eps if np.median(e.std(1)) > .1], cfg)
