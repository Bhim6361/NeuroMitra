"""EDF reading via MNE (already a project dependency)."""
from .features import EEGError, pick_channels


def open_edf(path):
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError("mne is not installed") from exc
    try:
        return mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    except Exception as exc:
        raise EEGError("File is not a readable EDF recording") from exc


def read_segment(raw, t0, t1):
    """Return (channel-ordered microvolt array, sfreq) for [t0, t1) seconds."""
    sf = raw.info["sfreq"]
    data = raw.get_data(start=int(round(t0 * sf)), stop=int(round(t1 * sf))) * 1e6
    return pick_channels(data, raw.ch_names), sf
