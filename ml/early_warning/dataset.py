"""Build (X, y, metadata) from a local CHB-MIT copy."""
from pathlib import Path
import numpy as np
from .annotations import SAME_SUBJECT, parse_summary
from .edf import open_edf, read_segment
from .features import EEGError, aggregate, epoch_features
from .labels import label_time, prediction_times, seizures_of


def case_rows(case_dir, cfg, log=print):
    case_dir = Path(case_dir)
    case = case_dir.name
    recs, warns = parse_summary(case_dir / f"{case}-summary.txt")
    for w in warns:
        log(w)
    # epoch features keyed by absolute end time; each file is read once
    cache = []
    for r in recs:
        try:
            raw = open_edf(case_dir / r.name)
            dur = raw.n_times / raw.info["sfreq"]
            for i in range(int(dur // cfg.epoch)):
                x, sf = read_segment(raw, i * cfg.epoch, (i + 1) * cfg.epoch)
                if np.median(x.std(1)) > .1:
                    cache.append((r.start + (i + 1) * cfg.epoch, epoch_features(x, sf, cfg)))
        except (EEGError, FileNotFoundError, OSError) as exc:
            log(f"skip {r.name}: {exc}")
    cache.sort(key=lambda c: c[0])
    ends = np.array([c[0] for c in cache])
    sz, rows = seizures_of(recs), []
    for t in prediction_times(recs, cfg):
        lo = np.searchsorted(ends, t - cfg.history + cfg.epoch)
        hi = np.searchsorted(ends, t, side="right")   # nothing ending after t
        try:
            v = aggregate([c[1] for c in cache[lo:hi]], cfg)
        except EEGError:
            continue
        lab, onset = label_time(t, sz, cfg)
        rows.append((v, lab, t, onset if onset is not None else np.nan, case))
    return rows


def build(root, cases, cfg, log=print):
    rows = []
    for c in cases:
        log(f"extracting {c}")
        rows += case_rows(Path(root) / c, cfg, log)
    if not rows:
        raise SystemExit("No usable windows extracted")
    v, y, t, onset, case = zip(*rows)
    case = np.array(case)
    return dict(X=np.array(v, dtype=np.float32), y=np.array(y), t=np.array(t, float),
                onset=np.array(onset, float), case=case,
                subject=np.array([SAME_SUBJECT.get(c, c) for c in case]))
