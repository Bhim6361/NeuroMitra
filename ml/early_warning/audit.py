"""python -m ml.early_warning.audit /path/chbmit   (needs only the *-summary.txt files)
Counts the seizures that can actually test a 120-minute horizon."""
import sys
from pathlib import Path
from .annotations import parse_summary
from .config import Config
from .labels import INTERICTAL, eligible_seizures, label_time, prediction_times, seizures_of


def main(root):
    cfg, total, elig = Config(), 0, 0
    files = sorted(Path(root).rglob("chb*-summary.txt"))
    if not files:
        raise SystemExit("No chbNN-summary.txt files found")
    print("case   seizures  eligible  interictal_hours")
    for f in files:
        recs, _ = parse_summary(f)
        sz = seizures_of(recs)
        e = eligible_seizures(recs, cfg)
        inter = sum(label_time(t, sz, cfg)[0] == INTERICTAL for t in prediction_times(recs, cfg))
        print(f"{f.name[:5]}  {len(sz):8d}  {len(e):8d}  {inter * cfg.step / 3600:16.1f}")
        total, elig = total + len(sz), elig + len(e)
    print(f"TOTAL  {total:8d}  {elig:8d}")


if __name__ == "__main__":
    main(sys.argv[1])
