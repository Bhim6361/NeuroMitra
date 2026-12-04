"""Parse CHB-MIT chbNN-summary.txt into a per-case timeline."""
import re
from dataclasses import dataclass, field
from pathlib import Path

# chb21 is a later recording of the chb01 subject: never split them across train/test.
SAME_SUBJECT = {"chb21": "chb01"}


@dataclass
class Recording:
    name: str
    start: float
    end: float
    seizures: list = field(default_factory=list)  # absolute (onset, offset)


def _clock(s):
    h, m, sec = (int(x) for x in s.split(":"))
    return (h % 24) * 3600 + m * 60 + sec


def parse_summary(path):
    """Return (recordings, warnings). Clock times are made monotonic across midnight.
    Limitation: an unrecorded gap longer than 24 h cannot be detected from clock times."""
    recs, warnings, prev_end, day = [], [], None, 0
    for block in re.split(r"(?=File Name:)", Path(path).read_text(errors="replace"))[1:]:
        name = re.search(r"File Name:\s*(\S+)", block).group(1)
        s = re.search(r"File Start Time:\s*([\d:]+)", block)
        e = re.search(r"File End Time:\s*([\d:]+)", block)
        if not (s and e):
            warnings.append(f"{name}: no clock times, skipped")
            continue
        start, end = _clock(s.group(1)) + day, _clock(e.group(1)) + day
        while prev_end is not None and start < prev_end - 60:
            start, end, day = start + 86400, end + 86400, day + 86400
        if end <= start:  # file itself crosses midnight
            end, day = end + 86400, day + 86400
        prev_end = end
        on = re.findall(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", block)
        off = re.findall(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", block)
        n = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        if len(on) != len(off) or (n and int(n.group(1)) != len(on)):
            raise ValueError(f"{name}: inconsistent seizure annotations")
        recs.append(Recording(name, start, end, [(start + int(a), start + int(b)) for a, b in zip(on, off)]))
    return recs, warnings
