"""Prediction timestamps and labels."""
EXCLUDED, AMBIGUOUS, INTERICTAL, PREICTAL = -2, -1, 0, 1


def coverage(recs, a, b):
    return sum(max(0, min(r.end, b) - max(r.start, a)) for r in recs) / (b - a)


def seizures_of(recs):
    return sorted(s for r in recs for s in r.seizures)


def is_leading(onset, seizures, cfg):
    return all(not (on < onset and onset - off < cfg.postictal) for on, off in seizures)


def label_time(t, seizures, cfg):
    """Return (label, onset_of_target_seizure_or_None)."""
    h0 = t - cfg.history
    if any(h0 < off + cfg.postictal and t > on for on, off in seizures):
        return EXCLUDED, None
    upcoming = [on for on, _ in seizures if on >= t]
    if upcoming:
        nxt = min(upcoming)
        if cfg.sph <= nxt - t <= cfg.sph + cfg.sop and is_leading(nxt, seizures, cfg):
            return PREICTAL, nxt
    if all(t <= on - cfg.interictal_gap or h0 >= off + cfg.interictal_gap for on, off in seizures):
        return INTERICTAL, None
    return AMBIGUOUS, None


def prediction_times(recs, cfg):
    """Times with enough recorded history. Uses past coverage only."""
    if not recs:
        return []
    t, out = recs[0].start + cfg.history, []
    while t <= recs[-1].end:
        if coverage(recs, t - cfg.history, t) >= cfg.min_coverage:
            out.append(t)
        t += cfg.step
    return out


def eligible_seizures(recs, cfg):
    """Leading seizures with enough preictal predictions to raise a k-of-n alarm."""
    sz, count = seizures_of(recs), {}
    for t in prediction_times(recs, cfg):
        lab, onset = label_time(t, sz, cfg)
        if lab == PREICTAL:
            count[onset] = count.get(onset, 0) + 1
    return [on for on, c in sorted(count.items()) if c >= cfg.alarm_k]
