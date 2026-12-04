"""Window-level and alarm/event-level metrics."""
import numpy as np
from scipy.stats import binom
from .labels import EXCLUDED, INTERICTAL, PREICTAL


def alarms(t, score, label, thr, cfg):
    """Causal k-of-n alarms for ONE case; silent for SOP after each alarm."""
    out, recent, last = [], [], -np.inf
    for ti, s, lab in zip(t, score, label):
        recent = [(a, b) for a, b in recent if ti - a < cfg.alarm_n * cfg.step]
        if lab == EXCLUDED:
            recent = []
            continue
        recent.append((ti, s >= thr))
        if sum(b for _, b in recent) >= cfg.alarm_k and ti - last >= cfg.sop:
            out.append(ti)
            last = ti
    return out


def _ratio(a, b):
    return float(a / b) if b else None


def evaluate(d, score, thr, cfg, onsets_by_case):
    """d: dataset dict; thr: scalar or per-row array; onsets_by_case: {case: all seizure onsets}."""
    thr = np.broadcast_to(thr, score.shape)
    m = np.isin(d["y"], (PREICTAL, INTERICTAL))
    y, p = d["y"][m] == 1, score[m] >= thr[m]
    tp, fp, tn, fn = (int(v.sum()) for v in (y & p, ~y & p, ~y & ~p, ~y & p))
    sens, prec = _ratio(tp, tp + fn), _ratio(tp, tp + fp)
    eligible, predicted, leads, false, hours = 0, 0, [], 0, 0.0
    for case in np.unique(d["case"]):
        i = np.where(d["case"] == case)[0]
        i = i[np.argsort(d["t"][i])]
        t, lab = d["t"][i], d["y"][i]
        al = alarms(t, score[i] - thr[i], lab, 0.0, cfg)
        pre = d["onset"][i][lab == PREICTAL]
        targets = [o for o in np.unique(pre) if (pre == o).sum() >= cfg.alarm_k]
        eligible += len(targets)
        for o in targets:
            hit = [a for a in al if cfg.sph <= o - a <= cfg.sph + cfg.sop]
            if hit:
                predicted += 1
                leads.append((o - min(hit)) / 60)
        false += sum(not any(cfg.sph <= o - a <= cfg.sph + cfg.sop for o in onsets_by_case[case]) for a in al)
        hours += ((lab != EXCLUDED) & (lab != PREICTAL)).sum() * cfg.step / 3600
    far = _ratio(false, hours)
    chance = None if far is None else float(1 - np.exp(-far * cfg.sop / 3600))
    pval = float(binom.sf(predicted - 1, eligible, chance)) if eligible and chance is not None else None
    return dict(
        windows=dict(tp=tp, fp=fp, tn=tn, fn=fn),
        sensitivity=sens, specificity=_ratio(tn, tn + fp), precision=prec,
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        eligible_seizures=eligible, predicted_seizures=predicted,
        event_sensitivity=_ratio(predicted, eligible),
        false_alarms=int(false), monitored_hours=round(hours, 1), false_alarms_per_hour=far,
        lead_time_minutes=[round(float(x), 1) for x in leads],
        chance_sensitivity=chance, p_value_vs_chance=pval)


def verdict(m, n_subjects):
    if m["eligible_seizures"] < 10 or n_subjects < 3:
        return False, (f"NOT DEMONSTRATED: only {m['eligible_seizures']} eligible held-out seizures from "
                       f"{n_subjects} subjects (this project requires >=10 from >=3).")
    if m["p_value_vs_chance"] is None or m["p_value_vs_chance"] >= .05:
        return False, "NOT DEMONSTRATED: not significantly better than a chance predictor."
    return True, ("Above chance on held-out subjects at a >=120 min horizon (research result only; "
                  "judge sensitivity and false-alarm rate separately).")
