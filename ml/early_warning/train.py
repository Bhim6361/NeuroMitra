"""python -m ml.early_warning.train --data /path/chbmit --cases chb01 chb02 ...
Leave-one-subject-out evaluation; threshold chosen on training subjects only."""
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from .annotations import parse_summary
from .config import Config
from .dataset import build
from .evaluate import evaluate, verdict
from .features import feature_names
from .labels import seizures_of

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "models" / "early_warning.joblib"


def forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                  class_weight="balanced_subsample", random_state=42, n_jobs=-1)


def fit(d, mask):
    m = mask & (d["y"] >= 0)
    if len(np.unique(d["y"][m])) < 2:
        raise SystemExit("A training split lacks preictal or interictal windows; add more cases.")
    return forest().fit(d["X"][m], d["y"][m])


def pick_threshold(d, mask):
    """Grouped inner CV on training subjects; maximise balanced accuracy."""
    idx = np.where(mask & (d["y"] >= 0))[0]
    g = d["subject"][idx]
    n = min(5, len(np.unique(g)))
    if n < 2:
        return 0.5
    oof, ok = np.zeros(len(idx)), np.zeros(len(idx), bool)
    for tr, te in GroupKFold(n).split(idx, groups=g):
        if len(np.unique(d["y"][idx[tr]])) < 2:
            continue
        clf = forest().fit(d["X"][idx[tr]], d["y"][idx[tr]])
        oof[te], ok[te] = clf.predict_proba(d["X"][idx[te]])[:, 1], True
    y, s = d["y"][idx][ok], oof[ok]
    if len(np.unique(y)) < 2:
        return 0.5
    grid = np.unique(np.quantile(s, np.linspace(.01, .99, 99)))
    return float(max(grid, key=lambda h: (s[y == 1] >= h).mean() + (s[y == 0] < h).mean()))


def train(d, onsets, cfg, source, out):
    subjects = np.unique(d["subject"])
    if len(subjects) < 2:
        raise SystemExit("Need at least 2 subjects for a held-out evaluation.")
    score, thr = np.zeros(len(d["y"])), np.zeros(len(d["y"]))
    for s in subjects:
        test = d["subject"] == s
        print(f"held-out subject {s}")
        clf = fit(d, ~test)
        score[test] = clf.predict_proba(d["X"][test])[:, 1]
        thr[test] = pick_threshold(d, ~test)
    metrics = evaluate(d, score, thr, cfg, onsets)
    n_sub = len(np.unique(d["subject"][d["y"] == 1]))
    ok, text = verdict(metrics, n_sub)
    everything = np.ones(len(d["y"]), bool)
    bundle = dict(model=fit(d, everything), threshold=pick_threshold(d, everything), config=cfg.to_dict(),
                  feature_names=feature_names(), data_source=source, subjects=subjects.tolist(),
                  metrics=metrics, validated=bool(ok and source == "chbmit"), verdict=text,
                  sklearn_version=sklearn.__version__,
                  trained_at=datetime.now(timezone.utc).isoformat())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    report = {k: v for k, v in bundle.items() if k not in ("model", "feature_names")}
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    cfg = Config()
    d = build(a.data, a.cases, cfg)
    onsets = {c: [o for o, _ in seizures_of(parse_summary(Path(a.data) / c / f"{c}-summary.txt")[0])]
              for c in a.cases}
    print(json.dumps(train(d, onsets, cfg, "chbmit", a.out), indent=2))


if __name__ == "__main__":
    main()
