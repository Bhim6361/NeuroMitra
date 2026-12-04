import numpy as np
import pytest
from ml.early_warning.annotations import Recording, parse_summary
from ml.early_warning.config import CHANNELS, Config
from ml.early_warning.evaluate import alarms, verdict
from ml.early_warning.features import EEGError, feature_names, history_vector, pick_channels
from ml.early_warning.inference import ModelUnavailable, load_bundle, predict_array
from ml.early_warning.labels import (AMBIGUOUS, EXCLUDED, INTERICTAL, PREICTAL, eligible_seizures,
                                     label_time, prediction_times)

cfg = Config()


def test_labels():
    sz = [(100000, 100060)]
    lab = lambda before: label_time(100000 - before, sz, cfg)[0]
    assert lab(7200) == lab(9000) == PREICTAL
    assert lab(7199) == lab(9001) == AMBIGUOUS
    assert lab(14400) == INTERICTAL
    assert label_time(100030, sz, cfg)[0] == EXCLUDED
    assert label_time(100060 + cfg.postictal + cfg.history + cfg.interictal_gap, sz, cfg)[0] == INTERICTAL


def test_non_leading_seizure_is_not_a_target():
    sz = [(90000, 90060), (100000, 100060)]
    assert label_time(100000 - 8000, sz, cfg)[0] != PREICTAL


def test_eligibility_needs_recorded_history():
    assert eligible_seizures([Recording("a", 0, 20000, [(15000, 15060)])], cfg) == [15000]
    assert eligible_seizures([Recording("a", 0, 3600, [(3000, 3060)])], cfg) == []
    assert min(prediction_times([Recording("a", 0, 3600)], cfg)) == cfg.history


def test_summary_midnight(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("File Name: a.edf\nFile Start Time: 23:00:00\nFile End Time: 24:00:00\n"
                 "Number of Seizures in File: 0\n\nFile Name: b.edf\nFile Start Time: 00:00:10\n"
                 "File End Time: 1:00:10\nNumber of Seizures in File: 1\n"
                 "Seizure 1 Start Time: 100 seconds\nSeizure 1 End Time: 140 seconds\n")
    r, _ = parse_summary(p)
    assert r[0].end - r[0].start == 3600
    assert r[1].start - r[0].end == 10
    assert r[1].seizures == [(r[1].start + 100, r[1].start + 140)]


def test_channels():
    names = list(CHANNELS)
    names[names.index("T8-P8")] = "T8-P8-0"
    data = np.arange(18)[:, None] * np.ones((18, 3))
    assert (pick_channels(data[::-1], names[::-1]) == data).all()
    with pytest.raises(EEGError):
        pick_channels(data[:-1], names[:-1])


def test_features_fixed_size_and_causal_window():
    x = np.random.default_rng(1).normal(0, 20, (18, 256 * 900))
    a = history_vector(x, 256, cfg)
    assert a.shape == (len(feature_names()),)
    x[:, :256 * 300] = 999  # older than the history window
    assert np.allclose(a, history_vector(x, 256, cfg))
    with pytest.raises(EEGError):
        history_vector(x[:, :256 * 60], 256, cfg)


def test_alarm_logic_and_verdict():
    t = np.arange(10) * 300.0
    assert alarms(t, np.ones(10), np.zeros(10), .5, cfg) == [600.0, 2400.0]
    assert not verdict(dict(eligible_seizures=3, p_value_vs_chance=.001), 5)[0]


def test_demo_model_gate_and_prediction(tmp_path, monkeypatch):
    from ml.early_warning.demo_model import main
    with pytest.raises(ModelUnavailable):
        load_bundle(tmp_path / "none.joblib")
    out = tmp_path / "m.joblib"
    main(out)
    monkeypatch.delenv("NEUROMITRA_EW_ALLOW_DEMO", raising=False)
    with pytest.raises(ModelUnavailable):
        load_bundle(out)
    monkeypatch.setenv("NEUROMITRA_EW_ALLOW_DEMO", "1")
    x = np.random.default_rng(2).normal(0, 20, (18, 256 * 600))
    r = predict_array(x, 256, load_bundle(out))
    assert r["success"] and r["demo_model"] and not r["validated"] and 0 <= r["risk_score"] <= 1


def test_training_pipeline_with_fake_edf(tmp_path, monkeypatch):
    """Covers summary -> windows -> held-out evaluation without MNE (EDF reader is faked)."""
    from ml.early_warning import dataset, train
    from ml.early_warning.annotations import parse_summary
    from ml.early_warning.labels import seizures_of
    small = Config(sfreq=128, epoch=60, history=600, step=600)

    class Raw:
        info, n_times, ch_names = {"sfreq": 128}, 128 * 3600 * 8, list(CHANNELS)

    monkeypatch.setattr(dataset, "open_edf", lambda p: Raw())
    monkeypatch.setattr(dataset, "read_segment",
                        lambda raw, a, b: (np.random.default_rng(int(a)).normal(0, 20, (18, int(128 * (b - a)))), 128))
    for c in ("chb91", "chb92"):
        (tmp_path / c).mkdir()
        (tmp_path / c / f"{c}-summary.txt").write_text(
            "File Name: x.edf\nFile Start Time: 00:00:00\nFile End Time: 8:00:00\n"
            "Number of Seizures in File: 1\nSeizure Start Time: 25000 seconds\nSeizure End Time: 25060 seconds\n")
    d = dataset.build(tmp_path, ["chb91", "chb92"], small, log=lambda m: None)
    assert (d["y"] == 1).any() and (d["y"] == 0).any()
    onsets = {c: [o for o, _ in seizures_of(parse_summary(tmp_path / c / f"{c}-summary.txt")[0])]
              for c in ("chb91", "chb92")}
    rep = train.train(d, onsets, small, "synthetic", tmp_path / "m.joblib")
    assert rep["metrics"]["eligible_seizures"] == 2 and not rep["validated"]
