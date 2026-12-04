"""python -m ml.early_warning.demo_model
Trains on random noise so the API and UI can be demonstrated. NOT a seizure predictor."""
import numpy as np
from .config import Config
from .features import feature_names
from .train import DEFAULT_OUT, train


def main(out=DEFAULT_OUT):
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")
    rng, cfg, n = np.random.default_rng(0), Config(), 60
    subj = np.repeat(["demoA", "demoB", "demoC"], n)
    y = np.tile(np.r_[np.zeros(n - 6, int), np.ones(6, int)], 3)
    t = np.tile(np.arange(n) * float(cfg.step), 3)
    onset = np.where(y == 1, (n - 1) * cfg.step + cfg.sph, np.nan)
    d = dict(X=rng.normal(size=(3 * n, len(feature_names()))).astype("float32"),
             y=y, t=t, onset=onset, case=subj, subject=subj)
    train(d, {s: [(n - 1) * cfg.step + cfg.sph] for s in ("demoA", "demoB", "demoC")}, cfg, "synthetic", out)
    print(f"Synthetic demo model written to {out}")


if __name__ == "__main__":
    main()
