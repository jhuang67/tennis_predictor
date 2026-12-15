"""Walk-forward backtesting: for each test year, train only on the past, then predict that year."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import model
from .config import BacktestConfig


def training_years(test_year: int, cfg: BacktestConfig) -> range:
    """Which years the model may learn from when predicting `test_year`."""
    if cfg.window == "expanding":
        start = cfg.train_start_year
    else:  # sliding
        start = max(cfg.train_start_year, test_year - cfg.window_years)
    return range(start, test_year)


def rank_baseline(frame: pd.DataFrame) -> np.ndarray:
    """Baseline 1: the higher-ranked player wins (unranked counts as rank 5000).

    Gives a hard 0/1 pick, so we only score it on accuracy.
    """
    ra = frame["rank_a"].fillna(5000).to_numpy()
    rb = frame["rank_b"].fillna(5000).to_numpy()
    return np.where(ra < rb, 1.0, np.where(ra > rb, 0.0, 0.5))


def score(y: np.ndarray, p: np.ndarray) -> dict:
    return {"accuracy": model.accuracy(y, p), "log_loss": model.log_loss(y, p),
            "brier": model.brier(y, p)}


def run(frame: pd.DataFrame, cfg: BacktestConfig, last_test_year: int | None = None):
    """Returns (per-year results table, out-of-sample predictions for every test match)."""
    last_test_year = last_test_year or int(frame["year"].max())
    results, predictions = [], []
    for test_year in range(cfg.first_test_year, last_test_year + 1):
        years = training_years(test_year, cfg)
        train = frame[frame["year"].isin(years)]
        test = frame[frame["year"] == test_year]
        if train.empty or test.empty:
            continue
        est = model.fit(train, cfg.backend, cfg.seed)
        p = model.predict_symmetric(est, test)
        y = test["label"].to_numpy()

        m = score(y, p)
        elo = score(y, test["elo_prob"].to_numpy())
        results.append({
            "test_year": test_year, "train_years": f"{years.start}-{years.stop - 1}",
            "n_train": len(train), "n_test": len(test),
            **{f"model_{k}": v for k, v in m.items()},
            "rank_baseline_accuracy": model.accuracy(y, rank_baseline(test)),
            **{f"elo_{k}": v for k, v in elo.items()},
        })
        predictions.append(test.assign(prob_a=p))
        print(f"{test_year}: model acc {m['accuracy']:.3f} log loss {m['log_loss']:.4f} | "
              f"rank acc {results[-1]['rank_baseline_accuracy']:.3f} | "
              f"elo log loss {elo['log_loss']:.4f}")
    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True)


def summarize(results: pd.DataFrame) -> dict:
    """Averages over all test years, weighted by number of test matches."""
    w = results["n_test"]
    cols = [c for c in results.columns if c.startswith(("model_", "rank_", "elo_"))]
    return {c: float(np.average(results[c], weights=w)) for c in cols} | {"n_test": int(w.sum())}
