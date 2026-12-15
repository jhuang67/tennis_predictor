"""The gradient-boosted tree classifier and the evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES


def make_estimator(backend: str, seed: int = 7):
    """Create an untrained gradient-boosted tree classifier.

    "lightgbm": LightGBM (needs the OpenMP runtime; on macOS `brew install libomp`).
    "sklearn":  scikit-learn's HistGradientBoostingClassifier, the same histogram-based
                boosted-trees algorithm, with no extra system dependency.
    """
    if backend == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=seed, verbose=-1,
        )
    if backend == "sklearn":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=100,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
        )
    raise ValueError(f"unknown backend {backend!r}; use 'lightgbm' or 'sklearn'")


def fit(frame: pd.DataFrame, backend: str, seed: int = 7):
    est = make_estimator(backend, seed)
    est.fit(frame[FEATURE_NAMES], frame["label"])
    return est


def predict_proba(est, features: pd.DataFrame) -> np.ndarray:
    """P(player A wins) for each row."""
    return est.predict_proba(features[FEATURE_NAMES])[:, 1]


def swap_sides(features: pd.DataFrame) -> pd.DataFrame:
    """The same matches with A and B swapped (used to make predictions symmetric)."""
    out = features.copy()
    for name in FEATURE_NAMES:
        if name.endswith("_a") and name[:-2] + "_b" in features:
            out[name], out[name[:-2] + "_b"] = features[name[:-2] + "_b"], features[name]
    for name in ("elo_diff", "surface_elo_diff", "log_rank_diff", "serve_return_edge", "height_diff"):
        out[name] = -features[name]
    out["elo_prob"] = 1 - features["elo_prob"]
    return out


def predict_symmetric(est, features: pd.DataFrame) -> np.ndarray:
    """Average P(A beats B) and 1 - P(B beats A), so the order of the players never matters."""
    return 0.5 * (predict_proba(est, features) + 1 - predict_proba(est, swap_sides(features)))


# ---- metrics -------------------------------------------------------------------------------

def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p > 0.5) == (y == 1)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Group predictions into buckets and compare predicted vs actual win rate."""
    df = pd.DataFrame({"p": p, "y": y})
    df["bucket"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = df.groupby("bucket", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"),
                                                n=("y", "size"))
    return t.reset_index()
