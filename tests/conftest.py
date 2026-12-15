"""Synthetic tennis data so tests run in seconds without downloading anything."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tennis_predictor import config, data, pipeline

N_PLAYERS = 40


def make_raw_matches(n_years: int = 4, per_year: int = 600, seed: int = 0) -> pd.DataFrame:
    """Players have a hidden skill; the stronger player usually wins."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 1, N_PLAYERS)
    rows = []
    for year in range(2010, 2010 + n_years):
        for i in range(per_year):
            a, b = rng.choice(N_PLAYERS, 2, replace=False)
            a_wins = rng.random() < 1 / (1 + np.exp(-(skill[a] - skill[b])))
            w, lo = (a, b) if a_wins else (b, a)
            week = i // 20
            rank = lambda p: int(np.argsort(np.argsort(-skill))[p]) + 1
            rows.append({
                "tourney_id": f"{year}-{week}", "tourney_name": f"Event {week % 10}",
                "surface": ["Hard", "Clay", "Grass"][week % 3], "tourney_level": ["A", "C"][week % 2],
                "tourney_date": int(f"{year}{1 + week // 3:02d}{1 + week % 3 * 7:02d}"),
                "match_num": i, "round": "R32", "best_of": 3, "score": "6-4 6-4",
                "winner_id": 1000 + w, "loser_id": 1000 + lo,
                "winner_name": f"Player {w}", "loser_name": f"Player {lo}",
                "winner_rank": rank(w), "loser_rank": rank(lo),
                "w_svpt": 60, "w_1stWon": 30, "w_2ndWon": 10,
                "l_svpt": 60, "l_1stWon": 25, "l_2ndWon": 8,
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def matches() -> pd.DataFrame:
    return data.clean_matches(make_raw_matches())


@pytest.fixture(scope="session")
def players() -> pd.DataFrame:
    return pd.DataFrame({
        "player_id": [1000 + i for i in range(N_PLAYERS)],
        "name": [f"Player {i}" for i in range(N_PLAYERS)],
        "hand": "R", "ioc": "USA",
        "dob": pd.Timestamp(1990, 1, 1), "height": 185.0,
    })


@pytest.fixture(scope="session")
def rankings(matches) -> pd.DataFrame:
    w = matches[["date", "winner_id", "winner_rank"]].set_axis(
        ["ranking_date", "player_id", "rank"], axis=1)
    lo = matches[["date", "loser_id", "loser_rank"]].set_axis(
        ["ranking_date", "player_id", "rank"], axis=1)
    r = pd.concat([w, lo]).drop_duplicates(["ranking_date", "player_id"])
    return r.assign(points=0)


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory, matches, rankings, players):
    out = tmp_path_factory.mktemp("artifacts")
    cfg = config.BacktestConfig(backend="sklearn", first_test_year=2012, train_start_year=2010)
    pipeline.build_artifacts(matches, rankings, players, cfg, out)
    return out
