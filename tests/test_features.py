import numpy as np
import pandas as pd
import pytest

from tennis_predictor import data, features
from tennis_predictor.features import START_ELO, build_dataset

from .conftest import make_raw_matches


def test_first_match_uses_fresh_state(matches, players):
    row = build_dataset(matches, players).frame.iloc[0]
    assert row["elo_diff"] == 0
    assert row["experience_a"] == 0 and row["experience_b"] == 0
    assert np.isnan(row["form_a"])


def test_no_leakage_future_results_do_not_change_past_features(players):
    """Flip every result in the last year: features for earlier matches must not move."""
    raw = make_raw_matches()
    altered = raw.copy()
    last = altered["tourney_date"] >= 20130101
    altered.loc[last, ["winner_id", "loser_id"]] = altered.loc[last, ["loser_id", "winner_id"]].values
    a = build_dataset(data.clean_matches(raw), players).frame
    b = build_dataset(data.clean_matches(altered), players).frame
    early = a["year"] < 2013
    cols = features.FEATURE_NAMES
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])
    assert not a.loc[~early, cols].equals(b.loc[~early, cols])


def test_elo_rises_for_strong_players(matches, players):
    snaps = build_dataset(matches, players).snapshots
    last = snaps.sort_values("date").groupby("player_id").tail(1)
    wins = matches["winner_id"].value_counts()
    top, bottom = wins.idxmax(), wins.idxmin()
    elo = last.set_index("player_id")["elo"]
    assert elo[top] > START_ELO > elo[bottom]


def test_labels_are_balanced(matches, players):
    frame = build_dataset(matches, players).frame
    assert 0.4 < frame["label"].mean() < 0.6  # A is the winner about half the time


def test_walkovers_are_dropped():
    raw = make_raw_matches(n_years=1, per_year=40)
    raw.loc[0, "score"] = "W/O"
    assert len(data.clean_matches(raw)) == 39


def test_elo_expected():
    assert features.elo_expected(1500, 1500) == pytest.approx(0.5)
    assert features.elo_expected(1900, 1500) == pytest.approx(0.909, abs=1e-3)
