"""Turn the match history into model features, one row per match, without leakage.

The key idea: we replay every match in date order. For each match we FIRST read
both players' current state (ratings, form, ...) to build the features, and only
THEN update their state with the result. So a match's features can only ever see
matches that happened before it.

The same `matchup_features` function is used for training and for serving the API,
so the model sees features computed in exactly the same way in both places.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

START_ELO = 1500.0
FORM_WINDOW = 10  # last N matches used for the form (win rate) feature
SERVE_WINDOW = 20  # last N matches with stats used for serve/return percentages


def elo_expected(rating_a: float, rating_b: float) -> float:
    """Probability that A beats B according to Elo."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def elo_k(n_matches: int) -> float:
    """Big updates for new players, smaller for established ones (FiveThirtyEight-style)."""
    return 250.0 / (n_matches + 5) ** 0.4


@dataclass
class PlayerState:
    """Everything we track about one player as we replay history."""

    elo: float = START_ELO
    surface_elo: dict = field(default_factory=lambda: {s: START_ELO for s in config.SURFACES})
    n_matches: int = 0
    n_surface: dict = field(default_factory=lambda: {s: 0 for s in config.SURFACES})
    recent: deque = field(default_factory=lambda: deque(maxlen=FORM_WINDOW))
    streak: int = 0  # +3 = won last 3 matches, -2 = lost last 2
    last_date: pd.Timestamp | None = None
    serve: deque = field(default_factory=lambda: deque(maxlen=SERVE_WINDOW))  # (won, played)
    ret: deque = field(default_factory=lambda: deque(maxlen=SERVE_WINDOW))

    def view(self) -> dict:
        """A flat summary of the state: the only thing features are built from."""
        served = sum(p for _, p in self.serve)
        returned = sum(p for _, p in self.ret)
        out = {
            "elo": self.elo,
            "n_matches": self.n_matches,
            "form": float(np.mean(self.recent)) if self.recent else math.nan,
            "streak": self.streak,
            "last_date": self.last_date,
            "serve_pct": sum(w for w, _ in self.serve) / served if served else math.nan,
            "return_pct": sum(w for w, _ in self.ret) / returned if returned else math.nan,
        }
        for s in config.SURFACES:
            out[f"elo_{s}"] = self.surface_elo[s]
            out[f"n_{s}"] = self.n_surface[s]
        return out


VIEW_COLUMNS = list(PlayerState().view().keys())


def fresh_view() -> dict:
    return PlayerState().view()


def matchup_features(a: dict, b: dict, ctx: dict) -> dict:
    """Features for "does player A beat player B?".

    a, b: player views plus `rank`, `age`, `height` (may be NaN).
    ctx:  `date`, `surface`, `level`, `best_of`, `h2h_a`, `h2h_b`.
    """
    surface = ctx["surface"]
    date = ctx["date"]

    def days_since(v: dict) -> float:
        return (date - v["last_date"]).days if v["last_date"] is not None else math.nan

    def log_rank(v: dict) -> float:
        r = v.get("rank")
        return math.log(r) if r is not None and not pd.isna(r) and r > 0 else math.nan

    blended_a = 0.5 * a["elo"] + 0.5 * a[f"elo_{surface}"]
    blended_b = 0.5 * b["elo"] + 0.5 * b[f"elo_{surface}"]
    f = {
        "elo_diff": a["elo"] - b["elo"],
        "surface_elo_diff": a[f"elo_{surface}"] - b[f"elo_{surface}"],
        "elo_prob": elo_expected(blended_a, blended_b),
        "log_rank_a": log_rank(a),
        "log_rank_b": log_rank(b),
        "log_rank_diff": log_rank(a) - log_rank(b),
        "form_a": a["form"],
        "form_b": b["form"],
        "streak_a": a["streak"],
        "streak_b": b["streak"],
        "serve_a": a["serve_pct"],
        "serve_b": b["serve_pct"],
        "return_a": a["return_pct"],
        "return_b": b["return_pct"],
        "serve_return_edge": (a["serve_pct"] + a["return_pct"]) - (b["serve_pct"] + b["return_pct"]),
        "experience_a": math.log1p(a["n_matches"]),
        "experience_b": math.log1p(b["n_matches"]),
        "surface_experience_a": math.log1p(a[f"n_{surface}"]),
        "surface_experience_b": math.log1p(b[f"n_{surface}"]),
        "days_since_a": days_since(a),
        "days_since_b": days_since(b),
        "age_a": a.get("age", math.nan),
        "age_b": b.get("age", math.nan),
        "height_diff": a.get("height", math.nan) - b.get("height", math.nan),
        "h2h_a": ctx["h2h_a"],
        "h2h_b": ctx["h2h_b"],
        "best_of": ctx["best_of"],
        "month": date.month,
    }
    for s in config.SURFACES:
        f[f"surface_{s}"] = int(surface == s)
    for lvl in config.LEVELS:
        f[f"level_{lvl}"] = int(ctx["level"] == lvl)
    return f


FEATURE_NAMES = list(
    matchup_features(
        fresh_view(),
        fresh_view(),
        {"date": pd.Timestamp(2020, 1, 1), "surface": "Hard", "level": "A", "best_of": 3,
         "h2h_a": 0, "h2h_b": 0},
    ).keys()
)


def _age(dob: pd.Timestamp | None, date: pd.Timestamp) -> float:
    return (date - dob).days / 365.25 if dob is not None and not pd.isna(dob) else math.nan


def _stat(row, col: str) -> float:
    v = getattr(row, col)
    return float(v) if v is not None and not pd.isna(v) else math.nan


@dataclass
class ReplayResult:
    frame: pd.DataFrame  # one row per match: features + label + metadata
    snapshots: pd.DataFrame  # each player's view after each match (used by the API)


def build_dataset(matches: pd.DataFrame, players: pd.DataFrame, seed: int = 7) -> ReplayResult:
    """Replay all matches in order and build the training table and player snapshots."""
    rng = np.random.default_rng(seed)
    flips = rng.random(len(matches)) < 0.5  # randomly decide whether the winner is "A" or "B"
    info = players.set_index("player_id")
    dob = info["dob"].to_dict()
    height = info["height"].to_dict()

    states: dict[int, PlayerState] = {}
    h2h: dict[tuple[int, int], int] = {}  # (winner, loser) -> number of wins
    rows, snaps = [], []

    for i, m in enumerate(matches.itertuples(index=False)):
        w_id, l_id, date, surface = m.winner_id, m.loser_id, m.date, m.surface
        w = states.setdefault(w_id, PlayerState())
        l_ = states.setdefault(l_id, PlayerState())

        # 1) Read state BEFORE the match -> features.
        wv = w.view() | {"rank": m.winner_rank, "age": _age(dob.get(w_id), date),
                         "height": height.get(w_id, math.nan)}
        lv = l_.view() | {"rank": m.loser_rank, "age": _age(dob.get(l_id), date),
                          "height": height.get(l_id, math.nan)}
        a_is_winner = not flips[i]
        a, b = (wv, lv) if a_is_winner else (lv, wv)
        a_id, b_id = (w_id, l_id) if a_is_winner else (l_id, w_id)
        ctx = {"date": date, "surface": surface, "level": m.tourney_level, "best_of": m.best_of,
               "h2h_a": h2h.get((a_id, b_id), 0), "h2h_b": h2h.get((b_id, a_id), 0)}
        feats = matchup_features(a, b, ctx)
        rows.append(feats | {
            "match_id": m.match_id, "date": date, "year": date.year, "label": int(a_is_winner),
            "player_a_id": a_id, "player_b_id": b_id,
            "player_a": m.winner_name if a_is_winner else m.loser_name,
            "player_b": m.loser_name if a_is_winner else m.winner_name,
            "rank_a": a["rank"], "rank_b": b["rank"],
            "tourney_name": m.tourney_name, "tourney_level": m.tourney_level,
            "round": m.round, "surface": surface, "score": m.score,
        })

        # 2) Update state AFTER the match.
        p_win = elo_expected(w.elo, l_.elo)
        k_w, k_l = elo_k(w.n_matches), elo_k(l_.n_matches)
        w.elo += k_w * (1 - p_win)
        l_.elo -= k_l * (1 - p_win)
        ps_win = elo_expected(w.surface_elo[surface], l_.surface_elo[surface])
        kw_s, kl_s = elo_k(w.n_surface[surface]), elo_k(l_.n_surface[surface])
        w.surface_elo[surface] += kw_s * (1 - ps_win)
        l_.surface_elo[surface] -= kl_s * (1 - ps_win)

        for st, won in ((w, 1), (l_, 0)):
            st.n_matches += 1
            st.n_surface[surface] += 1
            st.recent.append(won)
            st.streak = (max(st.streak, 0) + 1) if won else (min(st.streak, 0) - 1)
            st.last_date = date

        # Serve/return points won, only when the match has stats (missing pre-2010 Challengers).
        w_svpt, l_svpt = _stat(m, "w_svpt"), _stat(m, "l_svpt")
        if w_svpt > 0 and l_svpt > 0:
            w_srv_won = _stat(m, "w_1stWon") + _stat(m, "w_2ndWon")
            l_srv_won = _stat(m, "l_1stWon") + _stat(m, "l_2ndWon")
            if not (math.isnan(w_srv_won) or math.isnan(l_srv_won)):
                w.serve.append((w_srv_won, w_svpt))
                w.ret.append((l_svpt - l_srv_won, l_svpt))
                l_.serve.append((l_srv_won, l_svpt))
                l_.ret.append((w_svpt - w_srv_won, w_svpt))

        h2h[(w_id, l_id)] = h2h.get((w_id, l_id), 0) + 1
        for pid, st in ((w_id, w), (l_id, l_)):
            snaps.append({"player_id": pid, "date": date} | st.view())

    frame = pd.DataFrame(rows)
    snapshots = pd.DataFrame(snaps).drop(columns=["last_date"])
    # Keep only the last snapshot per player per date (several matches in one tournament).
    snapshots = snapshots.drop_duplicates(["player_id", "date"], keep="last").reset_index(drop=True)
    return ReplayResult(frame=frame, snapshots=snapshots)
