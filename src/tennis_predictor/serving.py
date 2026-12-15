"""Load the artifacts and answer prediction requests (used by the API)."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, markov, model
from .features import VIEW_COLUMNS, fresh_view, matchup_features


class NotFound(LookupError):
    """A player or tournament could not be identified."""


@dataclass
class Player:
    player_id: int
    name: str


class Predictor:
    def __init__(self, artifact_dir: Path = config.ARTIFACT_DIR):
        d = Path(artifact_dir)
        with open(d / "model.pkl", "rb") as fh:
            saved = pickle.load(fh)
        self.estimator = saved["estimator"]
        self.metadata = saved["metadata"]
        self.snapshots = pd.read_csv(d / "snapshots.csv.gz", parse_dates=["date"])
        self.snapshots = self.snapshots.sort_values(["player_id", "date"])
        self._snap_by_player = {pid: g for pid, g in self.snapshots.groupby("player_id")}
        self.rankings = pd.read_csv(d / "rankings.csv.gz", parse_dates=["ranking_date"])
        self._rank_by_player = {pid: g for pid, g in self.rankings.groupby("player_id")}
        self.players = pd.read_csv(d / "players.csv.gz", parse_dates=["dob"])
        self.players["name_lower"] = self.players["name"].str.lower()
        self.tournaments = pd.read_csv(d / "tournaments.csv", parse_dates=["last_date"])
        self.results = pd.read_csv(d / "results.csv.gz", parse_dates=["date"])
        recent = d / "recent_predictions.csv"
        self.recent = pd.read_csv(recent, parse_dates=["date"]) if recent.exists() else None
        self.data_end = pd.Timestamp(self.metadata["data_end"])

    # ---- lookups -------------------------------------------------------------------------

    def find_player(self, query: str | int) -> Player:
        """By id, exact name, or a unique part of a name (case-insensitive)."""
        p = self.players
        if isinstance(query, int) or str(query).isdigit():
            hit = p[p["player_id"] == int(query)]
        else:
            q = str(query).strip().lower()
            hit = p[p["name_lower"] == q]
            if hit.empty:
                hit = p[p["name_lower"].str.contains(q, regex=False)]
        if hit.empty:
            raise NotFound(f"no player matches {query!r}")
        if len(hit) > 1:
            names = ", ".join(hit["name"].head(8))
            raise NotFound(f"{query!r} is ambiguous: {names}")
        row = hit.iloc[0]
        return Player(int(row["player_id"]), row["name"])

    def search_players(self, query: str, limit: int = 20) -> list[Player]:
        hit = self.players[self.players["name_lower"].str.contains(query.lower(), regex=False)]
        return [Player(int(r.player_id), r.name) for r in hit.head(limit).itertuples()]

    def find_tournament(self, name: str) -> dict:
        t = self.tournaments
        hit = t[t["tourney_name"].str.lower() == name.strip().lower()]
        if hit.empty:
            hit = t[t["tourney_name"].str.lower().str.contains(name.strip().lower(), regex=False)]
            if len(hit) > 1:
                hit = hit.sort_values("editions", ascending=False).head(1)
        if hit.empty:
            raise NotFound(f"no tournament matches {name!r}")
        row = hit.iloc[0]
        return {"name": row["tourney_name"], "surface": row["surface"], "level": row["level"],
                "best_of": int(row["best_of"])}

    # ---- point-in-time player state ------------------------------------------------------

    def player_view(self, player_id: int, date: pd.Timestamp) -> dict:
        """The player's state as it was just before `date` (no future information)."""
        view = fresh_view()
        snaps = self._snap_by_player.get(player_id)
        if snaps is not None:
            before = snaps[snaps["date"] < date]
            if not before.empty:
                row = before.iloc[-1]
                view = {c: row[c] for c in VIEW_COLUMNS if c != "last_date"}
                view["last_date"] = row["date"]
        ranks = self._rank_by_player.get(player_id)
        rank = math.nan
        if ranks is not None:
            before = ranks[ranks["ranking_date"] <= date]
            if not before.empty:
                rank = float(before.iloc[-1]["rank"])
        info = self.players[self.players["player_id"] == player_id].iloc[0]
        age = (date - info["dob"]).days / 365.25 if not pd.isna(info["dob"]) else math.nan
        return view | {"rank": rank, "age": age, "height": info["height"]}

    def head_to_head(self, a: int, b: int, date: pd.Timestamp) -> tuple[int, int]:
        r = self.results[self.results["date"] < date]
        return (int(((r["winner_id"] == a) & (r["loser_id"] == b)).sum()),
                int(((r["winner_id"] == b) & (r["loser_id"] == a)).sum()))

    # ---- predictions ---------------------------------------------------------------------

    def predict(self, player_a: str | int, player_b: str | int, tournament: str,
                match_date: pd.Timestamp) -> dict:
        a, b = self.find_player(player_a), self.find_player(player_b)
        if a.player_id == b.player_id:
            raise ValueError("player_a and player_b must be different players")
        tour = self.find_tournament(tournament)
        date = pd.Timestamp(match_date)
        va, vb = self.player_view(a.player_id, date), self.player_view(b.player_id, date)
        h2h_a, h2h_b = self.head_to_head(a.player_id, b.player_id, date)
        ctx = {"date": date, "surface": tour["surface"], "level": tour["level"],
               "best_of": tour["best_of"], "h2h_a": h2h_a, "h2h_b": h2h_b}
        feats = pd.DataFrame([matchup_features(va, vb, ctx)])
        p = float(model.predict_symmetric(self.estimator, feats)[0])
        return {
            "player_a": a, "player_b": b, "tournament": tour, "match_date": date.date(),
            "prob_a": p, "prob_b": 1 - p,
            "context": {
                "rank_a": _num(va["rank"]), "rank_b": _num(vb["rank"]),
                "elo_a": round(va["elo"]), "elo_b": round(vb["elo"]),
                "head_to_head": [h2h_a, h2h_b],
                "serve_pct_a": _num(va["serve_pct"]), "serve_pct_b": _num(vb["serve_pct"]),
                "return_pct_a": _num(va["return_pct"]), "return_pct_b": _num(vb["return_pct"]),
            },
            "data_as_of": self.data_end.date(),
            "stale_days": max(0, (date - self.data_end).days),
        }

    def live(self, player_a: str | int, player_b: str | int, tournament: str,
             match_date: pd.Timestamp, score: markov.Score) -> dict:
        pre = self.predict(player_a, player_b, tournament, match_date)
        avg = self.metadata["tour_serve_average"]
        c = pre["context"]

        def val(x, default):
            return default if x is None else x

        # Expected serve win %: A's serving strength vs B's returning strength around tour average.
        base_a = avg + (val(c["serve_pct_a"], avg) - avg) - (val(c["return_pct_b"], 1 - avg) - (1 - avg))
        base_b = avg + (val(c["serve_pct_b"], avg) - avg) - (val(c["return_pct_a"], 1 - avg) - (1 - avg))
        best_of = pre["tournament"]["best_of"]
        final_tb = 10 if pre["tournament"]["level"] == "G" else 7
        pa, pb = markov.fit_serve_probs(base_a, base_b, pre["prob_a"], best_of, final_tb)
        score = markov.Score(**{**score.__dict__, "best_of": best_of,
                                "final_set_tiebreak_to": final_tb})
        p_now = markov.win_probability(score, pa, pb)
        return pre | {"prob_a": p_now, "prob_b": 1 - p_now, "pre_match_prob_a": pre["prob_a"],
                      "serve_win_prob_a": pa, "serve_win_prob_b": pb}

    def recent_matches(self, limit: int = 50, level: str | None = None) -> list[dict]:
        if self.recent is None:
            return []
        df = self.recent
        if level:
            df = df[df["tourney_level"] == level]
        df = df.sort_values(["date", "match_id"], ascending=False).head(limit)
        out = []
        for r in df.itertuples():
            winner = r.player_a if r.label == 1 else r.player_b
            out.append({
                "date": r.date.date(), "tournament": r.tourney_name, "level": r.tourney_level,
                "round": r.round, "surface": r.surface, "player_a": r.player_a,
                "player_b": r.player_b, "prob_a": r.prob_a, "winner": winner, "score": r.score,
                "correct": bool((r.prob_a > 0.5) == (r.label == 1)),
            })
        return out


def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else float(x)
