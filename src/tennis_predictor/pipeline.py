"""End-to-end offline pipeline: raw data -> features -> backtest -> final model -> artifacts.

Everything the API needs is written to one folder (`artifacts/`), so the API never
touches raw data or retrains anything.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, config, features, model


def tournament_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Latest known surface / level / best-of for every tournament name (main draws only)."""
    main = matches[~matches["is_qualifying"]].sort_values("date")
    t = main.groupby("tourney_name").agg(
        surface=("surface", "last"), level=("tourney_level", "last"), best_of=("best_of", "max"),
        last_date=("date", "max"), editions=("tourney_id", "nunique"),
    )
    return t.reset_index()


def tour_serve_average(matches: pd.DataFrame) -> float:
    """Share of service points won by the server across all matches with stats."""
    won = (matches["w_1stWon"] + matches["w_2ndWon"]).sum() + (
        matches["l_1stWon"] + matches["l_2ndWon"]).sum()
    played = matches["w_svpt"].sum() + matches["l_svpt"].sum()
    return float(won / played) if played > 0 else 0.62


def build_artifacts(matches: pd.DataFrame, rankings: pd.DataFrame, players: pd.DataFrame,
                    cfg: config.BacktestConfig, out_dir: Path = config.ARTIFACT_DIR,
                    run_backtest: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"replaying {len(matches):,} matches to build features...")
    replay = features.build_dataset(matches, players, cfg.seed)
    frame = replay.frame
    last_year = int(frame["year"].max())

    summary: dict = {}
    if run_backtest:
        print(f"walk-forward backtest ({cfg.window} window, backend={cfg.backend})")
        results, preds = backtest.run(frame, cfg)
        results.to_csv(out_dir / "backtest_by_year.csv", index=False)
        summary = backtest.summarize(results)
        y, p = preds["label"].to_numpy(), preds["prob_a"].to_numpy()
        model.calibration_table(y, p).to_csv(out_dir / "calibration.csv", index=False)
        # Out-of-sample predictions for the most recent matches: what the API shows as
        # "recent matches". Each was predicted by a model that never saw that year.
        keep = ["match_id", "date", "player_a", "player_b", "player_a_id", "player_b_id",
                "rank_a", "rank_b", "tourney_name", "tourney_level", "round", "surface",
                "score", "label", "prob_a"]
        preds.sort_values(["date", "match_id"]).tail(5000)[keep].to_csv(
            out_dir / "recent_predictions.csv", index=False)

    train_years = backtest.training_years(last_year + 1, cfg)
    train = frame[frame["year"].isin(train_years)]
    print(f"training final model on {train_years.start}-{train_years.stop - 1} "
          f"({len(train):,} matches)")
    est = model.fit(train, cfg.backend, cfg.seed)

    metadata = {
        "backend": cfg.backend,
        "config": asdict(cfg),
        "train_years": [train_years.start, train_years.stop - 1],
        "n_train": len(train),
        "data_source": config.DATASET_REPO,
        "data_revision": config.DATASET_REVISION,
        "data_end": str(matches["date"].max().date()),
        "attribution": config.ATTRIBUTION,
        "tour_serve_average": tour_serve_average(matches),
        "backtest": summary,
        "feature_names": features.FEATURE_NAMES,
    }
    with open(out_dir / "model.pkl", "wb") as fh:
        pickle.dump({"estimator": est, "metadata": metadata}, fh)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))

    replay.snapshots.to_csv(out_dir / "snapshots.csv.gz", index=False)
    rankings.to_csv(out_dir / "rankings.csv.gz", index=False)
    seen = set(matches["winner_id"]) | set(matches["loser_id"])
    players[players["player_id"].isin(seen)].to_csv(out_dir / "players.csv.gz", index=False)
    tournament_table(matches).to_csv(out_dir / "tournaments.csv", index=False)
    matches[["date", "winner_id", "loser_id"]].to_csv(out_dir / "results.csv.gz", index=False)

    if hasattr(est, "feature_importances_"):
        imp = pd.Series(np.asarray(est.feature_importances_), index=features.FEATURE_NAMES)
        imp.sort_values(ascending=False).to_csv(out_dir / "feature_importance.csv",
                                                header=["importance"])
    print(f"artifacts written to {out_dir}")
    return metadata
