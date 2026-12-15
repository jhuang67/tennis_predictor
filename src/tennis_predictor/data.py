"""Download and load the raw ATP CSV files into clean pandas tables."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from . import config

# Order of rounds inside one tournament. All matches of a tournament share the
# same `tourney_date` (its start date), so we need this to replay them in order.
ROUND_ORDER = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3,
    "ER": 4, "RR": 5, "R128": 6, "R64": 7, "R32": 8, "R16": 9,
    "QF": 10, "SF": 11, "BR": 12, "F": 13,
}

RANKING_FILES = ("atp_rankings_00s", "atp_rankings_10s", "atp_rankings_20s", "atp_rankings_current")


def match_files(first_year: int = config.FIRST_YEAR, last_year: int = config.LAST_YEAR) -> list[str]:
    names = []
    for year in range(first_year, last_year + 1):
        names.append(f"atp_matches_{year}.csv")  # tour level (main draws)
        names.append(f"atp_matches_qual_chall_{year}.csv")  # Challengers + qualifying
    return names


def download(dest: Path = config.DATA_DIR, force: bool = False) -> list[Path]:
    """Download every file we need from the pinned dataset revision."""
    dest.mkdir(parents=True, exist_ok=True)
    wanted = match_files() + [f"{n}.csv" for n in RANKING_FILES] + ["atp_players.csv"]
    paths = []
    for name in wanted:
        path = dest / name
        if force or not path.exists():
            url = f"{config.DATASET_URL}/{name}"
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


def load_matches(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    frames = []
    for name in match_files():
        path = data_dir / name
        if path.exists():
            frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        raise FileNotFoundError(f"No match files in {data_dir}. Run `tennis-predictor download`.")
    return clean_matches(pd.concat(frames, ignore_index=True))


def clean_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise columns, drop matches that were never played, and sort chronologically."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    score = df["score"].fillna("").astype(str)
    # Walkovers and defaults are not real contests; drop them from everything.
    # Retirements are kept: a full match was started and the winner is genuine.
    not_played = score.str.contains("W/O|DEF|Walkover", case=False, regex=True)
    df = df[~not_played & df["winner_id"].notna() & df["loser_id"].notna()].copy()
    df["winner_id"] = df["winner_id"].astype(int)
    df["loser_id"] = df["loser_id"].astype(int)
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(5).astype(int)
    df["is_qualifying"] = df["round"].astype(str).str.startswith("Q")
    df["surface"] = df["surface"].where(df["surface"].isin(config.SURFACES), "Hard")
    df["tourney_level"] = df["tourney_level"].where(df["tourney_level"].isin(config.LEVELS), "A")
    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(int)
    df = df.sort_values(["date", "tourney_id", "round_order", "match_num"], kind="mergesort")
    df = df.reset_index(drop=True)
    df["match_id"] = df.index
    return df


def load_rankings(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    frames = [pd.read_csv(data_dir / f"{n}.csv") for n in RANKING_FILES if (data_dir / f"{n}.csv").exists()]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"player": "player_id", "rank": "rank", "points": "points"})
    df["ranking_date"] = pd.to_datetime(df["ranking_date"].astype(str), format="%Y%m%d")
    df = df[df["ranking_date"] >= pd.Timestamp(config.FIRST_YEAR - 1, 12, 1)]
    df = df.drop_duplicates(["ranking_date", "player_id"]).sort_values(["player_id", "ranking_date"])
    return df[["player_id", "ranking_date", "rank", "points"]].reset_index(drop=True)


def load_players(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / "atp_players.csv", low_memory=False)
    df["name"] = (df["name_first"].fillna("") + " " + df["name_last"].fillna("")).str.strip()
    df["dob"] = pd.to_datetime(df["dob"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    df["height"] = pd.to_numeric(df["height"], errors="coerce")
    return df[["player_id", "name", "hand", "dob", "ioc", "height"]]
