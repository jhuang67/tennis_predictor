"""Project-wide settings: where data lives, which data version we use, and backtest options."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TP_DATA_DIR", ROOT / "data" / "raw"))
ARTIFACT_DIR = Path(os.environ.get("TP_ARTIFACT_DIR", ROOT / "artifacts"))

# Jeff Sackmann's original GitHub repo (JeffSackmann/tennis_atp) is no longer online.
# We use an archival copy on Hugging Face, pinned to one commit, so the data
# cannot change underneath us. License: CC BY-NC-SA 4.0 (non-commercial, credit Sackmann).
DATASET_REPO = "jmatarese/atp-data"
DATASET_REVISION = "c704c1bcbe08949246d956b54b099715d5997dcb"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/atp"
ATTRIBUTION = (
    "Match data by Jeff Sackmann / Tennis Abstract (github.com/JeffSackmann/tennis_atp), "
    "licensed CC BY-NC-SA 4.0. Non-commercial use only."
)

FIRST_YEAR = 2000
LAST_YEAR = 2026

SURFACES = ("Hard", "Clay", "Grass", "Carpet")
# Sackmann level codes: G=Grand Slam, M=Masters 1000, A=other tour, C=Challenger,
# D=Davis Cup, F=Tour Finals, O=Olympics.
LEVELS = ("G", "M", "A", "C", "D", "F", "O")


@dataclass(frozen=True)
class BacktestConfig:
    """How walk-forward backtesting picks training data for each test year.

    window="expanding": train on every year from `train_start_year` up to the test year.
    window="sliding":   train only on the `window_years` years right before the test year.
    """

    window: str = "expanding"
    window_years: int = 8
    first_test_year: int = 2015
    # Ratings (Elo, form) start from zero in 2000, so early years are noisy.
    # Matches before this year still build ratings but are not used as training rows.
    train_start_year: int = 2002
    backend: str = os.environ.get("TP_MODEL_BACKEND", "lightgbm")
    seed: int = 7

    def __post_init__(self) -> None:
        if self.window not in ("expanding", "sliding"):
            raise ValueError(f"window must be 'expanding' or 'sliding', got {self.window!r}")
        if self.window_years < 1:
            raise ValueError("window_years must be at least 1")
