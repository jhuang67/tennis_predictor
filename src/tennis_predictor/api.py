"""FastAPI web service.

Run locally:  uvicorn tennis_predictor.api:app --reload
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from . import config, markov
from .serving import NotFound, Predictor

# ---- request / response shapes ---------------------------------------------------------------

class PredictRequest(BaseModel):
    player_a: str = Field(examples=["Jannik Sinner"], description="Name or player id")
    player_b: str = Field(examples=["Carlos Alcaraz"])
    tournament: str = Field(examples=["Wimbledon"])
    match_date: date = Field(examples=["2026-07-01"])


class LiveScore(BaseModel):
    sets_a: int = Field(0, ge=0, le=3)
    sets_b: int = Field(0, ge=0, le=3)
    games_a: int = Field(0, ge=0, le=7)
    games_b: int = Field(0, ge=0, le=7)
    points_a: int = Field(0, ge=0, description="Points in the current game: 0,1,2,3 = 0,15,30,40")
    points_b: int = Field(0, ge=0)
    a_serving: bool = Field(True, description="Is player A serving the current point?")


class LiveRequest(PredictRequest):
    score: LiveScore


class PlayerOut(BaseModel):
    player_id: int
    name: str


class PredictResponse(BaseModel):
    player_a: PlayerOut
    player_b: PlayerOut
    tournament: dict
    match_date: date
    prob_a: float
    prob_b: float
    context: dict
    data_as_of: date
    stale_days: int = Field(description="Days between the latest data and the match date")


class LiveResponse(PredictResponse):
    pre_match_prob_a: float
    serve_win_prob_a: float
    serve_win_prob_b: float


# ---- app -------------------------------------------------------------------------------------

def get_predictor(request: Request) -> Predictor:
    """The loaded model, shared by every request (loaded once at startup)."""
    return request.app.state.predictor


P = Annotated[Predictor, Depends(get_predictor)]


def create_app(predictor: Predictor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor or Predictor(config.ARTIFACT_DIR)
        yield

    app = FastAPI(title="Tennis Predictor", version="0.1.0", lifespan=lifespan,
                  description="Win probabilities for ATP Tour and Challenger matches. "
                              + config.ATTRIBUTION)

    @app.get("/health")
    def health(p: P):
        return {"status": "ok", "data_as_of": p.metadata["data_end"]}

    @app.get("/model")
    def model_info(p: P):
        """How the model was trained and how it scored in the walk-forward backtest."""
        m = p.metadata
        return {k: m[k] for k in ("backend", "config", "train_years", "n_train", "data_source",
                                  "data_revision", "data_end", "attribution", "backtest")}

    @app.get("/players", response_model=list[PlayerOut])
    def players(p: P, q: Annotated[str, Query(min_length=2)], limit: int = 20):
        return [x.__dict__ for x in p.search_players(q, limit)]

    @app.get("/tournaments")
    def tournaments(p: P, q: Annotated[str, Query(min_length=2)]):
        t = p.tournaments
        hit = t[t["tourney_name"].str.lower().str.contains(q.lower(), regex=False)]
        return hit[["tourney_name", "surface", "level", "best_of"]].head(20).to_dict("records")

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, p: P):
        try:
            out = p.predict(req.player_a, req.player_b, req.tournament, req.match_date)
        except NotFound as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return _players_to_dict(out)

    @app.post("/live", response_model=LiveResponse)
    def live(req: LiveRequest, p: P):
        """In-match win probability from a score you type in (Markov model)."""
        try:
            out = p.live(req.player_a, req.player_b, req.tournament, req.match_date,
                         markov.Score(**req.score.model_dump()))
        except NotFound as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return _players_to_dict(out)

    @app.get("/matches/recent")
    def recent(p: P, limit: Annotated[int, Query(ge=1, le=500)] = 50,
               level: Annotated[str | None, Query(description="G, M, A, C, D, F, O")] = None):
        """Recent matches with the probability the model gave BEFORE each was played."""
        return p.recent_matches(limit, level)

    return app


def _players_to_dict(out: dict) -> dict:
    return out | {"player_a": out["player_a"].__dict__, "player_b": out["player_b"].__dict__}


app = create_app()
