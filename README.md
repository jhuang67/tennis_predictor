# Tennis Predictor

Win probabilities for men's professional tennis (ATP Tour + Challenger, 2000 onward):

- **Pre-match:** P(player A beats player B) at a given tournament on a given date, from a
  gradient-boosted tree model trained on ~250K historical matches.
- **In-match:** P(A wins) from any score you type in, from a Markov model of the rules of
  tennis, started from the pre-match prediction.

## How it works

```
data.py      download + clean the ATP CSVs (pinned archival copy of Sackmann's data)
features.py  replay every match in date order; features use only earlier matches
backtest.py  walk-forward: for each year, train on the past, predict that year
model.py     gradient-boosted trees (LightGBM, or scikit-learn) + metrics
pipeline.py  writes everything the API needs to artifacts/
markov.py    point -> game -> tiebreak -> set -> match probabilities
serving.py   point-in-time player lookups + predictions
api.py       FastAPI endpoints
```

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,lightgbm]"      # on macOS LightGBM also needs: brew install libomp
tennis-predictor download             # ~120 MB into data/raw/
tennis-predictor build                # ~1-2 min: features, backtest, final model
tennis-predictor build --backend sklearn   # if LightGBM is not available
tennis-predictor serve                # http://localhost:8000/docs
pytest                                # tests use synthetic data, no download needed
```

Backtest options: `--window expanding|sliding --window-years 8 --first-test-year 2015`.

## API

| Endpoint | What it returns |
|---|---|
| `POST /predict` | `{player_a, player_b, tournament, match_date}` → pre-match probabilities |
| `POST /live` | same + `score` → in-match probability |
| `GET /matches/recent?level=C` | recent matches with the probability given before they were played |
| `GET /players?q=`, `GET /tournaments?q=` | search |
| `GET /model` | training window, backtest metrics, data version |

## Results (walk-forward backtest, 2015–2026, 136K test matches)

| | Accuracy | Log loss | Brier |
|---|---|---|---|
| Model (LightGBM) | 66.7% | 0.6022 | 0.2083 |
| Model (scikit-learn HistGradientBoosting) | 66.7% | 0.6024 | 0.2084 |
| Elo only | 64.8% | 0.624 | 0.217 |
| Higher-ranked player wins | 63.7% | – | – |

## Deploy

Docker image trains the model during the build, then serves it with uvicorn.
GitHub Actions runs tests on every push and deploys `main` to AWS ECS Fargate.
See [docs/deployment.md](docs/deployment.md).

## Data and license

Match data by Jeff Sackmann / Tennis Abstract, CC BY-NC-SA 4.0: **non-commercial use only**;
derived work must credit Sackmann and keep the same license. The original GitHub repository
is no longer online; this project uses an archival copy pinned to one commit
(`jmatarese/atp-data` on Hugging Face). Data ends June 2026.
