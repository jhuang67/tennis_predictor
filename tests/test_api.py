import pytest
from fastapi.testclient import TestClient

from tennis_predictor.api import create_app
from tennis_predictor.serving import Predictor

BODY = {"player_a": "Player 1", "player_b": "Player 2", "tournament": "Event 3",
        "match_date": "2014-03-01"}


@pytest.fixture(scope="module")
def client(artifact_dir):
    with TestClient(create_app(Predictor(artifact_dir))) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_probabilities_sum_to_one_and_are_order_independent(client):
    r = client.post("/predict", json=BODY)
    assert r.status_code == 200
    out = r.json()
    assert out["prob_a"] + out["prob_b"] == pytest.approx(1)
    swapped = client.post("/predict", json=BODY | {"player_a": "Player 2", "player_b": "Player 1"})
    assert swapped.json()["prob_a"] == pytest.approx(out["prob_b"])


def test_predict_uses_only_data_before_match_date(client):
    early = client.post("/predict", json=BODY | {"match_date": "2010-01-01"}).json()
    assert early["context"]["elo_a"] == 1500  # nothing played before 2010 in the fixture


def test_unknown_player_is_404(client):
    r = client.post("/predict", json=BODY | {"player_a": "Nobody"})
    assert r.status_code == 404


def test_ambiguous_player_is_404_with_candidates(client):
    r = client.post("/predict", json=BODY | {"player_a": "Player"})
    assert r.status_code == 404 and "ambiguous" in r.json()["detail"]


def test_same_player_twice_is_rejected(client):
    r = client.post("/predict", json=BODY | {"player_b": "Player 1"})
    assert r.status_code == 422


def test_live_probability_moves_with_score(client):
    ahead = client.post("/live", json=BODY | {"score": {"sets_a": 1, "games_a": 4}}).json()
    behind = client.post("/live", json=BODY | {"score": {"sets_b": 1, "games_b": 4}}).json()
    assert ahead["prob_a"] > ahead["pre_match_prob_a"] > behind["prob_a"]


def test_live_rejects_impossible_score(client):
    r = client.post("/live", json=BODY | {"score": {"games_a": 6, "games_b": 1}})
    assert r.status_code == 422


def test_recent_matches(client):
    rows = client.get("/matches/recent", params={"limit": 5}).json()
    assert len(rows) == 5 and 0 <= rows[0]["prob_a"] <= 1


def test_model_info_has_attribution(client):
    assert "Sackmann" in client.get("/model").json()["attribution"]
