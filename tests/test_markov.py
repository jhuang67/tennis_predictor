import pytest

from tennis_predictor.markov import (
    Score,
    fit_serve_probs,
    game_prob,
    tiebreak_prob,
    tiebreak_server_is_first,
    win_probability,
)


def test_game_prob_matches_textbook_value():
    # Known result: a server winning 60% of points holds about 73.6% of games.
    assert game_prob(0.6) == pytest.approx(0.7357, abs=1e-4)


def test_game_prob_extremes_and_deuce():
    assert game_prob(0.5) == pytest.approx(0.5)
    assert game_prob(0.7, 4, 0) == 1.0
    assert game_prob(0.7, 3, 3) == pytest.approx(0.49 / (0.49 + 0.09))


def test_equal_players_are_fifty_fifty():
    for best_of in (3, 5):
        assert win_probability(Score(best_of=best_of), 0.63, 0.63) == pytest.approx(0.5)


def test_better_server_is_favourite_and_more_so_over_five_sets():
    bo3 = win_probability(Score(best_of=3), 0.66, 0.62)
    bo5 = win_probability(Score(best_of=5), 0.66, 0.62)
    assert 0.5 < bo3 < bo5


def test_finished_and_nearly_finished_matches():
    assert win_probability(Score(sets_a=2), 0.6, 0.6) == 1.0
    assert win_probability(Score(sets_b=2), 0.6, 0.6) == 0.0
    nearly = Score(sets_a=1, games_a=5, games_b=0, points_a=3, a_serving=True)
    assert win_probability(nearly, 0.6, 0.6) > 0.99


def test_score_symmetry():
    s = Score(sets_a=1, games_a=3, games_b=2, points_a=2, points_b=1, a_serving=True)
    mirror = Score(sets_b=1, games_b=3, games_a=2, points_b=2, points_a=1, a_serving=False)
    assert win_probability(s, 0.64, 0.6) == pytest.approx(1 - win_probability(mirror, 0.6, 0.64))


def test_tiebreak_serve_order():
    # Points: 0 first server, 1-2 other, 3-4 first, 5-6 other ...
    assert [tiebreak_server_is_first(k) for k in range(7)] == [True, False, False, True, True,
                                                                False, False]
    assert tiebreak_prob(0.6, 0.6, 0, 0, True) == pytest.approx(0.5)


def test_invalid_scores_rejected():
    with pytest.raises(ValueError):
        win_probability(Score(games_a=6, games_b=2), 0.6, 0.6)  # set already over
    with pytest.raises(ValueError):
        win_probability(Score(best_of=4), 0.6, 0.6)


def test_fit_serve_probs_reproduces_pre_match_probability():
    pa, pb = fit_serve_probs(0.63, 0.63, 0.72, best_of=3)
    assert win_probability(Score(), pa, pb) == pytest.approx(0.72, abs=1e-4)
    assert pa > pb
