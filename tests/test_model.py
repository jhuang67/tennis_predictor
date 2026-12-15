import numpy as np
import pytest

from tennis_predictor import backtest, model
from tennis_predictor.config import BacktestConfig
from tennis_predictor.features import build_dataset


def test_metrics_reference_values():
    y = np.array([1, 0, 1, 0])
    coin = np.full(4, 0.5)
    assert model.brier(y, coin) == pytest.approx(0.25)
    assert model.log_loss(y, coin) == pytest.approx(0.6931, abs=1e-4)
    assert model.accuracy(y, np.array([0.9, 0.2, 0.4, 0.3])) == 0.75


def test_symmetric_predictions_sum_to_one(matches, players):
    frame = build_dataset(matches, players).frame
    est = model.fit(frame, "sklearn")
    p = model.predict_symmetric(est, frame.head(50))
    p_swapped = model.predict_symmetric(est, model.swap_sides(frame.head(50)))
    np.testing.assert_allclose(p + p_swapped, 1.0)


def test_training_windows():
    exp = BacktestConfig(window="expanding", train_start_year=2002)
    sld = BacktestConfig(window="sliding", window_years=8, train_start_year=2002)
    assert backtest.training_years(2015, exp) == range(2002, 2015)
    assert backtest.training_years(2015, sld) == range(2007, 2015)
    assert backtest.training_years(2005, sld) == range(2002, 2005)


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        BacktestConfig(window="random")


def test_backtest_beats_coin_flip(matches, players):
    frame = build_dataset(matches, players).frame
    cfg = BacktestConfig(backend="sklearn", first_test_year=2012, train_start_year=2010)
    results, preds = backtest.run(frame, cfg)
    assert list(results["test_year"]) == [2012, 2013]
    assert (results["model_log_loss"] < 0.693).all()
    # Every prediction comes from a model trained only on earlier years.
    assert preds["year"].min() == 2012
