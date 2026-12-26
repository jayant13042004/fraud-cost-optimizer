import numpy as np
from fraud import cost as C


def test_total_cost_definition():
    y = np.array([1, 1, 0, 0]); amt = np.array([500., 300., 50., 20.])
    flagged = np.array([True, False, True, False])
    # fraud#2 missed -> 300 ; one false alarm (txn 3) -> 100
    assert C.total_cost(y, amt, flagged, review_cost=100) == 400


def test_approve_all_equals_fraud_loss():
    y = np.array([1, 0, 1]); amt = np.array([10., 99., 40.])
    assert C.total_cost(y, amt, np.zeros(3, bool)) == 50


def test_best_threshold_beats_extremes():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    score = np.clip(0.5 * y + rng.normal(0.25, 0.15, 5000), 0, 1)
    amt = rng.lognormal(6, 1, 5000)
    t, c = C.best_threshold(y, amt, score)
    assert c <= C.total_cost(y, amt, score >= 0.9999) and c <= C.total_cost(y, amt, score >= 0)


def test_amount_aware_rule():
    flag = C.amount_aware_flag(np.array([0.2, 0.2]), np.array([1000., 100.]), review_cost=100)
    assert flag.tolist() == [True, False]     # 0.2*1000=200 > 100 ; 0.2*100=20 < 100
