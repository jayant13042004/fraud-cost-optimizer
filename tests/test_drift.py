import numpy as np
import pandas as pd
from fraud.drift import psi, make_bins


def test_psi_identical_is_zero():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref, cur = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(1.5, 1, 5000))
    assert psi(ref, cur) > 0.25


def test_psi_binary_feature():
    ref = pd.Series(np.r_[np.zeros(800), np.ones(200)]); cur = pd.Series(np.r_[np.zeros(500), np.ones(500)])
    assert psi(ref, cur, make_bins(ref)) > 0.1


def test_psi_counts_missing_share_as_drift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(size=5000))
    cur = ref.copy(); cur.iloc[:2500] = np.nan          # half the values vanish
    assert psi(ref, cur, make_bins(ref)) > 0.25
