"""Smoke test: the IEEE-CIS loader + feature builder work on a file with the real column layout."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_mock_ieee import make_mock
from fraud.data import load_ieee_cis
from fraud.features import FEATURES, build_features


def test_loader_and_features(tmp_path):
    p = tmp_path / "mock.csv"; make_mock(4000).to_csv(p, index=False)
    df = load_ieee_cis(str(p))
    assert {"ts", "card_id", "amount", "is_fraud", "card_age_days"} <= set(df.columns)
    assert df.ts.is_monotonic_increasing and len(df) == 4000
    xs = [c for c in df.columns if c.startswith("x_")]
    assert len(xs) >= 40 and "x_C1" in xs and "x_D2" in xs and "x_M1" in xs
    X = build_features(df)
    assert list(X.columns) == FEATURES + xs
    assert df.card_id.nunique() > 100            # entity proxy actually groups transactions
    assert np.isfinite(X["amount"]).all()
