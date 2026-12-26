import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraud.data import generate_synthetic
from fraud.features import FEATURES, build_features
from fraud.modeling import make_lgbm, save_artifacts


@pytest.fixture(scope="session")
def small_df():
    return generate_synthetic(n_cards=200, n_fraud_episodes=60, seed=1)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, small_df):
    """Train a tiny model so API tests are self-contained (no dependency on `make train`)."""
    X = build_features(small_df)
    model = make_lgbm(n_estimators=40).fit(X, small_df.is_fraud.values)
    d = tmp_path_factory.mktemp("artifacts")
    save_artifacts(model, {"features": FEATURES, "threshold": 0.05, "review_cost": 100.0, "currency": "INR",
                           "model_choice": "test", "test_metrics": {}}, d)
    return d
