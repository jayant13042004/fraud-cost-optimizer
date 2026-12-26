"""API accepts dataset-specific x_* features through the `extra` field."""
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_mock_ieee import make_mock
from fraud.api import create_app
from fraud.data import load_ieee_cis
from fraud.features import build_features
from fraud.modeling import make_lgbm, save_artifacts


def test_extra_features_flow_through(tmp_path):
    p = tmp_path / "m.csv"; make_mock(3000).to_csv(p, index=False)
    df = load_ieee_cis(str(p)); X = build_features(df)
    model = make_lgbm(n_estimators=30).fit(X, df.is_fraud.values)
    save_artifacts(model, {"features": list(X.columns), "threshold": 0.1, "review_cost": 5.0, "currency": "USD",
                           "model_choice": "t", "test_metrics": {}}, tmp_path / "art")
    body = {"transaction_id": "a", "card_id": "c", "amount": 50.0, "timestamp": 10_000_000, "merchant_category": 1,
            "device_id": "gmail.com", "channel": "online", "country_mismatch": False, "card_age_days": 30.0,
            "extra": {"x_C1": 3.0}}
    with TestClient(create_app(tmp_path / "art")) as c:
        r = c.post("/score", json=body); assert r.status_code == 200
        f = r.json()["features"]
        assert f["x_C1"] == 3.0 and f["x_D2"] is None            # supplied vs missing -> NaN
        assert len(r.json()["top_reasons"]) == 3
