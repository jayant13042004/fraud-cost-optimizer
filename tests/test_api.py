import pytest
from fastapi.testclient import TestClient
from fraud.api import create_app

TXN = {"transaction_id": "t1", "card_id": "c1", "amount": 2500.0, "timestamp": 100_000_000,
       "merchant_category": 7, "device_id": "dev-A", "channel": "online", "country_mismatch": True}


@pytest.fixture()
def client(model_dir):
    with TestClient(create_app(model_dir)) as c:
        yield c


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["review_cost"] == 100.0 and "threshold" in info


def test_score_contract(client):
    r = client.post("/score", json=TXN); assert r.status_code == 200
    b = r.json()
    assert 0.0 <= b["fraud_probability"] <= 1.0
    assert b["decision"] in {"REVIEW", "APPROVE"}
    assert (b["decision"] == "REVIEW") == (b["fraud_probability"] >= b["threshold"])
    assert len(b["top_reasons"]) == 3
    mags = [abs(x["shap_log_odds"]) for x in b["top_reasons"]]
    assert mags == sorted(mags, reverse=True)


def test_velocity_state_is_updated(client):
    first = client.post("/score", json=TXN).json()["features"]
    second = client.post("/score", json={**TXN, "transaction_id": "t2", "timestamp": TXN["timestamp"] + 60}).json()["features"]
    assert first["card_txn_1h"] == 0 and second["card_txn_1h"] == 1
    assert second["secs_since_last"] == 60


def test_commit_false_does_not_change_state(client):
    client.post("/score?commit=false", json=TXN)
    again = client.post("/score", json={**TXN, "timestamp": TXN["timestamp"] + 5}).json()["features"]
    assert again["card_txn_1h"] == 0


@pytest.mark.parametrize("patch", [{"amount": -5}, {"channel": "phone"}, {"merchant_category": 99}])
def test_validation_errors(client, patch):
    assert client.post("/score", json={**TXN, **patch}).status_code == 422
