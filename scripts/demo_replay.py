"""Replay one real fraud episode (from the test window) through a running API.

    uvicorn fraud.api:app &      then      python scripts/demo_replay.py
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraud.data import DAY, generate_synthetic

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def post(body):
    req = urllib.request.Request(f"{BASE}/score", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


df = generate_synthetic()                                  # same seed as training -> same data
test = df[(df.ts / DAY >= 100) & (df.ts / DAY < 120)]
card = test[test.is_fraud == 1].groupby("card_id").size().sort_values().index[-1]    # card with biggest burst
hist = df[(df.card_id == card) & (df.ts / DAY < 120)].sort_values("ts")
hist = hist[hist.ts >= hist[hist.is_fraud == 1].ts.min() - 20 * DAY]                  # ~20 days of context
print(f"card {card}: replaying {len(hist)} transactions\n")
print(f"{'true':>5} {'amount':>9} {'p(fraud)':>9} {'decision':>8}  top reasons")
for r in hist.itertuples():
    out = post({"transaction_id": str(r.TransactionID), "card_id": str(r.card_id), "amount": r.amount,
                "timestamp": int(r.ts), "merchant_category": int(r.merchant_category), "device_id": r.device_id,
                "channel": "online" if r.channel_online else "pos", "country_mismatch": bool(r.country_mismatch),
                "card_age_days": float(r.card_age_days)})
    if r.is_fraud or out["decision"] == "REVIEW":
        why = ", ".join(f"{x['feature']}={x['value']:.3g}({'+' if x['shap_log_odds'] > 0 else '-'})" for x in out["top_reasons"])
        print(f"{'FRAUD' if r.is_fraud else 'legit':>5} {r.amount:9.0f} {out['fraud_probability']:9.3f} {out['decision']:>8}  {why}")
