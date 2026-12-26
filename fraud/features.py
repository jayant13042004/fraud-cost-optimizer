"""Feature engineering.

Two implementations of the SAME features:
  * `build_features(df)`    - vectorised, for training/eval
  * `OnlineFeatureStore`    - incremental, for the API
tests/test_parity.py asserts they agree (guards against train/serve skew).

Leakage rule: a transaction's features use only that card's PAST transactions
(never the label, never the future).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

RAW_FEATURES = ["amount", "hour", "channel_online", "merchant_category", "country_mismatch", "card_age_days"]
ENGINEERED = [
    "log_amount", "is_night", "card_txn_1h", "card_txn_24h", "card_amt_sum_1h",
    "secs_since_last", "card_prior_count", "amt_ratio_to_mean", "amt_zscore",
    "new_device", "new_category",
]
FEATURES = RAW_FEATURES + ENGINEERED
MIN_HISTORY_FOR_STATS = 3     # need >=3 past txns before mean/std are meaningful
H1, H24 = 3600, 86400


def _hour(ts):
    return (np.asarray(ts) % 86400) / 3600.0


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)          # positional alignment; row order is preserved
    out = pd.DataFrame(index=df.index)
    out["amount"] = df.amount.values
    out["hour"] = _hour(df.ts.values)
    out["channel_online"] = df.channel_online.values
    out["merchant_category"] = df.merchant_category.values
    out["country_mismatch"] = df.country_mismatch.values
    out["card_age_days"] = df.card_age_days.values
    out["log_amount"] = np.log1p(df.amount.values)
    out["is_night"] = (out.hour < 6).astype(int)

    cols = {k: np.full(len(df), np.nan) for k in
            ["card_txn_1h", "card_txn_24h", "card_amt_sum_1h", "secs_since_last",
             "card_prior_count", "amt_ratio_to_mean", "amt_zscore", "new_device", "new_category"]}

    for _, idx in df.groupby("card_id", sort=False).indices.items():
        idx = idx[np.argsort(df.ts.values[idx], kind="stable")]
        t = df.ts.values[idx].astype(np.int64)
        a = df.amount.values[idx].astype(float)
        n = len(idx)
        i = np.arange(n)
        lo1 = np.searchsorted(t, t - H1, side="left")
        lo24 = np.searchsorted(t, t - H24, side="left")
        cs = np.concatenate([[0.0], np.cumsum(a)])
        cs2 = np.concatenate([[0.0], np.cumsum(a * a)])
        cols["card_txn_1h"][idx] = i - lo1
        cols["card_txn_24h"][idx] = i - lo24
        cols["card_amt_sum_1h"][idx] = cs[i] - cs[lo1]
        sl = np.full(n, np.nan); sl[1:] = np.diff(t)
        cols["secs_since_last"][idx] = sl
        cols["card_prior_count"][idx] = i
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = cs[i] / i
            var = np.maximum(cs2[i] / i - mean ** 2, 0.0)
            std = np.sqrt(var)
            ok = i >= MIN_HISTORY_FOR_STATS
            cols["amt_ratio_to_mean"][idx] = np.where(ok, a / mean, np.nan)
            cols["amt_zscore"][idx] = np.where(ok, (a - mean) / np.maximum(std, 1.0), np.nan)
        dv = pd.Series(df.device_id.values[idx]); ct = pd.Series(df.merchant_category.values[idx])
        # first-ever txn of a card has no history -> treat as "not new" (0) so it isn't flagged by default
        nd = (~dv.duplicated()).astype(int).to_numpy().copy(); nd[0] = 0
        nc = (~ct.duplicated()).astype(int).to_numpy().copy(); nc[0] = 0
        cols["new_device"][idx] = nd
        cols["new_category"][idx] = nc
    for k, v in cols.items():
        out[k] = v
    extra = [c for c in df.columns if c.startswith("x_")]      # dataset-specific pass-through features
    for c in extra:
        out[c] = df[c].values
    return out[FEATURES + extra]


class OnlineFeatureStore:
    """In-memory per-card history for the API. (Prod: Redis / feature store.)"""

    def __init__(self):
        self.hist: dict = defaultdict(list)   # card -> list[(ts, amount, device, category)]

    def features(self, card_id, ts, amount, category, device_id, channel_online, country_mismatch,
                 card_age_days=np.nan) -> dict:
        h = [x for x in self.hist[card_id] if x[0] < ts]
        n = len(h)
        t = np.array([x[0] for x in h], dtype=np.int64)
        a = np.array([x[1] for x in h], dtype=float)
        last = t.max() if n else None
        in1 = (t >= ts - H1) if n else np.array([], bool)
        in24 = (t >= ts - H24) if n else np.array([], bool)
        f = {
            "amount": float(amount), "hour": float(_hour(ts)), "channel_online": int(channel_online),
            "merchant_category": int(category), "country_mismatch": int(country_mismatch),
            "card_age_days": float(card_age_days),
            "log_amount": float(np.log1p(amount)), "is_night": int(_hour(ts) < 6),
            "card_txn_1h": int(in1.sum()), "card_txn_24h": int(in24.sum()),
            "card_amt_sum_1h": float(a[in1].sum()) if n else 0.0,
            "secs_since_last": float(ts - last) if n else np.nan,
            "card_prior_count": n,
            "amt_ratio_to_mean": np.nan, "amt_zscore": np.nan,
            "new_device": int(n > 0 and device_id not in {x[2] for x in h}),
            "new_category": int(n > 0 and category not in {x[3] for x in h}),
        }
        if n >= MIN_HISTORY_FOR_STATS:
            m, s = a.mean(), a.std()
            f["amt_ratio_to_mean"] = float(amount / m)
            f["amt_zscore"] = float((amount - m) / max(s, 1.0))
        return f

    def commit(self, card_id, ts, amount, category, device_id):
        self.hist[card_id].append((int(ts), float(amount), device_id, int(category)))
