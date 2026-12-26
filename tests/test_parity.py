"""Train/serve skew guard: the vectorised training features must equal the online API features."""
import numpy as np
import pytest
from fraud.features import FEATURES, OnlineFeatureStore, build_features


def test_offline_equals_online(small_df):
    df = small_df.sort_values("ts").reset_index(drop=True)
    off = build_features(df)
    store, rows = OnlineFeatureStore(), []
    for r in df.itertuples():                       # replay the stream in time order
        f = store.features(r.card_id, r.ts, r.amount, r.merchant_category, r.device_id,
                           r.channel_online, r.country_mismatch, r.card_age_days)
        store.commit(r.card_id, r.ts, r.amount, r.merchant_category, r.device_id)
        rows.append([f[k] for k in FEATURES])
    on = np.array(rows, dtype=float)
    np.testing.assert_allclose(off[FEATURES].to_numpy(float), on, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_features_never_use_the_future(small_df):
    """Changing a LATER transaction must not change an EARLIER transaction's features."""
    df = small_df.sort_values("ts").reset_index(drop=True)
    cid = df.card_id.value_counts().index[0]
    idx = df.index[df.card_id == cid]
    base = build_features(df)
    mod = df.copy(); mod.loc[idx[-1], "amount"] *= 100
    after = build_features(mod)
    np.testing.assert_allclose(base.loc[idx[:-1], FEATURES].to_numpy(float),
                               after.loc[idx[:-1], FEATURES].to_numpy(float), equal_nan=True)
