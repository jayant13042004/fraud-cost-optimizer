"""Data: a synthetic generator (default) and a loader for the real IEEE-CIS data.

Canonical schema used everywhere downstream:
    TransactionID, ts (seconds since start), card_id, amount (INR),
    merchant_category (int 0-9), device_id (str), channel_online (0/1),
    country_mismatch (0/1), card_age_days, is_fraud (0/1)
    Optional extra columns starting with `x_` are passed straight through as model features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400


def _ramp(day: float, start: int = 120, length: int = 60) -> float:
    """0 before `start`, rises linearly to 1 over `length` days -> concept drift."""
    return float(np.clip((day - start) / length, 0, 1))


def generate_synthetic(n_cards: int = 5000, days: int = 180, n_fraud_episodes: int = 650,
                       seed: int = 42) -> pd.DataFrame:
    """Synthetic card transactions with realistic fraud behaviour *and* drift.

    Legit: each card has a typical spend level, favourite categories, home hours,
    1-2 devices, occasional shopping "sessions" (several txns in minutes) and a few
    night-owl cards -> legit traffic overlaps with fraud on every single signal.
    Fraud: compromised cards (concentrated on a vulnerable subset) see a lone txn or a
    burst of higher-value, mostly-online, often-night, often-new-device transactions.
    From day 120 (festive season) legit volume/amounts/online share rise AND fraudsters
    adapt (smaller amounts, daytime, slower bursts, reuse of known devices), so a frozen
    model decays and drift monitors have something to see.
    """
    rng = np.random.default_rng(seed)
    rows = []

    card_mu = rng.normal(6.4, 0.6, n_cards)                    # log-amount level (~Rs 600)
    card_rate = rng.gamma(3.0, 10.0, n_cards) * days / 180     # avg ~30 txns / card
    card_online = rng.uniform(0.15, 0.85, n_cards)
    night_owl = rng.random(n_cards) < 0.12
    card_hour = np.where(night_owl, rng.uniform(21, 27, n_cards) % 24, rng.uniform(11, 20, n_cards))
    card_age = rng.integers(30, 4000, n_cards)                 # static attribute: account age (days)
    fav_cats = [rng.choice(10, 3, replace=False) for _ in range(n_cards)]

    for c in range(n_cards):
        n = max(int(rng.poisson(card_rate[c])), 3)
        d = rng.uniform(0, days, n)
        extra = rng.poisson(card_rate[c] * (60 / 180) * 0.8)   # festive-season volume rise (day 120+)
        d = np.concatenate([d, rng.uniform(120, days, extra)]) if days > 120 else d
        ts = (np.floor(d) * DAY).astype(np.int64)
        hour = np.where(rng.random(len(d)) < 0.08, rng.uniform(0, 24, len(d)),
                        (rng.normal(card_hour[c], 2.5, len(d))) % 24)
        ts = ts + (hour * 3600 + rng.uniform(0, 3599, len(d))).astype(np.int64)
        # shopping sessions: some txns spawn 1-3 follow-ups within minutes (legit velocity!)
        sess = rng.random(len(ts)) < 0.10
        follow = [ts[i] + np.cumsum(rng.uniform(60, 900, rng.integers(1, 4))) for i in np.where(sess)[0]]
        if follow:
            ts = np.concatenate([ts] + follow).astype(np.int64)
        n = len(ts)
        r = np.clip((ts / DAY - 120) / 60, 0, 1)
        amt = np.exp(rng.normal(card_mu[c], 0.7, n)) * (1 + 0.5 * r)
        cat = np.where(rng.random(n) < 0.8, rng.choice(fav_cats[c], n), rng.integers(0, 10, n))
        dev = rng.choice([f"d{c}_0", f"d{c}_1"], n, p=[0.85, 0.15]).astype(object)
        new = rng.random(n) < 0.04                              # legit new phone/browser
        dev[new] = [f"d{c}_n{i}" for i in range(new.sum())]
        online = rng.random(n) < np.clip(card_online[c] + 0.25 * r, 0, 0.95)
        rows.append(pd.DataFrame({
            "ts": ts, "card_id": c, "amount": amt.round(2), "merchant_category": cat,
            "device_id": dev, "channel_online": online.astype(int),
            "country_mismatch": (rng.random(n) < 0.04).astype(int), "is_fraud": 0}))

    # fraud episodes concentrate on a vulnerable subset of cards (e.g. leaked BIN / merchant breach)
    vulnerable = rng.choice(n_cards, n_cards // 6, replace=False)
    for e in range(n_fraud_episodes):
        c = int(rng.choice(vulnerable)) if rng.random() < 0.7 else int(rng.integers(0, n_cards))
        start_day = rng.uniform(5, days - 1)
        r = _ramp(start_day)
        k = 1 if rng.random() < 0.45 else int(rng.integers(2, 7))      # lone vs burst
        gap_mean = (12 + 60 * r) * 60                                  # bursts slow down
        hour0 = (rng.uniform(0, 5) if rng.random() < 0.45 - 0.20 * r else rng.uniform(8, 23))
        t0 = int(start_day) * DAY + hour0 * 3600
        ts = (t0 + np.cumsum(rng.exponential(gap_mean, k))).astype(np.int64)
        amt = np.exp(rng.normal(card_mu[c] + 0.8 - 0.5 * r, 0.8, k)) * (1 + 0.5 * r)
        hi_cat = rng.random(k) < 0.45 - 0.20 * r
        cat = np.where(hi_cat, rng.choice([7, 8], k), rng.integers(0, 10, k))
        new_dev = rng.random(k) < 0.65 - 0.25 * r
        dev = np.where(new_dev, f"fd{e}", f"d{c}_0")
        rows.append(pd.DataFrame({
            "ts": ts, "card_id": c, "amount": amt.round(2), "merchant_category": cat,
            "device_id": dev, "channel_online": (rng.random(k) < 0.8).astype(int),
            "country_mismatch": (rng.random(k) < 0.35 - 0.15 * r).astype(int), "is_fraud": 1}))

    df = pd.concat(rows, ignore_index=True)
    df = df[df.ts < days * DAY]
    df = df.sort_values(["card_id", "ts", "is_fraud"]).drop_duplicates(["card_id", "ts"])
    df["card_age_days"] = card_age[df.card_id.values]
    df = df.sort_values("ts").reset_index(drop=True)
    df.insert(0, "TransactionID", np.arange(len(df)))
    df["amount"] = df["amount"].clip(lower=1.0)
    return df


def _codes(s: pd.Series, top: int | None = None) -> np.ndarray:
    """Label-free integer codes for a categorical column (NaN stays NaN). Rare levels -> 'other'."""
    if top is not None:
        keep = s.value_counts().index[:top]
        s = s.where(s.isin(keep) | s.isna(), "other")
    c = pd.Categorical(s).codes.astype("float32")
    c[c == -1] = np.nan
    return c


def load_ieee_cis(transaction_csv: str) -> pd.DataFrame:
    """Map Kaggle IEEE-CIS `train_transaction.csv` onto the canonical schema (+ extra `x_*` columns).

    Key upgrades over the first version:
      * REAL-ISH CLIENT ID: IEEE-CIS has no customer id. The well-known community trick is to group by
        card1-card6 + addr1/addr2 + the day the account started (= day of txn - D1). That gives a
        much better 'entity' for velocity / deviation features than card1+card2+addr1.
      * card_age_days = D1 (days since the card's first transaction), not the ID-like `card1`.
      * Extra signal columns are passed through as `x_*`: C1-C14 (counts), D2-D15 (time deltas),
        M1-M9 (match flags), dist1/dist2, addr1/addr2, card4/card6 and email-domain codes.
      * V1-V339 are NOT loaded (memory/simplicity); adding the best few is a natural next step.

    Caveats: amounts are USD (set REVIEW_COST accordingly); `channel_online` is constant here and is
    dropped automatically by train.py; D-columns can drift with calendar time.
    Not validated against the full Kaggle file by the author of this repo - see README.
    """
    C_COLS = [f"C{i}" for i in range(1, 15)]
    D_COLS = [f"D{i}" for i in range(2, 16)]
    M_COLS = [f"M{i}" for i in range(1, 10)]
    base = ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2", "card3",
            "card4", "card5", "card6", "addr1", "addr2", "dist1", "dist2", "P_emaildomain",
            "R_emaildomain", "D1", "isFraud"]
    d = pd.read_csv(transaction_csv, usecols=base + C_COLS + D_COLS + M_COLS)

    day = d.TransactionDT / DAY
    start = np.floor(day - d.D1).where(d.D1.notna(), -1)          # account start day (-1 = unknown)
    key = pd.DataFrame({"c1": d.card1, "c2": d.card2, "c3": d.card3, "c4": d.card4.fillna("na"),
                        "c5": d.card5, "c6": d.card6.fillna("na"), "a1": d.addr1, "a2": d.addr2,
                        "s": start})
    card_id = key.groupby(list(key.columns), dropna=False, sort=False).ngroup()

    out = pd.DataFrame({
        "TransactionID": d.TransactionID,
        "ts": d.TransactionDT.astype(np.int64),
        "card_id": card_id.values,
        "amount": d.TransactionAmt,
        "merchant_category": d.ProductCD.astype("category").cat.codes,
        "device_id": d.P_emaildomain.fillna("unk"),                # proxy: purchaser email domain
        "channel_online": 1,                                        # constant here; auto-dropped
        "country_mismatch": (d.P_emaildomain.notna() & d.R_emaildomain.notna()
                             & (d.P_emaildomain != d.R_emaildomain)).astype(int),
        "card_age_days": d.D1.astype("float32"),
        "is_fraud": d.isFraud})
    for c in C_COLS + D_COLS + ["dist1", "dist2", "addr1", "addr2"]:
        out[f"x_{c}"] = d[c].astype("float32")
    for c in M_COLS:
        out[f"x_{c}"] = d[c].map({"T": 1.0, "F": 0.0}).astype("float32")
    out["x_card4"] = _codes(d.card4)
    out["x_card6"] = _codes(d.card6)
    out["x_P_email"] = _codes(d.P_emaildomain, top=30)
    out["x_R_email"] = _codes(d.R_emaildomain, top=30)
    return out.sort_values("ts").reset_index(drop=True)
