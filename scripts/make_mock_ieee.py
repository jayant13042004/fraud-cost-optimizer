"""Write a small CSV with the same column layout as Kaggle's IEEE-CIS train_transaction.csv.

For smoke-testing the loader/pipeline WITHOUT the 684 MB file. The values are random with a weak
planted fraud signal - do not read anything into the resulting metrics.

    python scripts/make_mock_ieee.py data/mock_train_transaction.csv 60000
"""
import sys

import numpy as np
import pandas as pd


def make_mock(n: int = 60000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_cards = max(n // 12, 50)
    card = rng.integers(0, n_cards, n)
    dt = np.sort(rng.integers(86400, 183 * 86400, n))
    fraud = (rng.random(n) < 0.035).astype(int)
    amt = np.exp(rng.normal(4.0 + 0.8 * fraud, 1.0, n)).round(2)
    d = pd.DataFrame({"TransactionID": 2987000 + np.arange(n), "isFraud": fraud, "TransactionDT": dt,
                      "TransactionAmt": amt, "ProductCD": rng.choice(list("WCRHS"), n),
                      "card1": 1000 + card, "card2": 100 + card % 400, "card3": 150.0,
                      "card4": rng.choice(["visa", "mastercard", "discover", None], n),
                      "card5": 100.0 + card % 60, "card6": rng.choice(["debit", "credit", None], n),
                      "addr1": 200 + card % 90, "addr2": 87.0,
                      "dist1": np.where(rng.random(n) < 0.6, np.nan, rng.exponential(50, n)), "dist2": np.nan,
                      "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "anonymous.com", None], n),
                      "R_emaildomain": rng.choice(["gmail.com", "yahoo.com", None, None], n)})
    d["D1"] = np.where(rng.random(n) < 0.1, np.nan, (dt / 86400 - (card % 150)).clip(0).round())
    for i in range(1, 15):
        d[f"C{i}"] = rng.poisson(1 + 2 * fraud * (i == 1), n).astype(float)
    for i in range(2, 16):
        d[f"D{i}"] = np.where(rng.random(n) < 0.5, np.nan, rng.exponential(30, n).round())
    for i in range(1, 10):
        d[f"M{i}"] = rng.choice(["T", "F", None], n)
    return d


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/mock_train_transaction.csv"
    make_mock(int(sys.argv[2]) if len(sys.argv) > 2 else 60000).to_csv(out, index=False)
    print("wrote", out)
