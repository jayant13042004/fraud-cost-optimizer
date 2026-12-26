"""Population Stability Index (PSI) drift monitor (with a dedicated missing-value bin).

PSI = sum((cur% - ref%) * ln(cur% / ref%)) over bins fixed on the REFERENCE data.
Rule of thumb: <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift -> investigate/retrain.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONITORED = ["amount", "amt_ratio_to_mean", "card_txn_1h", "secs_since_last", "hour",
             "new_device", "country_mismatch", "channel_online", "score"]


def make_bins(ref: pd.Series, n_bins: int = 10) -> np.ndarray:
    ref = ref.dropna()
    u = np.unique(ref)
    if len(u) <= 2:                          # binary / constant feature: split between the two values
        mid = u.mean() if len(u) == 2 else u[0] + 0.5
        return np.array([-np.inf, mid, np.inf])
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(ref: pd.Series, cur: pd.Series, edges: np.ndarray | None = None, eps: float = 1e-4) -> float:
    """PSI with an explicit MISSING bin, so a rising share of NaNs (e.g. cards with no history) counts as drift.
    Shares are fractions of ALL rows, so the non-missing bins plus the missing bin sum to 1."""
    edges = make_bins(ref) if edges is None else edges

    def shares(s: pd.Series) -> np.ndarray:
        n = max(len(s), 1)
        return np.append(np.histogram(s.dropna(), edges)[0] / n, s.isna().sum() / n)

    r, c = np.clip(shares(ref), eps, None), np.clip(shares(cur), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_report(ref: pd.DataFrame, windows: dict, cols=MONITORED) -> pd.DataFrame:
    """Rows = features, columns = window names."""
    out = {}
    for name, cur in windows.items():
        out[name] = {c: psi(ref[c], cur[c], make_bins(ref[c])) for c in cols if c in ref}
    return pd.DataFrame(out)


def status(v: float) -> str:
    return "ALERT" if v > 0.25 else "WARN" if v > 0.1 else "ok"
