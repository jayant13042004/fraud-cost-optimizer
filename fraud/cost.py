"""Business-cost decision logic.

ASSUMPTIONS (change in one place):
  * Missed fraud (false negative)  -> we lose the transaction amount.
  * False alarm   (false positive) -> fixed manual-review cost REVIEW_COST (Rs 100).
  * Caught fraud / correctly approved -> cost 0 (the review is a cost of fraud ops
    that we'd pay anyway; keeping TP free matches the brief).
"""
from __future__ import annotations

import numpy as np

REVIEW_COST = 100


def total_cost(y, amount, flagged, review_cost: float = REVIEW_COST) -> float:
    y = np.asarray(y).astype(bool); flagged = np.asarray(flagged).astype(bool)
    amount = np.asarray(amount, dtype=float)
    fn = amount[(~flagged) & y].sum()
    fp = (flagged & ~y).sum() * review_cost
    return float(fn + fp)


def cost_curve(y, amount, score, review_cost: float = REVIEW_COST, grid=None):
    """Total cost at every threshold. Returns (thresholds, costs)."""
    grid = np.geomspace(1e-4, 0.99, 300) if grid is None else grid   # log grid: optimal thresholds are often tiny
    costs = np.array([total_cost(y, amount, score >= t, review_cost) for t in grid])
    return grid, costs


def best_threshold(y, amount, score, review_cost: float = REVIEW_COST):
    grid, costs = cost_curve(y, amount, score, review_cost)
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def amount_aware_flag(prob, amount, review_cost: float = REVIEW_COST):
    """Theory-optimal rule for CALIBRATED probabilities: review iff p * amount > review_cost.
    The cost-optimal probability threshold is therefore review_cost / amount: low for big
    transactions, high for small ones."""
    return np.asarray(prob) * np.asarray(amount) > review_cost
