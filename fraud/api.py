"""FastAPI scoring service.

POST /score  -> fraud probability, REVIEW/APPROVE decision (cost-optimal threshold),
                top-3 SHAP reasons (LightGBM TreeSHAP via pred_contrib, no extra deps).
Per-card history lives in an in-memory store (production: Redis / feature store).
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fraud.features import OnlineFeatureStore

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "demo_artifacts"


class Transaction(BaseModel):
    transaction_id: str
    card_id: str
    amount: float = Field(gt=0, description="Transaction amount in INR")
    timestamp: int = Field(ge=0, description="Epoch seconds; hour-of-day = timestamp mod 86400")
    merchant_category: int = Field(ge=0, le=9)
    device_id: str
    channel: str = Field(pattern="^(online|pos)$")
    country_mismatch: bool = False
    card_age_days: Optional[float] = Field(default=None, description="Static card attribute, if known")
    extra: dict[str, Optional[float]] = Field(
        default_factory=dict, description="Dataset-specific features the model expects (names start with x_)")


class Reason(BaseModel):
    feature: str
    value: Optional[float]
    shap_log_odds: float
    direction: str


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: str
    threshold: float
    top_reasons: list[Reason]
    features: dict


def create_app(model_dir: str | Path | None = None) -> FastAPI:
    model_dir = Path(model_dir or os.getenv("MODEL_DIR", DEFAULT_DIR))
    state: dict = {}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["booster"] = lgb.Booster(model_file=str(model_dir / "model.txt"))
        state["meta"] = json.loads((model_dir / "meta.json").read_text())
        state["store"] = OnlineFeatureStore()
        yield

    app = FastAPI(title="Fraud scoring (cost-based decisions)", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model-info")
    def model_info():
        m = state["meta"]
        return {k: m[k] for k in ("features", "threshold", "review_cost", "currency", "model_choice", "test_metrics")}

    @app.post("/score", response_model=ScoreResponse)
    def score(txn: Transaction, commit: bool = Query(True, description="Add this txn to the card's history")):
        meta, booster, store = state["meta"], state["booster"], state["store"]
        with lock:
            f = store.features(txn.card_id, txn.timestamp, txn.amount, txn.merchant_category, txn.device_id,
                               int(txn.channel == "online"), int(txn.country_mismatch),
                               np.nan if txn.card_age_days is None else txn.card_age_days)
            if commit:
                store.commit(txn.card_id, txn.timestamp, txn.amount, txn.merchant_category, txn.device_id)
        names = meta["features"]
        for k in names:                                   # extra (x_*) features come from the caller
            if k not in f:
                v = txn.extra.get(k)
                f[k] = np.nan if v is None else float(v)
        x = np.array([[f[k] for k in names]], dtype=float)
        try:
            p = float(booster.predict(x)[0])
            contrib = booster.predict(x, pred_contrib=True)[0][:-1]       # last column = bias
        except Exception as e:                                           # pragma: no cover
            raise HTTPException(500, f"scoring failed: {e}")
        top = np.argsort(-np.abs(contrib))[:3]
        reasons = [Reason(feature=names[i], value=None if np.isnan(x[0, i]) else float(x[0, i]),
                          shap_log_odds=float(contrib[i]),
                          direction="increases_risk" if contrib[i] > 0 else "decreases_risk") for i in top]
        return ScoreResponse(transaction_id=txn.transaction_id, fraud_probability=p,
                             decision="REVIEW" if p >= meta["threshold"] else "APPROVE",
                             threshold=meta["threshold"], top_reasons=reasons,
                             features={k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in f.items()})

    return app


app = create_app()
