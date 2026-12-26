"""Model builders shared by the training script, tests and the API artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=7, n_jobs=4, verbose=-1)


def make_logreg(class_weight=None):
    # median-impute (+ missing flags) because several features are NaN for new cards
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight=class_weight))


def make_lgbm(scale_pos_weight: float = 1.0, **kw):
    return lgb.LGBMClassifier(scale_pos_weight=scale_pos_weight, **{**LGB_PARAMS, **kw})


def metrics(y, p) -> dict:
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}


def save_artifacts(model: lgb.LGBMClassifier, meta: dict, out_dir: str | Path):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out / "model.txt"))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
