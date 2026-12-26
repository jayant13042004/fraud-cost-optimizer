# Transaction Fraud Detection with Cost-Based Decisions

A fraud model plus a scoring API where the **decision threshold is chosen by business cost, not accuracy**.
Evaluated on the real **IEEE-CIS Fraud Detection** dataset (~590K transactions, 3.5% fraud) with a time-based split.

**Live demo:** `<[your Streamlit URL](https://fraud-cost-optimizer-jayant.streamlit.app/)>` &nbsp;|&nbsp; **Code:** this repo

> **Two datasets, on purpose.** All results below are from **IEEE-CIS (real data)**. The live demo and API are served
> from a model trained on a **simulator** (`fraud/data.py`), because the real model needs ~45 anonymised inputs
> (`C1..C14`, `D2..D15`, ...) that make a poor interactive form. Same code, same method; the Streamlit app's last tab shows the real results.

## Results on IEEE-CIS (time-based split: train days 0-80, validate 80-100, test 100-120)

| Question | Finding |
|---|---|
| Does a random split mislead? | Yes. On days 120-180 a random split reports PR-AUC **0.629**, the honest time split **0.476** (about 32% inflated). |
| Model | LightGBM validation **PR-AUC 0.519**, ROC-AUC 0.890 (no-skill = 0.035). Test window PR-AUC **0.554**. |
| Logistic regression | PR-AUC 0.168. The heavy-tailed count features need transforms it doesn't get; LightGBM is ~3x better. |
| What drove the gain? | Rebuilding the customer id and adding the `C`/`D` count and time-delta columns: PR-AUC **0.17 → 0.52**. My own velocity/deviation features added only about **+0.015** on top (0.504 → 0.519). |
| Imbalance strategy (3 seeds) | Plain model 0.513, undersampling 0.501, sqrt class weight 0.503, SMOTE 0.497, full class weight 0.488. **Nothing beat doing nothing**, so the plain model is deployed. |
| Cost-based threshold (review = $5, missed fraud = amount) | On the untouched test window the cost-optimal threshold (**0.02**) cuts fraud loss by **70.8%** vs approving everything, against 19.1% at the default 0.5 and 36.2% at the F1-optimal threshold. |
| Amount-aware rule (review iff P x amount > $5) | **79.3%** saving while flagging 16% of transactions (vs 23% for the single threshold). |
| Drift (frozen model, later windows) | PR-AUC 0.554 → 0.513 → 0.445 → 0.467; cost saving 71% → 63%. **PSI on inputs stayed below 0.04**: input PSI missed this mild concept drift, so a label-based check is needed alongside it. |

![cost curve](reports_ieee/figures/05_cost_curve.png)
![drift](reports_ieee/figures/07_drift.png)

Full auto-generated tables: [`reports_ieee/results.md`](reports_ieee/results.md).

### Honest caveats
- The cost-optimal rule sends **23% of transactions to review at 16% precision**. That follows from a $5 review cost against ~$100 average fraud;
  a real team with limited reviewers would cap the flagged share. The review cost is an assumption (`fraud/cost.py`).
- `V1..V339` columns are not used; IEEE-CIS has no true customer id, so the entity is reconstructed (card, address, account-start day).
- Single validation window; no retraining loop; label delay is not modelled.

## How it works

| Step | Where | What |
|---|---|---|
| Split | `fraud/train.py` | Train / validation / test / later windows, all by time. |
| Features | `fraud/features.py` | Velocity, time since last, amount vs the entity's own history, new device/category; plus dataset columns (`x_*`). Past-only by construction. |
| Baselines + imbalance | `fraud/train.py` | LogReg vs LightGBM; none / class weights / undersampling / SMOTE x 3 seeds; PR-AUC is the headline metric. |
| Cost threshold | `fraud/cost.py` | Total cost vs threshold on a log grid; picked on validation, applied once to test. |
| Explainability | `fraud/train.py`, `fraud/api.py` | SHAP summary + per-transaction top-3 reasons (LightGBM `pred_contrib`). |
| Drift | `fraud/drift.py` | PSI on key features (with a missing-value bin) over later windows. |
| Serving | `fraud/api.py`, `Dockerfile` | FastAPI `/score`: probability, decision, top-3 reasons, live per-card history. |
| Demo | `streamlit_app/app.py` | Replay a fraud burst, score your own transaction, cost explorer, real results. |

Tests (19) include **train/serve feature parity** and a **no-future-leakage** check.

## Run it

```bash
pip install -r requirements-dev.txt
python -m pytest -q                                   # 19 tests
streamlit run streamlit_app/app.py                    # demo (uses demo_artifacts/)

# train on the simulator (instant) ...
python -m fraud.train
# ... or on real data (download train_transaction.csv from Kaggle into data/, set REVIEW_COST = 5.0 in fraud/cost.py)
python -m fraud.train data/train_transaction.csv

# API (serves the demo model)
MODEL_DIR=demo_artifacts uvicorn fraud.api:app        # Windows PowerShell: $env:MODEL_DIR="demo_artifacts"; uvicorn fraud.api:app
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

`python scripts/make_mock_ieee.py` writes a small fake file with the IEEE column layout for smoke-testing the loader.
