"""Live demo: cost-based fraud decisions.   Run:  streamlit run streamlit_app/app.py

IMPORTANT: the model scored here is trained on SIMULATED data (so the form has a few simple fields).
The real-data (IEEE-CIS) results are in the last tab, loaded from `reports_ieee/`.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraud import cost as C                                   # noqa: E402
from fraud.data import DAY, generate_synthetic                # noqa: E402
from fraud.features import OnlineFeatureStore, build_features  # noqa: E402

DEMO, IEEE = ROOT / "demo_artifacts", ROOT / "reports_ieee"
st.set_page_config(page_title="Fraud detection: cost-based decisions", page_icon="🛡️", layout="wide")

WHY = {  # plain-English hints for the SHAP reasons
    "card_amt_sum_1h": "money spent on this card in the last hour", "hour": "time of day",
    "secs_since_last": "seconds since the card's previous transaction", "country_mismatch": "card/transaction country differ",
    "card_age_days": "age of the card account", "amt_ratio_to_mean": "amount vs the card's usual spend",
    "amt_zscore": "how unusual the amount is for this card", "amount": "transaction amount",
    "log_amount": "transaction amount (log)", "card_txn_1h": "transactions on this card in the last hour",
    "card_txn_24h": "transactions on this card in the last 24 hours", "new_device": "first time this device is seen on the card",
    "new_category": "first time this merchant category is used on the card", "is_night": "night-time transaction",
    "channel_online": "online (1) vs in-person (0)", "merchant_category": "merchant category", "card_prior_count": "how many past transactions we know",
}


@st.cache_resource
def load_model():
    return lgb.Booster(model_file=str(DEMO / "model.txt")), json.loads((DEMO / "meta.json").read_text())


@st.cache_data(show_spinner="Simulating 230k card transactions (one-off, ~10 s)...")
def load_data():
    booster, meta = load_model()
    df = generate_synthetic()
    X = build_features(df)
    return df, X, booster.predict(X[meta["features"]])


def score_one(store, card, ts, amount, cat, dev, online, mismatch, age):
    booster, meta = load_model()
    f = store.features(card, ts, amount, cat, dev, online, mismatch, age)
    store.commit(card, ts, amount, cat, dev)
    x = np.array([[f[k] for k in meta["features"]]], dtype=float)
    return float(booster.predict(x)[0]), booster.predict(x, pred_contrib=True)[0][:-1], x[0]


def reasons_chart(contrib, x, names, n=6):
    order = np.argsort(-np.abs(contrib))[:n][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh([f"{names[i]} = {x[i]:.3g}" for i in order], contrib[order],
            color=["#d9534f" if c > 0 else "#5b9bd5" for c in contrib[order]])
    ax.set_xlabel("push on fraud risk (log-odds):  red = towards fraud, blue = away")
    fig.tight_layout()
    return fig


booster, meta = load_model()
THR, REVIEW = meta["threshold"], meta["review_cost"]
names = meta["features"]

st.title("🛡️ Transaction fraud detection with cost-based decisions")
st.info("**Read me:** the live model below is trained on **simulated** card data (so the demo has a handful of "
        "simple inputs). My **real-data results on the IEEE-CIS dataset** are in the last tab.", icon="ℹ️")
st.caption(f"Decision rule: send to review if P(fraud) ≥ **{THR:.3f}**, the threshold that minimised total cost "
           f"(missed fraud = the amount lost, false alarm = ₹{REVIEW:g} review).")

t1, t2, t3, t4 = st.tabs(["① Replay a fraud burst", "② Score your own transaction", "③ Cost explorer", "④ Real results (IEEE-CIS)"])

# ------------------------------------------------------------------ tab 1
with t1:
    df, X, P = load_data()
    st.write("Pick a simulated card that was attacked in the held-out test window (days 100-120). "
             "Its transactions are replayed **in time order**, exactly as the API would see them.")
    test = df[(df.ts / DAY >= 100) & (df.ts / DAY < 120) & (df.is_fraud == 1)]
    top = test.groupby("card_id").size().sort_values(ascending=False).head(25)
    card = st.selectbox("Card", list(top.index), format_func=lambda c: f"Card {c}  ({top[c]} fraudulent transactions)")
    h = df[(df.card_id == card) & (df.ts / DAY < 120)].sort_values("ts")
    h = h[h.ts >= h[h.is_fraud == 1].ts.min() - 20 * DAY]
    store, rows, contribs = OnlineFeatureStore(), [], []
    for r in h.itertuples():
        p, ct, x = score_one(store, r.card_id, r.ts, r.amount, r.merchant_category, r.device_id,
                             r.channel_online, r.country_mismatch, r.card_age_days)
        rows.append({"day": int(r.ts // DAY), "time": f"{int(r.ts % DAY // 3600):02d}:{int(r.ts % 3600 // 60):02d}",
                     "amount (₹)": round(r.amount), "truly fraud": bool(r.is_fraud), "P(fraud)": round(p, 3),
                     "decision": "REVIEW" if p >= THR else "approve"})
        contribs.append((ct, x))
    res = pd.DataFrame(rows)
    fr = res[res["truly fraud"]]
    caught = fr[fr.decision == "REVIEW"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fraud transactions", len(fr))
    c2.metric("Caught (sent to review)", len(caught))
    c3.metric("₹ protected", f"{caught['amount (₹)'].sum():,.0f}")
    c4.metric("False alarms", int(((~res["truly fraud"]) & (res.decision == "REVIEW")).sum()))
    st.dataframe(res.style.apply(lambda s: ["background-color:#ffe3e0" if s["truly fraud"] else "" for _ in s], axis=1),
                 width="stretch", height=330)
    interesting = [i for i, r in res.iterrows() if r["truly fraud"] or r.decision == "REVIEW"]
    if interesting:
        i = st.selectbox("Explain a transaction", interesting,
                         format_func=lambda i: f"day {res.day[i]} {res.time[i]}  ₹{res['amount (₹)'][i]:,}  "
                                               f"P={res['P(fraud)'][i]}  ({'FRAUD' if res['truly fraud'][i] else 'legit'})")
        ct, x = contribs[i]
        st.pyplot(reasons_chart(ct, x, names))
        st.caption("Top reasons: " + "; ".join(f"**{names[j]}** ({WHY.get(names[j], '')})"
                                               for j in np.argsort(-np.abs(ct))[:3]))

# ------------------------------------------------------------------ tab 2
with t2:
    st.write("Describe a card and a new transaction. The app builds a small history for the card, "
             "computes the same live features as the API, then scores it.")
    a, b = st.columns(2)
    with a:
        st.subheader("The card's normal behaviour")
        typical = st.number_input("Typical transaction amount (₹)", 100, 50000, 800, step=100)
        age = st.number_input("Card account age (days)", 30, 4000, 900)
        k = st.slider("Transactions in the last hour (before this one)", 0, 8, 0)
        mins = st.slider("Minutes since the previous transaction", 1, 120, 30)
    with b:
        st.subheader("The new transaction")
        amount = st.number_input("Amount (₹)", 1, 200000, 6000, step=500)
        hour = st.slider("Hour of day", 0, 23, 2)
        online = st.radio("Channel", ["online", "in person"], horizontal=True) == "online"
        cat = st.selectbox("Merchant category", list(range(10)), index=7,
                           help="This demo's usual categories for the card are 1 and 2; 7 and 8 are the risky ones in the simulation.")
        new_dev = st.checkbox("New device (never seen on this card)", value=True)
        mismatch = st.checkbox("Card country ≠ transaction country", value=False)
    rng = np.random.default_rng(1)
    T, store, cid = 150 * DAY + hour * 3600, OnlineFeatureStore(), "you"
    for i in range(12):                                         # ~6 days of ordinary history
        store.commit(cid, T - 6 * DAY + i * int(0.45 * DAY), typical * rng.uniform(0.8, 1.2), 1 + i % 2, "dev-A")
    for j in range(k):                                          # burst in the last hour(ish)
        store.commit(cid, T - int((mins + 5 * (k - 1 - j)) * 60), typical * rng.uniform(0.8, 1.2), 1, "dev-A")
    p, ct, x = score_one(store, cid, T, float(amount), int(cat), "dev-NEW" if new_dev else "dev-A",
                         int(online), int(mismatch), float(age))
    m1, m2, m3 = st.columns(3)
    m1.metric("P(fraud)", f"{p:.1%}")
    m2.metric("Decision", "🚩 REVIEW" if p >= THR else "✅ APPROVE")
    m3.metric("Expected loss if approved", f"₹{p * amount:,.0f}", delta=f"review costs ₹{REVIEW:g}", delta_color="off")
    st.caption(f"Threshold {THR:.3f}. Rule of thumb behind it: when (probability × amount) is bigger than the ₹{REVIEW:g} "
               "review cost, reviewing is cheaper than risking the loss. Big amounts are therefore flagged at low probabilities.")
    st.pyplot(reasons_chart(ct, x, names))

# ------------------------------------------------------------------ tab 3
with t3:
    df, X, P = load_data()
    st.write("**The point of the project:** the best threshold depends on money, not on 0.5. "
             "Change the review cost and watch the optimal threshold move (simulated test window, days 100-120).")
    rc = st.select_slider("Cost of one manual review (₹)", [10, 25, 50, 100, 250, 500, 1000, 2500], value=100)
    mk = (df.ts / DAY >= 100) & (df.ts / DAY < 120)
    y, am, sc = df.is_fraud.values[mk], df.amount.values[mk], P[mk]
    g, cv = C.cost_curve(y, am, sc, review_cost=rc)
    i = int(np.argmin(cv)); t_best = g[i]
    none = C.total_cost(y, am, np.zeros(len(y), bool), rc)
    at50 = C.total_cost(y, am, sc >= 0.5, rc)
    fl = sc >= t_best
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Optimal threshold", f"{t_best:.3f}")
    k2.metric("Saving vs approve-all", f"{100 * (1 - cv[i] / none):.0f}%")
    k3.metric("Saving at default 0.5", f"{100 * (1 - at50 / none):.0f}%")
    k4.metric("Share flagged / precision", f"{100 * fl.mean():.1f}% / {y[fl].mean() if fl.any() else 0:.0%}")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(g, cv / 1e3); ax.axvline(t_best, color="g", ls="--", label=f"optimum {t_best:.3f}")
    ax.axvline(0.5, color="gray", ls=":", label="default 0.5"); ax.set_xscale("log")
    ax.set_xlabel("threshold (log scale)"); ax.set_ylabel("total cost (₹ thousand)"); ax.legend(); ax.grid(alpha=.3)
    st.pyplot(fig)
    st.caption("Exploration only: the threshold here is picked on the same window it is evaluated on, so it is a little optimistic. "
               "The project's headline numbers pick the threshold on a separate validation window.")

# ------------------------------------------------------------------ tab 4
with t4:
    st.subheader("Results on the real IEEE-CIS Fraud Detection dataset (590K transactions)")
    md = IEEE / "results.md"
    if not md.exists():
        st.warning("Add your real-data report to a `reports_ieee/` folder (copy `results.md` and `figures/` into it).")
    else:
        for f, cap in [("05_cost_curve.png", "Total cost vs threshold"), ("07_drift.png", "Later windows + PSI monitor"),
                       ("04_shap_summary.png", "SHAP summary"), ("06_local_explanation.png", "One flagged transaction explained"),
                       ("03_importance.png", "Feature importance"), ("02_pr_curves.png", "PR curves by imbalance strategy"),
                       ("01_eda.png", "EDA")]:
            if (IEEE / "figures" / f).exists():
                with st.expander(cap, expanded=f in ("05_cost_curve.png", "07_drift.png")):
                    st.image(str(IEEE / "figures" / f))
        with st.expander("Full tables (auto-generated results.md)"):
            st.markdown(md.read_text(encoding="utf-8"))
