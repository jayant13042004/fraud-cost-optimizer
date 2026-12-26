"""End-to-end experiment: python -m fraud.train   (~1-2 min on a laptop)

Produces artifacts/{model.txt,meta.json}, reports/results.md, reports/figures/*.png
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, precision_recall_curve, recall_score, precision_score

from fraud import cost as C
from fraud import drift as D
from fraud.data import DAY, generate_synthetic
from fraud.features import ENGINEERED, FEATURES, RAW_FEATURES, build_features
from fraud.modeling import make_lgbm, make_logreg, metrics, save_artifacts

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
SEED = 7
REVIEW_COST = C.REVIEW_COST
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
md = []   # markdown report lines


def section(t): print(f"\n=== {t} ==="); md.append(f"\n## {t}\n")
CUR = "Rs"          # currency label for report text; set to "$" when real (USD) data is used


def table(df, floatfmt=".3f"):
    df = df.rename(columns=lambda c: str(c).replace("Rs", CUR),
                   index=lambda i: str(i).replace("Rs100", f"{CUR}{REVIEW_COST:g}"))
    s = df.to_markdown(floatfmt=floatfmt); print(s); md.append(s + "\n")


def main(data_path: str | None = None):
    global CUR
    CUR = "$" if data_path else "Rs"
    # ------------------------------------------------------------------ 1. data + EDA + split
    section("1. Data, EDA and time-based split")
    if data_path:
        from fraud.data import load_ieee_cis
        df = load_ieee_cis(data_path)
    else:
        df = generate_synthetic()
    X = build_features(df)
    y = df.is_fraud.values; amt = df.amount.values; day = df.ts.values / DAY
    SPLITS = {"train": (0, 80), "val": (80, 100), "test": (100, 120),
              "win_120_140": (120, 140), "win_140_160": (140, 160), "win_160_180": (160, 180)}
    m = {k: (day >= a) & (day < b) for k, (a, b) in SPLITS.items()}
    # Drop columns that carry no information (constant, or entirely missing in the training window)
    dead = [c for c in X.columns if X.loc[m["train"], c].nunique(dropna=True) <= 1]
    if dead:
        X = X.drop(columns=dead); md.append(f"Dropped uninformative columns: `{dead}`.\n"); print("dropped:", dead)
    FEATS = list(X.columns)
    RAW = [c for c in FEATS if c in RAW_FEATURES or c.startswith("x_")]    # untouched source columns
    info = pd.DataFrame({k: {"rows": int(v.sum()), "fraud_rate_%": 100 * y[v].mean(),
                             "fraud_loss_Rs": amt[v & (y == 1)].sum()} for k, v in m.items()}).T
    table(info, ".2f")
    md.append("Time-based split: train days 0-80, validation 80-100 (model + threshold selection), "
              "test 100-120 (untouched), then three later windows used only for the drift study.\n")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    wk = (day // 7).astype(int)
    ax[0].plot(pd.Series(y).groupby(wk).mean() * 100); ax[0].set_title("Fraud rate % per week")
    ax[0].axvline(120 / 7, color="r", ls="--", label="fraud tactics change"); ax[0].legend()
    ax[1].hist(np.log10(amt[y == 0]), 60, alpha=.6, density=True, label="legit")
    ax[1].hist(np.log10(amt[y == 1]), 60, alpha=.6, density=True, label="fraud")
    ax[1].set_title(f"log10(amount {CUR})"); ax[1].legend()
    h = X.hour.values
    ax[2].hist(h[y == 0], 24, alpha=.6, density=True, label="legit"); ax[2].hist(h[y == 1], 24, alpha=.6, density=True, label="fraud")
    ax[2].set_title("Hour of day"); ax[2].legend()
    fig.tight_layout(); fig.savefig(FIG / "01_eda.png"); plt.close(fig)

    # Leakage demo: a random split lets the model train on the FUTURE regime
    later = (day >= 120)
    rng = np.random.default_rng(SEED)
    all_idx = np.arange(len(y))
    rnd_tr = rng.choice(all_idx, int(m["train"].sum()), replace=False)       # same train size
    rnd_te = np.setdiff1d(all_idx[later], rnd_tr)
    mdl = make_lgbm().fit(X.iloc[rnd_tr], y[rnd_tr])
    pr_rand = metrics(y[rnd_te], mdl.predict_proba(X.iloc[rnd_te])[:, 1])["pr_auc"]
    mdl = make_lgbm().fit(X[m["train"]], y[m["train"]])
    pr_time = metrics(y[later], mdl.predict_proba(X[later])[:, 1])["pr_auc"]
    leak = pd.DataFrame({"PR-AUC on days 120-180": {"random split (trained on rows from all 180 days)": pr_rand,
                                                    "time split (trained on days 0-80 only)": pr_time}})
    table(leak)
    md.append("Same model, same training size, same evaluation period. The random split quietly trains on rows "
              "from the *future* regime, so it reports performance the deployed model will never achieve. "
              "Everything below uses the time-based split.\n")

    # ------------------------------------------------------------------ 2. baselines + feature value
    section("2. Baselines (validation set, PR-AUC is the headline metric)")
    Xtr, ytr, Xva, yva = X[m["train"]], y[m["train"]], X[m["val"]], y[m["val"]]
    prevalence = yva.mean()
    res = {}
    for name, cols, mk in [("LogReg  | raw features", RAW, make_logreg),
                           ("LightGBM| raw features", RAW, make_lgbm),
                           ("LogReg  | + engineered", FEATS, make_logreg),
                           ("LightGBM| + engineered", FEATS, make_lgbm)]:
        p = mk().fit(Xtr[cols], ytr).predict_proba(Xva[cols])[:, 1]
        res[name] = {**metrics(yva, p), "min_cost_Rs": C.best_threshold(yva, amt[m["val"]], p)[1]}
    base = pd.DataFrame(res).T
    base.loc["(no skill: PR-AUC = prevalence)"] = [prevalence, 0.5, C.total_cost(yva, amt[m["val"]], np.zeros(len(yva)))]
    base = base.rename(columns={"min_cost_Rs": "cost@best_thr (Rs)"})
    table(base, ".3f")
    md.append("Last row's cost column is 'approve everything'. Accuracy is deliberately not reported: "
              f"predicting 'legit' always scores {100*(1-prevalence):.1f}%.\n")

    # ------------------------------------------------------------------ 3. imbalance handling
    section("3. Imbalance handling: measure, don't assume")
    imp = SimpleImputer(strategy="median")
    Xtr_i = pd.DataFrame(imp.fit_transform(Xtr), columns=FEATS)
    Xva_i = pd.DataFrame(imp.transform(Xva), columns=FEATS)
    neg_pos = (ytr == 0).sum() / (ytr == 1).sum()

    def run_variant(name, seed):
        if name == "none":
            return make_lgbm(random_state=seed).fit(Xtr, ytr), Xva
        if name.startswith("class weight (full"):
            return make_lgbm(scale_pos_weight=neg_pos, random_state=seed).fit(Xtr, ytr), Xva
        if name.startswith("class weight (sqrt"):
            return make_lgbm(scale_pos_weight=np.sqrt(neg_pos), random_state=seed).fit(Xtr, ytr), Xva
        if name.startswith("random under"):
            Xu, yu = RandomUnderSampler(sampling_strategy=0.2, random_state=seed).fit_resample(Xtr, ytr)
            return make_lgbm(random_state=seed).fit(Xu, yu), Xva
        Xs, ys = SMOTE(sampling_strategy=0.2, random_state=seed).fit_resample(Xtr_i, ytr)   # SMOTE
        return make_lgbm(random_state=seed).fit(Xs, ys), Xva_i

    names = ["none", "class weight (full neg/pos)", "class weight (sqrt neg/pos)",
             "random undersample (to 5:1)", "SMOTE (to 5:1)"]
    seeds = [7, 11, 23]
    rec, fitted = [], {}
    for name in names:
        for sd in seeds:
            mdl, Xv = run_variant(name, sd)
            p = mdl.predict_proba(Xv)[:, 1]
            rec.append({"variant": name, "seed": sd, **metrics(yva, p),
                        "cost": C.best_threshold(yva, ava_ := amt[m["val"]], p)[1]})
            if sd == seeds[0]:
                fitted[name] = (mdl, p)
    rec = pd.DataFrame(rec)
    g = rec.groupby("variant", sort=False)
    imb = pd.DataFrame({"PR-AUC mean": g.pr_auc.mean(), "PR-AUC std": g.pr_auc.std(),
                        "ROC-AUC mean": g.roc_auc.mean(), "cost@best_thr mean (Rs)": g.cost.mean(),
                        "cost std (Rs)": g.cost.std()})
    table(imb)
    # SMOTE needs an imputer at serving time, so it is excluded from deployment candidates.
    cand = imb.drop(index="SMOTE (to 5:1)")
    chosen = cand["PR-AUC mean"].idxmax()
    sm, bn = imb.loc["SMOTE (to 5:1)", "PR-AUC mean"], imb.loc[chosen, "PR-AUC mean"]
    md.append(f"Mean over 3 seeds. **Chosen for deployment: `{chosen}`** (best mean validation PR-AUC among "
              f"candidates that need no extra serving components). SMOTE's mean PR-AUC is {sm:.3f} vs "
              f"{bn:.3f}; compare that gap with the seed std column before believing resampling helps. "
              "Weighting/resampling shifts the score distribution (probabilities stop being calibrated). "
              "That is fine here because the threshold is chosen empirically on cost.\n")
    model, pva = fitted[chosen]

    # PR curves figure
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (mdl, p) in fitted.items():
        pr, rc, _ = precision_recall_curve(yva, p); ax.plot(rc, pr, label=name, lw=1.4)
    ax.axhline(prevalence, color="k", ls=":", label="no skill")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Validation PR curves by imbalance strategy")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "02_pr_curves.png"); plt.close(fig)

    # ------------------------------------------------------------------ 4. feature importance + SHAP
    section("4. Feature importance and SHAP")
    imp_df = pd.Series(model.booster_.feature_importance("gain"), index=FEATS).sort_values()
    fig, ax = plt.subplots(figsize=(6, 5)); (imp_df / imp_df.sum()).plot.barh(ax=ax)
    ax.set_title("LightGBM gain importance (share)"); fig.tight_layout(); fig.savefig(FIG / "03_importance.png"); plt.close(fig)
    top = (imp_df / imp_df.sum()).sort_values(ascending=False).head(6)
    table(top.to_frame("gain share"), ".3f")

    Xte, yte, ate = X[m["test"]], y[m["test"]], amt[m["test"]]
    samp = Xte.sample(3000, random_state=SEED)
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(samp)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure(); shap.summary_plot(sv, samp, show=False, max_display=12)
    plt.title("SHAP summary (test sample)"); plt.tight_layout(); plt.savefig(FIG / "04_shap_summary.png"); plt.close()

    # ------------------------------------------------------------------ 5. cost-based threshold
    section(f"5. Cost-based threshold (missed fraud = amount, false alarm = {CUR}{REVIEW_COST:g})")
    ava = amt[m["val"]]
    thr_cost, cost_val = C.best_threshold(yva, ava, pva)
    pr, rc, th = precision_recall_curve(yva, pva)
    f1s = 2 * pr * rc / np.maximum(pr + rc, 1e-9); thr_f1 = th[int(np.nanargmax(f1s[:-1]))]
    pte = model.predict_proba(Xte)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva, yva)   # calibrate on val
    rows = {}
    def add(name, flag):
        c = C.total_cost(yte, ate, flag)
        rows[name] = {"flagged_%": 100 * flag.mean(), "precision": precision_score(yte, flag, zero_division=0),
                      "recall": recall_score(yte, flag), "total_cost_Rs": c}
    add("approve everything", np.zeros(len(yte), bool))
    add("threshold 0.50 (default)", pte >= 0.5)
    add(f"F1-optimal threshold ({thr_f1:.2f})", pte >= thr_f1)
    add(f"COST-optimal threshold ({thr_cost:.2f})", pte >= thr_cost)
    add(f"amount-aware: p_cal*amount > {CUR}{REVIEW_COST:g}", C.amount_aware_flag(iso.predict(pte), ate))
    t5 = pd.DataFrame(rows).T; t5["saving_vs_approve_all_%"] = 100 * (1 - t5.total_cost_Rs / t5.loc["approve everything", "total_cost_Rs"])
    table(t5, ".2f")
    md.append("Thresholds are chosen on validation and applied once to the untouched test window.\n")

    g, cv = C.cost_curve(yva, ava, pva); g2, ct = C.cost_curve(yte, ate, pte)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(g, cv / 1e3, label="validation"); ax.plot(g2, ct / 1e3, label="test")
    ax.axvline(thr_cost, color="g", ls="--", label=f"chosen thr = {thr_cost:.2f}")
    ax.axvline(0.5, color="gray", ls=":", label="default 0.5"); ax.axvline(thr_f1, color="orange", ls=":", label=f"F1-opt {thr_f1:.2f}")
    ax.set_xscale("log"); ax.set_xlabel("decision threshold (log scale)"); ax.set_ylabel(f"total cost ({CUR} thousand)")
    ax.set_title("Total business cost vs threshold"); ax.set_ylim(0, 700); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "05_cost_curve.png"); plt.close(fig)

    # ------------------------------------------------------------------ local SHAP example
    flagged_true = np.where((pte >= thr_cost) & (yte == 1))[0]
    k = flagged_true[np.argmax(pte[flagged_true])]
    contrib = model.booster_.predict(Xte.iloc[[k]], pred_contrib=True)[0][:-1]
    order = np.argsort(-np.abs(contrib))[:6][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([f"{FEATS[i]} = {Xte.iloc[k, i]:.3g}" for i in order], contrib[order],
            color=["#d9534f" if c > 0 else "#5b9bd5" for c in contrib[order]])
    ax.set_title(f"Why was this transaction flagged? p(fraud)={pte[k]:.2f}, amount={CUR}{ate[k]:.0f}\n(red = pushes towards fraud; log-odds)")
    fig.tight_layout(); fig.savefig(FIG / "06_local_explanation.png"); plt.close(fig)

    # ------------------------------------------------------------------ 6. drift
    section("6. Drift: frozen model on later windows + PSI monitor")
    # Reference = validation window (model was NOT fit on it, so score PSI isn't distorted by in-sample scores)
    Xref = X[m["val"]].copy(); Xref["score"] = model.predict_proba(Xref[FEATS])[:, 1]
    wins, perf = {}, {}
    for w in ["val", "test", "win_120_140", "win_140_160", "win_160_180"]:
        Xw = X[m[w]].copy(); pw = model.predict_proba(Xw[FEATS])[:, 1]; Xw["score"] = pw
        yw, aw = y[m[w]], amt[m[w]]; flag = pw >= thr_cost
        c_model, c_none = C.total_cost(yw, aw, flag), C.total_cost(yw, aw, np.zeros(len(yw), bool))
        perf[w] = {"PR-AUC": metrics(yw, pw)["pr_auc"], "recall@thr": recall_score(yw, flag),
                   "precision@thr": precision_score(yw, flag, zero_division=0),
                   "cost_saving_%": 100 * (1 - c_model / c_none)}
        if w != "val": wins[w] = Xw
    perf = pd.DataFrame(perf).T; table(perf)
    top_x = [c for c in imp_df.sort_values(ascending=False).index if c.startswith("x_")][:4]
    mon = [c for c in D.MONITORED if c in Xref.columns] + top_x
    psi = D.psi_report(Xref, wins, cols=mon); table(psi, ".3f")
    md.append("Reference window = validation (days 80-100). PSI < 0.1 stable, 0.1-0.25 moderate, > 0.25 major shift. The monitor needs **no labels**, "
              "so it warns before fraud labels (chargebacks arrive weeks later) can show the decay.\n")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(perf.index, perf["PR-AUC"], "o-", label="PR-AUC"); ax[0].plot(perf.index, perf["recall@thr"], "s-", label="recall @ frozen thr")
    ax[0].plot(perf.index, perf["cost_saving_%"] / 100, "^-", label="cost saving (fraction)")
    ax[0].set_title("Frozen model decays after tactics change (day 120+)"); ax[0].legend(); ax[0].tick_params(axis="x", rotation=20)
    im = ax[1].imshow(psi.values, cmap="YlOrRd", vmin=0, vmax=0.5, aspect="auto")
    ax[1].set_xticks(range(psi.shape[1]), psi.columns, rotation=20); ax[1].set_yticks(range(psi.shape[0]), psi.index)
    for i in range(psi.shape[0]):
        for j in range(psi.shape[1]): ax[1].text(j, i, f"{psi.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax[1].set_title("PSI vs validation reference (>0.1 warn, >0.25 alert)"); ax[1].grid(False); fig.colorbar(im, ax=ax[1])
    fig.tight_layout(); fig.savefig(FIG / "07_drift.png"); plt.close(fig)

    # ------------------------------------------------------------------ 7. save artifacts
    meta = {"features": FEATS, "threshold": thr_cost, "review_cost": REVIEW_COST,
            "model_choice": chosen, "trained_days": [0, 80], "currency": "USD" if data_path else "INR",
            "test_metrics": {"pr_auc": metrics(yte, pte)["pr_auc"], "cost_saving_pct": float(t5.loc[f"COST-optimal threshold ({thr_cost:.2f})", "saving_vs_approve_all_%"])},
            "psi_bin_edges": {c: D.make_bins(Xref[c]).tolist() for c in ["amount", "amt_ratio_to_mean", "card_txn_1h", "hour"]}}
    save_artifacts(model, meta, ROOT / "artifacts")
    (ROOT / "reports" / "results.md").write_text("# Experiment results (auto-generated by `python -m fraud.train`)\n" + "\n".join(md))
    print("\nSaved artifacts/ and reports/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
