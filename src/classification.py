"""Stage 7 — Classification: will the flight arrive >= 15 min late?

Protocol
* Fit on the training sample (2022-02..2023-06), tune / early-stop / choose thresholds on
  validation (2023-07..09), report ONCE on the full test quarter (2023-10..12, 1.72 M flights).
* Primary metrics: PR-AUC and recall (class imbalance ~ 4:1). Threshold = max-F1 on validation,
  frozen for test. Accuracy is deliberately not a headline metric: predicting "on time" for
  every flight already scores ~85 % on test.
* Imbalance: handled with threshold choice (and class_weight for LR, compared). SMOTE is not
  used: it changes the class prior the model learns, breaks probability calibration, and
  synthesises flights by interpolating history features that must stay time-consistent.
Benchmarks
  0 prevalence (random)      PR-AUC = positive rate
  1 heuristic                route_delay_rate_30d as the score (no model)
  2 Logistic Regression      median-impute + indicator, standardise; plain and class-balanced
  3 Random Forest            300k-row subsample (cost), 300 trees, min_samples_leaf=50
  4 XGBoost                  small grid on validation, early stopping
  5 XGBoost + DBSCAN regime  only if Stage 6 showed a validation gain
Also: feature-group ablation (baseline vs engineered), learning curve, train-vs-val gap
(overfitting), monthly test performance and calibration (temporal drift).
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import viz
from common import (ALL_FEATURES, ARTIFACTS, CALENDAR_FEATURES, FIG, HIST_FEATURES, MODEL_DIR, REPORTS,
                    SCHEDULE_FEATURES, SEED, WEATHER_FEATURES, best_f1_threshold, clf_metrics, load_split, save_json)

OUT = REPORTS / "stage7"
BASE_XGB = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist", n_jobs=4,
                random_state=SEED, eval_metric="aucpr")


def fit_xgb(Xtr, ytr, Xva, yva, depth, lr, n=2000):
    m = xgb.XGBClassifier(**BASE_XGB, n_estimators=n, max_depth=depth, learning_rate=lr, early_stopping_rounds=50)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    viz.setup()
    sel = json.loads((REPORTS / "stage5/selected_features.json").read_text())["features"]
    seg = json.loads((REPORTS / "stage6/segmentation_summary.json").read_text())
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    ytr, yva, yte = (d.y_delay15.astype(int).to_numpy() for d in (tr, va, te))
    timing, val_scores, test_scores, results = {}, {}, {}, []

    def evaluate(name, p_val, p_test, extra=None):
        th = best_f1_threshold(yva, p_val)
        r = {"model": name, **{f"val_{k}": v for k, v in clf_metrics(yva, p_val, th).items() if k != "confusion"},
             **{f"test_{k}": v for k, v in clf_metrics(yte, p_test, th).items()}, **(extra or {})}
        results.append(r)
        val_scores[name], test_scores[name] = p_val, p_test
        print({k: r[k] for k in ("model", "val_pr_auc", "test_pr_auc", "test_roc_auc", "test_recall", "test_precision", "test_f1")})

    # 0 / 1 baselines
    evaluate("prevalence_random", np.full(len(va), ytr.mean()) + np.random.default_rng(0).random(len(va)) * 1e-9,
             np.full(len(te), ytr.mean()) + np.random.default_rng(1).random(len(te)) * 1e-9)
    evaluate("heuristic_route_rate", va.route_delay_rate_30d.to_numpy(), te.route_delay_rate_30d.to_numpy())

    # 2 Logistic regression
    for cw in (None, "balanced"):
        name = "logreg" + ("_balanced" if cw else "")
        lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                           LogisticRegression(max_iter=500, class_weight=cw))
        t = time.perf_counter(); lr.fit(tr[sel], ytr); timing[name] = round(time.perf_counter() - t, 1)
        evaluate(name, lr.predict_proba(va[sel])[:, 1], lr.predict_proba(te[sel])[:, 1], {"fit_s": timing[name], "train_rows": len(tr)})
    joblib.dump(lr, ARTIFACTS / "logreg_balanced.joblib")

    # 3 Random forest (subsample)
    sub = tr.sample(300_000, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=4, random_state=SEED)
    t = time.perf_counter(); rf.fit(sub[sel].fillna(-999), sub.y_delay15.astype(int)); timing["rf"] = round(time.perf_counter() - t, 1)
    evaluate("random_forest", rf.predict_proba(va[sel].fillna(-999))[:, 1], rf.predict_proba(te[sel].fillna(-999))[:, 1],
             {"fit_s": timing["rf"], "train_rows": len(sub)})
    del rf

    # 4 XGBoost: small grid on validation
    grid, models = [], {}
    for depth in (6, 8, 10):
        for lr_ in (0.05, 0.1):
            t = time.perf_counter()
            m = fit_xgb(tr[sel], ytr, va[sel], yva, depth, lr_)
            models[(depth, lr_)] = m
            grid.append({"max_depth": depth, "learning_rate": lr_, "best_iteration": m.best_iteration,
                         "val_pr_auc": round(average_precision_score(yva, m.predict_proba(va[sel])[:, 1]), 4),
                         "fit_s": round(time.perf_counter() - t, 1)})
            print(grid[-1])
    grid = pd.DataFrame(grid).sort_values("val_pr_auc", ascending=False)
    grid.to_csv(OUT / "xgb_grid.csv", index=False)
    g = grid.iloc[0]
    best = models[(int(g.max_depth), float(g.learning_rate))]
    del models
    timing["xgb"] = float(g.fit_s)
    p_val_x, p_te_x = best.predict_proba(va[sel])[:, 1], best.predict_proba(te[sel])[:, 1]
    evaluate("xgboost", p_val_x, p_te_x, {"fit_s": timing["xgb"], "train_rows": len(tr),
                                          "train_pr_auc": round(average_precision_score(ytr, best.predict_proba(tr[sel])[:, 1]), 4)})
    best.save_model(ARTIFACTS / "xgb_classifier.json")

    # 5 DBSCAN-enhanced (only if it helped on validation in Stage 6)
    comp = {r["model"]: r["val_pr_auc"] for r in seg["comparison"]}
    gain = comp["B_plus_cluster_onehot"] - comp["A_baseline"]
    dbscan_used = gain > 0.001
    if dbscan_used:
        ids = sorted(pd.read_parquet(MODEL_DIR / "train_clusters.parquet").cluster.unique())
        def aug(df, split):
            cl = pd.read_parquet(MODEL_DIR / f"{split}_clusters.parquet").cluster.astype(pd.CategoricalDtype(ids))
            return pd.concat([df[sel].reset_index(drop=True), pd.get_dummies(cl, prefix="cl").astype("int8")], axis=1)
        Xtr_c, Xva_c, Xte_c = aug(tr, "train"), aug(va, "val"), aug(te, "test")
        mc = fit_xgb(Xtr_c, ytr, Xva_c, yva, int(g.max_depth), float(g.learning_rate))
        evaluate("xgboost_dbscan_regime", mc.predict_proba(Xva_c)[:, 1], mc.predict_proba(Xte_c)[:, 1])

    # ---------------- ablation: baseline vs engineered feature groups (XGB, chosen params)
    groups = {"A_calendar_flight_only": CALENDAR_FEATURES,
              "B_+history": CALENDAR_FEATURES + HIST_FEATURES,
              "C_+history+schedule": CALENDAR_FEATURES + HIST_FEATURES + SCHEDULE_FEATURES,
              "D_all_93_(+weather)": ALL_FEATURES,
              **({"E_selected_subset": sel} if set(sel) != set(ALL_FEATURES) else {})}
    abl = []
    for name, feats in groups.items():
        m = fit_xgb(tr[feats], ytr, va[feats], yva, int(g.max_depth), float(g.learning_rate))
        pv, pt = m.predict_proba(va[feats])[:, 1], m.predict_proba(te[feats])[:, 1]
        abl.append({"feature_set": name, "n_features": len(feats), "val_pr_auc": round(average_precision_score(yva, pv), 4),
                    "test_pr_auc": round(average_precision_score(yte, pt), 4), "test_roc_auc": round(roc_auc_score(yte, pt), 4)})
        print(abl[-1])
    pd.DataFrame(abl).to_csv(OUT / "feature_group_ablation.csv", index=False)

    # ---------------- learning curve
    lc = []
    for n in (75_000, 150_000, 300_000, 600_000, len(tr)):
        s = tr.sample(n, random_state=SEED) if n < len(tr) else tr
        m = fit_xgb(s[sel], s.y_delay15.astype(int), va[sel], yva, int(g.max_depth), float(g.learning_rate))
        lc.append({"train_rows": n, "val_pr_auc": round(average_precision_score(yva, m.predict_proba(va[sel])[:, 1]), 4)})
        print(lc[-1])
    pd.DataFrame(lc).to_csv(OUT / "learning_curve.csv", index=False)

    # ---------------- temporal drift: monthly test metrics + calibration
    th = best_f1_threshold(yva, p_val_x)
    te_m = te.assign(p=p_te_x, month=te.FlightDate.dt.to_period("M").astype(str))
    drift = []
    for mo, d in [("val (Jul-Sep)", va.assign(p=p_val_x))] + list(te_m.groupby("month")):
        y = d.y_delay15.astype(int)
        drift.append({"period": mo, "flights": len(d), "actual_rate": round(y.mean(), 4), "mean_predicted": round(d.p.mean(), 4),
                      "pr_auc": round(average_precision_score(y, d.p), 4), "roc_auc": round(roc_auc_score(y, d.p), 4),
                      "recall_at_val_threshold": round(((d.p >= th) & (y == 1)).sum() / y.sum(), 4)})
    pd.DataFrame(drift).to_csv(OUT / "temporal_drift.csv", index=False)
    print(pd.DataFrame(drift).to_string(index=False))

    res = pd.DataFrame(results)
    res.drop(columns=["test_confusion"]).to_csv(OUT / "model_comparison.csv", index=False)
    save_json({"results": results, "xgb_params": g.to_dict(), "features": sel, "timing_s": timing,
               "dbscan_enhanced_used": dbscan_used, "dbscan_val_gain_stage6": round(gain, 4)}, OUT / "classification_summary.json")

    # predictions for SHAP / analytics / dashboard
    te[["FlightDate", "Reporting_Airline", "Origin", "Dest", "y_delay15", "y_arr_delay"]].assign(
        p_delay=p_te_x.astype("float32"), flagged=(p_te_x >= th)).to_parquet(MODEL_DIR / "test_predictions.parquet", index=False)

    # ---------------- figures
    fig, ax = viz.plt.subplots(figsize=(6.8, 4.6))
    show = ["xgboost", "random_forest", "logreg", "heuristic_route_rate"]
    labels = {"xgboost": "XGBoost", "random_forest": "Random Forest", "logreg": "Logistic Regression",
              "heuristic_route_rate": "Route delay-rate heuristic"}
    for i, k in enumerate(show):
        pr, rc, _ = precision_recall_curve(yte, test_scores[k])
        ap = average_precision_score(yte, test_scores[k])
        ax.plot(rc, pr, color=viz.SERIES[i], lw=1.8, label=f"{labels[k]} (PR-AUC {ap:.3f})")
    ax.axhline(yte.mean(), color=viz.TEXT2, ls="--", lw=1)
    ax.text(0.62, yte.mean() + 0.015, f"random = {yte.mean():.3f}", fontsize=8, color=viz.TEXT2)
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    ax.set_title("Precision–recall on the held-out test quarter")
    viz.subtitle(ax, f"Oct–Dec 2023, {len(te):,} completed flights")
    viz.save(fig, FIG / "clf_pr_curves_test.png")

    cm = [r for r in results if r["model"] == "xgboost"][0]["test_confusion"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = viz.plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(mat / mat.sum(1, keepdims=True), cmap=viz.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", viz.SERIES[0]]), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = mat[i, j] / mat[i].sum()
            ax.text(j, i, f"{mat[i, j]:,}\n{frac:.0%} of row", ha="center", va="center", fontsize=9,
                    color="#ffffff" if frac > 0.6 else viz.TEXT)
    ax.set_xticks([0, 1], ["predicted on time", "predicted delayed"]); ax.set_yticks([0, 1], ["on time", "delayed"])
    ax.grid(False)
    ax.set_title("XGBoost confusion matrix (test)")
    viz.subtitle(ax, f"threshold {th:.2f} chosen on validation")
    viz.save(fig, FIG / "clf_confusion_xgb_test.png")

    a = pd.DataFrame(abl)
    fig, ax = viz.plt.subplots(figsize=(7.5, 3.3))
    ax.barh(a.feature_set[::-1], a.test_pr_auc[::-1], color=viz.SERIES[0], height=0.6)
    for i, v in enumerate(a.test_pr_auc[::-1]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8.5, color=viz.TEXT)
    ax.axvline(yte.mean(), color=viz.TEXT2, ls="--", lw=1)
    ax.set_xlim(0, a.test_pr_auc.max() * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("What each feature group adds (XGBoost, test PR-AUC)")
    viz.subtitle(ax, "Dashed line = random classifier")
    viz.save(fig, FIG / "clf_feature_group_ablation.png")


if __name__ == "__main__":
    main()
