"""Stage 5 — Statistical & model-based feature selection (TRAINING DATA ONLY).

Rankings are computed on an inner chronological split of the training sample:
    inner-train = 2022-02 .. 2022-12,  inner-holdout = 2023-01 .. 2023-06
The validation quarter (2023-07..09) is used only to COMPARE the finished subsets.

Methods
 1. ANOVA F-test (f_classif)       linear, univariate separation of class means
 2. Mutual information             nonlinear univariate dependence (100k-row sample)
 3. XGBoost gain importance         multivariate, model-based
 4. SHAP mean |value|               multivariate, consistent attribution
 5. Forward SFS                     sklearn SequentialFeatureSelector, forward, scoring = PR-AUC,
                                    cv = PredefinedSplit(inner-train -> inner-holdout) — a temporal
                                    holdout, because random K-fold would leak future into past.
                                    Candidate pool = union of the top-25 of methods 1-4 (cost control).
Comparison: XGBoost with fixed hyper-parameters trained on the full training sample with each
subset, scored on validation. Decision rule (fixed before looking): pick the smallest subset whose
validation PR-AUC is within 0.002 of the best subset.
Outputs: reports/stage5/*.csv|json, reports/figures/fs_*.png
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.feature_selection import SequentialFeatureSelector, f_classif, mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import PredefinedSplit

import viz
from common import ALL_FEATURES, FIG, GROUP_OF, REPORTS, SEED, load_split, save_json

OUT = REPORTS / "stage5"
TOPK_POOL = 25
XGB_FAST = dict(n_estimators=120, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", n_jobs=4, random_state=SEED, eval_metric="aucpr")
XGB_EVAL = dict(n_estimators=400, max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=20, tree_method="hist", n_jobs=4, random_state=SEED, eval_metric="aucpr")


def rank(s: pd.Series) -> list[str]:
    return s.sort_values(ascending=False).index.tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    timing = {}
    tr = load_split("train")
    inner_tr = tr[tr.FlightDate < "2023-01-01"]
    inner_ho = tr[tr.FlightDate >= "2023-01-01"]
    X, y = inner_tr[ALL_FEATURES], inner_tr.y_delay15.astype(int)
    med = X.median()
    print(f"inner-train {len(inner_tr):,}  inner-holdout {len(inner_ho):,}")

    # 1. ANOVA
    t = time.perf_counter()
    F, p = f_classif(X.fillna(med), y)
    anova = pd.Series(F, index=ALL_FEATURES).fillna(0)
    timing["anova_s"] = round(time.perf_counter() - t, 1)

    # 2. Mutual information
    t = time.perf_counter()
    smp = inner_tr.sample(100_000, random_state=SEED)
    discrete = [X[c].nunique() <= 32 for c in ALL_FEATURES]
    mi = pd.Series(mutual_info_classif(smp[ALL_FEATURES].fillna(med), smp.y_delay15.astype(int),
                                       discrete_features=discrete, random_state=SEED), index=ALL_FEATURES)
    timing["mutual_info_s"] = round(time.perf_counter() - t, 1)

    # 3. XGBoost gain (fit on inner-train)
    t = time.perf_counter()
    m = xgb.XGBClassifier(**{**XGB_EVAL, "n_estimators": 300}).fit(X, y)
    gain = pd.Series(m.get_booster().get_score(importance_type="gain")).reindex(ALL_FEATURES).fillna(0)
    timing["xgb_gain_s"] = round(time.perf_counter() - t, 1)

    # 4. SHAP on inner-holdout sample
    t = time.perf_counter()
    sh = inner_ho.sample(20_000, random_state=SEED)[ALL_FEATURES]
    sv = shap.TreeExplainer(m).shap_values(sh)
    shap_imp = pd.Series(np.abs(sv).mean(0), index=ALL_FEATURES)
    timing["shap_s"] = round(time.perf_counter() - t, 1)

    ranks = pd.DataFrame({"anova_F": anova, "mutual_info": mi, "xgb_gain": gain, "shap_mean_abs": shap_imp})
    ranks["group"] = [GROUP_OF[c] for c in ranks.index]
    for c in ["anova_F", "mutual_info", "xgb_gain", "shap_mean_abs"]:
        ranks[f"rank_{c}"] = ranks[c].rank(ascending=False).astype(int)
    ranks.sort_values("rank_shap_mean_abs").to_csv(OUT / "feature_rankings.csv")
    tops = {k: rank(ranks[k]) for k in ["anova_F", "mutual_info", "xgb_gain", "shap_mean_abs"]}
    print("top-10 by method:\n", pd.DataFrame({k: v[:10] for k, v in tops.items()}).to_string())
    # Agreement between methods (Spearman on scores)
    agree = ranks[["anova_F", "mutual_info", "xgb_gain", "shap_mean_abs"]].corr(method="spearman").round(3)
    agree.to_csv(OUT / "method_rank_agreement.csv")

    # 5. Forward SFS with temporal PredefinedSplit
    pool = sorted(set().union(*[set(v[:TOPK_POOL]) for v in tops.values()]))
    a = inner_tr.sample(150_000, random_state=SEED)
    b = inner_ho.sample(100_000, random_state=SEED)
    Xs = pd.concat([a[pool], b[pool]])
    ys = pd.concat([a.y_delay15, b.y_delay15]).astype(int)
    fold = np.r_[np.full(len(a), -1), np.zeros(len(b), dtype=int)]
    t = time.perf_counter()
    sfs = SequentialFeatureSelector(xgb.XGBClassifier(**XGB_FAST), n_features_to_select="auto", tol=0.001,
                                    direction="forward", scoring="average_precision", cv=PredefinedSplit(fold), n_jobs=1)
    sfs.fit(Xs, ys)
    sfs_feats = list(np.array(pool)[sfs.get_support()])
    timing["sfs_s"] = round(time.perf_counter() - t, 1)
    print(f"SFS pool {len(pool)} -> selected {len(sfs_feats)}: {sfs_feats}")

    # Compare subsets on VALIDATION
    va = load_split("val")
    k = len(sfs_feats)
    subsets = {"all_features": ALL_FEATURES, "sfs_forward": sfs_feats}
    for name, lst in tops.items():
        subsets[f"{name}_top{k}"] = lst[:k]
        subsets[f"{name}_top30"] = lst[:30]
    rows = []
    for name, feats in subsets.items():
        t = time.perf_counter()
        mdl = xgb.XGBClassifier(**XGB_EVAL).fit(tr[feats], tr.y_delay15.astype(int))
        fit_s = time.perf_counter() - t
        p = mdl.predict_proba(va[feats])[:, 1]
        rows.append({"subset": name, "n_features": len(feats), "val_pr_auc": round(average_precision_score(va.y_delay15, p), 4),
                     "val_roc_auc": round(roc_auc_score(va.y_delay15, p), 4), "fit_seconds": round(fit_s, 1)})
        print(rows[-1])
    cmp_ = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    cmp_.to_csv(OUT / "subset_comparison.csv", index=False)
    best = cmp_.val_pr_auc.max()
    ok = cmp_[cmp_.val_pr_auc >= best - 0.002].sort_values(["n_features", "val_pr_auc"], ascending=[True, False])
    chosen = ok.iloc[0]
    save_json({"chosen_subset": chosen.subset, "features": subsets[chosen.subset], "rule": "smallest subset within 0.002 val PR-AUC of best",
               "best_val_pr_auc": best, "chosen_val_pr_auc": chosen.val_pr_auc, "sfs_features": sfs_feats,
               "sfs_pool_size": len(pool), "timing_s": timing, "subsets": subsets}, OUT / "selected_features.json")
    print("CHOSEN:", chosen.to_dict())

    # Figure: SHAP vs ANOVA top-15 (normalised), single axis small multiples
    viz.setup()
    fig, axes = viz.plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, col, title in [(axes[0], "anova_F", "ANOVA F (linear, univariate)"),
                           (axes[1], "shap_mean_abs", "SHAP mean |value| (multivariate)")]:
        s = ranks[col].nlargest(15)[::-1]
        ax.barh(s.index, s / s.max(), color=viz.SERIES[0], height=0.65)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("score relative to top feature")
    fig.suptitle("Top-15 features: univariate vs model-based ranking (training data)", x=0.01, ha="left",
                 fontweight="bold", color=viz.TEXT)
    viz.save(fig, FIG / "fs_anova_vs_shap.png")


if __name__ == "__main__":
    main()
