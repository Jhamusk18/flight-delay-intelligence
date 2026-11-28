"""Stage 6 — DBSCAN operational segmentation.

Clustering space (all PRE-FLIGHT, so cluster labels are legal model inputs):
    historical delay pressure : origin_delay_rate_7d, dest_delay_rate_7d, carrier_delay_rate_7d, route_delay_rate_30d
    congestion                : log1p(origin_sched_deps_hour)
    weather                   : o_wx_severity, d_wx_severity
Scaling: StandardScaler fitted on the training sample only (DBSCAN uses Euclidean distance,
so unscaled rates (0-1) would be swamped by counts).

Tuning (fit sample = 40,000 training flights):
    min_samples in {25, 50, 100}; eps from the k-distance curve (its 85/90/95/98th percentiles)
    For each: number of clusters, noise share, silhouette (non-noise, 10k sample), Davies-Bouldin.
    Selection rule (fixed in advance): >= 2 clusters, noise <= 15 %, largest cluster <= 95 %,
    then highest silhouette. If no configuration qualifies we REPORT that DBSCAN finds no
    meaningful multi-regime structure and fall back to the best-silhouette configuration for profiling.
Out-of-sample assignment: a point joins the cluster of its nearest core sample if within eps,
otherwise noise (-1). Same rule for train/val/test, so no leakage from DBSCAN refits.

Supervised comparison on validation (XGBoost, Stage-5 feature set):
    A baseline | B + cluster one-hot | C cluster-specific models (clusters with >= 20k train rows)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import DBSCAN
from sklearn.metrics import average_precision_score, davies_bouldin_score, roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import viz
from common import FIG, MODEL_DIR, REPORTS, SEED, load_split, save_json

OUT = REPORTS / "stage6"
CLUSTER_FEATURES = ["origin_delay_rate_7d", "dest_delay_rate_7d", "carrier_delay_rate_7d", "route_delay_rate_30d",
                    "origin_sched_deps_hour", "o_wx_severity", "d_wx_severity"]
XGB_EVAL = dict(n_estimators=400, max_depth=8, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=20, tree_method="hist", n_jobs=4, random_state=SEED, eval_metric="aucpr")


def matrix(df):
    X = df[CLUSTER_FEATURES].astype("float64").copy()
    X["origin_sched_deps_hour"] = np.log1p(X.origin_sched_deps_hour)
    return X.fillna(X.median())


class Assigner:
    def __init__(self, core_X, core_labels, eps):
        self.nn = NearestNeighbors(n_neighbors=1).fit(core_X)
        self.labels, self.eps = core_labels, eps

    def predict(self, X, batch=200_000):
        out = np.empty(len(X), dtype=int)
        for i in range(0, len(X), batch):
            d, idx = self.nn.kneighbors(X[i:i + batch])
            lab = self.labels[idx[:, 0]]
            out[i:i + batch] = np.where(d[:, 0] <= self.eps, lab, -1)
        return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    viz.setup()
    tr, va = load_split("train"), load_split("val")
    fit = tr.sample(40_000, random_state=SEED)
    scaler = StandardScaler().fit(matrix(tr))
    Xf = scaler.transform(matrix(fit))

    # ---------------- tuning
    rows, kdist = [], {}
    for ms in (25, 50, 100):
        d, _ = NearestNeighbors(n_neighbors=ms).fit(Xf).kneighbors(Xf)
        kd = np.sort(d[:, -1])
        kdist[ms] = kd
        for q in (85, 90, 95, 98):
            eps = float(np.percentile(kd, q))
            lab = DBSCAN(eps=eps, min_samples=ms, n_jobs=4).fit_predict(Xf)
            clusters = sorted(set(lab) - {-1})
            noise = float((lab == -1).mean())
            sizes = pd.Series(lab[lab >= 0]).value_counts(normalize=True)
            r = {"min_samples": ms, "eps_pctile": q, "eps": round(eps, 4), "n_clusters": len(clusters),
                 "noise_share": round(noise, 4), "largest_cluster_share": round(float(sizes.max()) if len(sizes) else 1.0, 4),
                 "silhouette": np.nan, "davies_bouldin": np.nan}
            if len(clusters) >= 2:
                keep = np.flatnonzero(lab >= 0)
                s = np.random.default_rng(SEED).choice(keep, size=min(10_000, len(keep)), replace=False)
                r["silhouette"] = round(float(silhouette_score(Xf[s], lab[s])), 4)
                r["davies_bouldin"] = round(float(davies_bouldin_score(Xf[keep], lab[keep])), 4)
            rows.append(r)
            print(r)
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "dbscan_grid.csv", index=False)
    ok = grid[(grid.n_clusters >= 2) & (grid.noise_share <= 0.15) & (grid.largest_cluster_share <= 0.95)]
    qualified = len(ok) > 0
    pick = (ok if qualified else grid[grid.n_clusters >= 2]).sort_values("silhouette", ascending=False).iloc[0]
    print("PICK:", pick.to_dict(), "qualified:", qualified)

    # k-distance figure
    fig, ax = viz.plt.subplots(figsize=(8, 3.4))
    for i, (ms, kd) in enumerate(kdist.items()):
        ax.plot(np.linspace(0, 100, len(kd)), kd, color=viz.SERIES[i], lw=1.8, label=f"min_samples={ms}")
    ax.axhline(pick.eps, color=viz.TEXT2, ls="--", lw=1)
    ax.text(2, pick.eps * 1.05, f"chosen eps = {pick.eps:.2f}", fontsize=8, color=viz.TEXT2)
    ax.set_xlabel("points sorted by k-distance (percentile)")
    ax.set_ylabel("distance to k-th neighbour")
    ax.legend(loc="upper left")
    ax.set_title("k-distance curves used to choose DBSCAN eps")
    viz.subtitle(ax, "40,000 training flights, standardised clustering features")
    viz.save(fig, FIG / "dbscan_kdistance.png")

    # ---------------- final fit + out-of-sample assignment
    ms, eps = int(pick.min_samples), float(pick.eps)
    db = DBSCAN(eps=eps, min_samples=ms, n_jobs=4).fit(Xf)
    core = db.core_sample_indices_
    asg = Assigner(Xf[core], db.labels_[core], eps)
    for name, df in (("train", tr), ("val", va)):
        df["cluster"] = asg.predict(scaler.transform(matrix(df)))
    te = load_split("test")
    te_cluster = asg.predict(scaler.transform(matrix(te)))
    pd.DataFrame({"cluster": te_cluster}).to_parquet(MODEL_DIR / "test_clusters.parquet")
    tr[["cluster"]].to_parquet(MODEL_DIR / "train_clusters.parquet")
    va[["cluster"]].to_parquet(MODEL_DIR / "val_clusters.parquet")

    # ---------------- profiles (training sample, all 1.2M assigned)
    prof = tr.assign(o_severe=tr.o_wx_severity >= 2, d_severe=tr.d_wx_severity >= 2).groupby("cluster").agg(
        flights=("y_delay15", "size"), delay15_rate=("y_delay15", "mean"), mean_arr_delay=("y_arr_delay", "mean"),
        origin_delay_rate_7d=("origin_delay_rate_7d", "mean"), carrier_delay_rate_7d=("carrier_delay_rate_7d", "mean"),
        route_delay_rate_30d=("route_delay_rate_30d", "mean"), origin_sched_deps_hour=("origin_sched_deps_hour", "mean"),
        o_wx_severity=("o_wx_severity", "mean"), d_wx_severity=("d_wx_severity", "mean"),
        origin_severe_wx_share=("o_severe", "mean"), dest_severe_wx_share=("d_severe", "mean"))
    prof["share"] = prof.flights / prof.flights.sum()
    causes = ["post_CarrierDelay", "post_WeatherDelay", "post_NASDelay", "post_SecurityDelay", "post_LateAircraftDelay"]
    cm = tr[tr.y_delay15 == 1].groupby("cluster")[causes].sum()
    prof = prof.join((cm.T / cm.sum(1)).T.add_suffix("_min_share"))
    top_carrier = tr.groupby("cluster").Reporting_Airline.agg(lambda s: s.value_counts(normalize=True).head(3).round(3).to_dict())
    prof["top_carriers"] = top_carrier
    prof.to_csv(OUT / "cluster_profiles.csv")
    print(prof.drop(columns="top_carriers").round(3).T.to_string())

    # ---------------- supervised comparison on validation
    sel = json.loads((REPORTS / "stage5" / "selected_features.json").read_text())["features"]
    ytr, yva = tr.y_delay15.astype(int), va.y_delay15.astype(int)
    res, ids = {}, sorted(tr.cluster.unique())

    def onehot(df):
        return pd.get_dummies(df.cluster.astype(pd.CategoricalDtype(ids)), prefix="cl").astype("int8")

    base = xgb.XGBClassifier(**XGB_EVAL).fit(tr[sel], ytr)
    p_base = base.predict_proba(va[sel])[:, 1]
    res["A_baseline"] = p_base
    Xtr_b, Xva_b = pd.concat([tr[sel], onehot(tr)], axis=1), pd.concat([va[sel], onehot(va)], axis=1)
    res["B_plus_cluster_onehot"] = xgb.XGBClassifier(**XGB_EVAL).fit(Xtr_b, ytr).predict_proba(Xva_b)[:, 1]
    p_c = p_base.copy()
    specific = []
    for c in ids:
        m_tr, m_va = tr.cluster == c, va.cluster == c
        if m_tr.sum() >= 20_000 and ytr[m_tr].sum() >= 1_000 and m_va.sum() > 0:
            mdl = xgb.XGBClassifier(**XGB_EVAL).fit(tr.loc[m_tr, sel], ytr[m_tr])
            p_c[m_va.to_numpy()] = mdl.predict_proba(va.loc[m_va, sel])[:, 1]
            specific.append(int(c))
    res["C_cluster_specific"] = p_c
    comp = pd.DataFrame([{"model": k, "val_pr_auc": round(average_precision_score(yva, v), 4),
                          "val_roc_auc": round(roc_auc_score(yva, v), 4)} for k, v in res.items()])
    comp.to_csv(OUT / "segmentation_model_comparison.csv", index=False)
    print(comp.to_string(index=False))
    save_json({"chosen": pick.to_dict(), "qualified_by_rule": qualified, "n_clusters": int(len(set(db.labels_) - {-1})),
               "fit_noise_share": float((db.labels_ == -1).mean()), "cluster_specific_models_for": specific,
               "val_cluster_shares": va.cluster.value_counts(normalize=True).round(4).to_dict(),
               "test_cluster_shares": pd.Series(te_cluster).value_counts(normalize=True).round(4).to_dict(),
               "comparison": comp.to_dict("records")}, OUT / "segmentation_summary.json")

    # cluster profile figure
    p = prof.reset_index()
    p["label"] = p.cluster.map(lambda c: "noise" if c == -1 else f"cluster {c}")
    p = p.sort_values("delay15_rate")
    fig, ax = viz.plt.subplots(figsize=(8, 0.5 * len(p) + 1.6))
    ax.barh(p.label, p.delay15_rate, color=[viz.NEUTRAL if c == -1 else viz.SERIES[0] for c in p.cluster], height=0.6)
    for i, (r, s) in enumerate(zip(p.delay15_rate, p.share)):
        ax.text(r + 0.005, i, f"{r:.0%}  ({s:.1%} of flights)", va="center", fontsize=8.5, color=viz.TEXT)
    viz.pct(ax, "x")
    ax.set_xlim(0, p.delay15_rate.max() * 1.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("Delay rate by DBSCAN operating regime")
    viz.subtitle(ax, "Training flights assigned to clusters via core samples")
    viz.save(fig, FIG / "dbscan_cluster_delay_rate.png")


if __name__ == "__main__":
    main()
