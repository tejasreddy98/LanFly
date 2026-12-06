# AI-GENERATED (Claude Code, 2026-11-20; rebuilt 2026-12-06 for feature sets with log rail/interstate density
# and fia_toh_present, using the notebook 03 and 03c models). Verification steps are recorded in docs/ai_usage.md.
"""Build the small data files the Streamlit app reads (app/data/).

Run from the repo root after the notebooks' processed data exists:
    python app/prepare_data.py

The deployed app never touches data/raw or the network: it only reads the files
written here, so they are committed to git.

Models (both feature sets, A and B, from src/modeling.py), with the same settings as the notebooks:
- notebook 03_regularized_regression: OLS and Elastic Net on log1p(count);
- notebook 03c_two_part_model_v2: two-stage model. Logistic P(any sightings) with an F1-tuned cut-off chosen
  on validation years 2019-2022; county-years above the cut-off get expm1 of a ridge log1p(count) fitted on
  positive county-years only (near-empty 0/1 columns dropped from the ridge part), the rest get 0;
- persistence baseline (last year's count).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, LinearRegression, LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data_sources as ds  # noqa: E402
import modeling as m  # noqa: E402

OUT = ROOT / "app" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Shared modeling table (saved by src/modeling.py) and the models.
df = m.load_model_table()
train, test = m.split(df)
VAL_YEARS = range(2019, 2023)
cv = [(np.flatnonzero(train["year"] < v), np.flatnonzero(train["year"] == v)) for v in VAL_YEARS]
ALPHAS = np.logspace(-6, 3, 80)
C_GRID = np.logspace(-4, 2, 20)
MIN_POS = 10
LINEAR = {   # notebook 03
    "OLS": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "Elastic Net": lambda: make_pipeline(StandardScaler(), ElasticNetCV(alphas=ALPHAS, l1_ratio=[.1, .5, .9],
                                                                        cv=cv, max_iter=50_000)),
}
train["present"] = (train["slf_obs"] > 0).astype(int)
test_present = (test["slf_obs"] > 0).astype(int)
pos_tr = train[train["present"] == 1].reset_index(drop=True)
pos_cv = [(np.flatnonzero(pos_tr["year"] < v), np.flatnonzero(pos_tr["year"] == v)) for v in VAL_YEARS]
pos_cv = [(a, b) for a, b in pos_cv if len(a) and len(b)]


def tuned_cutoff(f, C):
    """F1-best cut-off from out-of-fold probabilities on validation years 2019-2022 (as in notebook 03c)."""
    ys, ps = [], []
    for v in VAL_YEARS:
        fit, val = train["year"] < v, train["year"] == v
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        mdl.fit(train.loc[fit, f], train.loc[fit, "present"])
        ps.append(mdl.predict_proba(train.loc[val, f])[:, 1]); ys.append(train.loc[val, "present"].to_numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    grid = np.round(np.arange(0.02, 0.91, 0.01), 2)
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def part2_features(f):
    keep = []
    for c in f:
        if set(np.unique(train[c])) <= {0, 1}:
            n1 = int(pos_tr[c].sum())
            if min(n1, len(pos_tr) - n1) < MIN_POS:
                continue
        keep.append(c)
    return keep


def presence_scores(y, p, yhat):
    return {"AUC": roc_auc_score(y, p), "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat),
            "recall": recall_score(y, yhat), "F1": f1_score(y, yhat)}


lag = df["lag_log_count"].to_numpy()
preds = {"Persistence baseline": dict(pred_log=lag, pred_count=np.expm1(lag), feature_set="-")}
coefs, odds, presence = [], [], []
presence.append({"model": "Persistence (sightings last year)", "feature_set": "-", "cutoff": np.nan,
                 **presence_scores(test_present, test["lag_log_count"], test["lag_log_count"] > 0)})
for fs in ["A", "B"]:
    f = m.FEATURE_SETS[fs]
    for name, make in LINEAR.items():
        mdl = make().fit(train[f], train["y"])
        p = mdl.predict(df[f])
        preds[f"{name} ({fs})"] = dict(pred_log=p, pred_count=np.expm1(p).clip(min=0), feature_set=fs)
        if name == "Elastic Net":
            coefs.append(pd.DataFrame({"feature_set": fs, "feature": f, "coef_std": mdl[-1].coef_}))

    # Two-stage model (notebook 03c).
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=C_GRID, cv=cv, scoring="neg_log_loss",
                                                               max_iter=5000)).fit(train[f], train["present"])
    cut = tuned_cutoff(f, float(clf[-1].C_[0]))
    f2 = part2_features(f)
    reg = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=pos_cv)).fit(pos_tr[f2], pos_tr["y"])
    p_any = clf.predict_proba(df[f])[:, 1]
    amount = np.clip(np.expm1(np.clip(reg.predict(df[f2]), 0, None)), 0, None)
    count = np.where(p_any >= cut, amount, 0.0)
    preds[f"Two-stage ({fs})"] = dict(pred_log=np.log1p(count), pred_count=count, feature_set=fs,
                                      p_present=p_any, pred_present=(p_any >= cut).astype(int))
    p_test = clf.predict_proba(test[f])[:, 1]
    presence.append({"model": f"Two-stage, part 1 logistic ({fs})", "feature_set": fs, "cutoff": cut,
                     **presence_scores(test_present, p_test, p_test >= cut)})
    odds.append(pd.DataFrame({"feature_set": fs, "feature": f, "odds_ratio": np.exp(clf[-1].coef_[0])}))
    print(f"  feature set {fs}: tuned cut-off {cut:.2f}; part 2 uses {len(f2)} of {len(f)} features")

pd.concat(coefs).to_csv(OUT / "elasticnet_coefficients.csv", index=False)
pd.concat(odds).to_csv(OUT / "presence_odds_ratios.csv", index=False)
pd.DataFrame(presence).to_csv(OUT / "presence_metrics.csv", index=False)

long = []
is_test = (df["split"] == "test").to_numpy()
for name, d in preds.items():
    rmse = float(np.sqrt(((d["pred_log"][is_test] - df.loc[is_test, "y"]) ** 2).mean()))
    print(f"  {name:<24} test RMSE {rmse:.4f}")
    long.append(pd.DataFrame({"fips": df["fips"], "year": df["year"], "model": name, "feature_set": d["feature_set"],
                              "pred_log": d["pred_log"], "pred_count": d["pred_count"],
                              "p_present": d.get("p_present", np.nan), "pred_present": d.get("pred_present", np.nan),
                              "test_rmse": rmse}))
pd.concat(long).to_parquet(OUT / "model_predictions.parquet", index=False)

# 2. County-year table for the maps: every county-year in the region box (not just modeled rows).
cy = pd.read_parquet(ds.PROCESSED / "county_year_effort.parquet")
cy = cy[cy["year"].isin(m.YEARS)]
keep_cols = ["fips", "year", "split", "y", "lag_log_count",
             "tavg_annual", "tmin_winter", "tmax_summer", "precip_annual",
             "toh_rate_train", "fia_toh_present", "rail_km_per_km2", "interstate_km_per_km2",
             "metro", "census_division"]
app_cy = cy.merge(df[keep_cols], on=["fips", "year"], how="left")  # cy already has state, county, slf_per_10k
# Static county features are known for every county in the table, not only modeled years.
static = df.drop_duplicates("fips")[["fips", "fia_toh_present", "rail_km_per_km2", "interstate_km_per_km2"]]
app_cy = app_cy.drop(columns=static.columns[1:]).merge(static, on="fips", how="left")
app_cy.to_parquet(OUT / "county_year.parquet", index=False)

# 3. County outlines (counties.geojson) are unchanged and kept as committed; rebuilding them needs the raw
#    Census download. 4. Host plants per county (static): FIA forest inventory shares and GBIF Tree of Heaven.
hosts = pd.read_parquet(ds.PROCESSED / "county_hosts.parquet")[
    ["fips", "tree_of_heaven_share", "black_walnut_share", "maple_share", "willow_share",
     "tree_of_heaven_trees", "toh_obs", "toh_per_10k"]]
with open(OUT / "counties.geojson") as fh:
    geo_fips = {ft["properties"]["fips"] for ft in json.load(fh)["features"]}
hosts = hosts[hosts["fips"].isin(geo_fips)]
hosts.to_parquet(OUT / "county_hosts.parquet", index=False)

for p in sorted(OUT.iterdir()):
    print(f"{p.name}: {p.stat().st_size / 1e3:,.0f} KB")
