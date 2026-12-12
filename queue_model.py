"""Grid queue build-risk model.

Which US power projects in grid connection queues reach commercial operation?
Data: Lawrence Berkeley National Laboratory & GridTracker, "Queued Up" 2026 edition
data file (CC BY 4.0). Put LBNL_Ix_Queue_Data_File_thru2025.xlsx next to this script.

Run:  python queue_model.py            (outputs to ./outputs)
      python queue_model.py <out_dir>
Spyder: open and press Run.

Steps
 1. Modelling table: generation requests entering 2005-2019 with a final outcome.
    Label = reached operation by end of 2025 (withdrawn = not built).
 2. Base rates by region, technology, size band and entry year.
 3. At-entry model: logistic regression and gradient boosting, trained on 2005-2012
    entries, isotonic calibration on 2013-2014, tested on 2015-2019 entries.
 4. After-agreement model: projects with a signed interconnection agreement.
 5. Time to operation (CAISO, ERCOT, MISO, PJM, SPP): Aalen-Johansen cumulative
    incidence with withdrawal as a competing outcome, and a cause-specific Cox model.
 6. Tests: AUC with bootstrap intervals, lift by decile, calibration, permutation
    importance, feature-set variants and an 8-year sensitivity check.
 7. Screening model and lookup data for the interactive page.

Needs: pandas, numpy, openpyxl, scikit-learn, lifelines, matplotlib.
"""
import json
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

HERE = Path(__file__).resolve().parent
DATA = HERE / "LBNL_Ix_Queue_Data_File_thru2025.xlsx"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "outputs"
END = pd.Timestamp("2025-12-31")
TOP = ["Solar", "Wind", "Battery", "Solar+Battery", "Gas", "Other", "Hydro", "Coal",
       "Offshore Wind", "Nuclear", "Geothermal", "Wind+Battery"]
CAT = ["region", "entity", "state", "tech", "service"]
NUM = ["log_mw", "q_year", "lead_yrs", "has_prop", "hybrid"]
R5 = ["CAISO", "ERCOT", "MISO", "PJM", "SPP"]


# --------------------------------------------------------------------------- #
def load(path=DATA):
    raw = pd.read_excel(path, sheet_name="03. Complete Queue Data", header=1)
    for c in ["q_date", "on_date", "wd_date", "ia_date", "prop_date"]:
        raw[c] = pd.to_datetime(raw[c], errors="coerce")
    return raw


def add_features(df):
    df = df.copy()
    df["tech"] = np.where(df.type_clean.isin(TOP), df.type_clean, "Other")
    df["hybrid"] = df.type_2.notna().astype(int)
    df["mw"] = df[["mw_1", "mw_2", "mw_3"]].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    df["log_mw"] = np.log10(df.mw.clip(lower=0.1))
    df["service"] = df.service.fillna("Unknown")
    df["lead_yrs"] = ((df.prop_date - df.q_date).dt.days / 365.25).clip(-1, 15)
    df["has_prop"] = df.lead_yrs.notna().astype(int)
    return df


def modelling_table(raw):
    base = raw[(raw.q_year >= 2005) & (raw.q_year <= 2019) & (raw.project_type == "Generation")]
    print("2005-2019 generation entries:", len(base), base.q_status.value_counts().to_dict())
    m = base[base.q_status.isin(["operational", "withdrawn"])].copy()
    m["built"] = (m.q_status == "operational").astype(int)
    m["q_year"] = m.q_year.astype(int)
    return add_features(m)


def xmat(df, cat, num):
    X = df[cat + num].copy()
    for c in cat:
        X[c] = X[c].fillna("Unknown").astype(str)
    return X


def build(kind, cat, num):
    if kind == "logistic":
        return make_pipeline(
            ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
                               ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]),
            LogisticRegression(C=0.5, max_iter=2000))
    return make_pipeline(
        ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                encoded_missing_value=-1), cat), ("n", "passthrough", num)]),
        HistGradientBoostingClassifier(categorical_features=list(range(len(cat))), max_iter=300,
                                       learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                       l2_regularization=1.0, random_state=0))


def boot_auc(y, p, n=300, seed=0):
    rng = np.random.default_rng(seed)
    a = [roc_auc_score(y[b], p[b]) for b in (rng.integers(0, len(p), len(p)) for _ in range(n))]
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# --------------------------------------------------------------------------- #
def main():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "app").mkdir(parents=True, exist_ok=True)
    raw = load()
    m = modelling_table(raw)
    y = m.built.values
    print("modelling rows", len(m), "built rate", round(y.mean(), 3))

    # 2. Base rates
    m["size_band"] = pd.cut(m.mw, [0, 20, 50, 100, 200, 500, 1e6],
                            labels=["<20 MW", "20-50 MW", "50-100 MW", "100-200 MW", "200-500 MW", "500+ MW"],
                            right=False)
    rates = []
    for col in ["region", "tech", "size_band", "q_year"]:
        g = m.groupby(col, observed=True).agg(projects=("built", "size"), built=("built", "sum"),
                                              build_rate=("built", "mean")).reset_index()
        g.insert(0, "segment", col)
        rates.append(g.rename(columns={col: "value"}))
    pd.concat(rates).round(3).to_csv(OUT / "tables/base_rates.csv", index=False)

    # 3. At-entry models
    X = xmat(m, CAT, NUM)
    tr = (m.q_year <= 2012).values
    ca = ((m.q_year >= 2013) & (m.q_year <= 2014)).values
    te = (m.q_year >= 2015).values
    results = {}
    for kind in ["logistic", "boosting"]:
        mdl = build(kind, CAT, NUM).fit(X[tr], y[tr])
        iso = IsotonicRegression(out_of_bounds="clip").fit(mdl.predict_proba(X[ca])[:, 1], y[ca])
        p_raw = mdl.predict_proba(X[te])[:, 1]
        results[kind] = dict(model=mdl, p_raw=p_raw, p=iso.predict(p_raw))
        print(kind, "test AUC", round(roc_auc_score(y[te], p_raw), 3),
              "Brier calibrated", round(brier_score_loss(y[te], results[kind]["p"]), 4))
    print("Brier, flat earlier-era rate:", round(brier_score_loss(y[te], np.full(te.sum(), y[tr | ca].mean())), 4))

    # 6a. Variants
    variants = {"full": (CAT, NUM), "no entity/state": (["region", "tech", "service"], NUM),
                "no requested lead time": (CAT, ["log_mw", "q_year", "hybrid"]),
                "no entry year": (CAT, ["log_mw", "lead_yrs", "has_prop", "hybrid"])}
    rows = []
    for name, (cat, num) in variants.items():
        for kind in ["logistic", "boosting"]:
            p = build(kind, cat, num).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            lo, hi = boot_auc(y[te], p)
            rows.append(dict(features=name, model=kind, test_auc=round(roc_auc_score(y[te], p), 3),
                             auc_lo=round(lo, 3), auc_hi=round(hi, 3)))
    pd.DataFrame(rows).to_csv(OUT / "tables/model_variants_auc.csv", index=False)

    # 6b. Lift, calibration, drivers (main model = boosting, full features)
    main_m, p_raw, p_cal = results["boosting"]["model"], results["boosting"]["p_raw"], results["boosting"]["p"]
    dec = pd.qcut(pd.Series(p_raw).rank(method="first"), 10, labels=False)
    lift = pd.DataFrame({"decile": dec + 1, "built": y[te]}).groupby("decile").built.agg(
        projects="size", build_rate="mean")
    lift["lift_vs_avg"] = lift.build_rate / y[te].mean()
    lift.round(3).to_csv(OUT / "tables/lift_by_decile_test.csv")
    cb = pd.DataFrame({"pred": p_raw, "cal": p_cal, "y": y[te]})
    cb["bin"] = pd.cut(cb.pred, [0, .1, .15, .2, .25, .3, .4, .6, 1.0])
    cal = cb.groupby("bin", observed=True).agg(projects=("y", "size"), mean_predicted=("pred", "mean"),
                                               mean_calibrated=("cal", "mean"), observed=("y", "mean"))
    cal.round(3).to_csv(OUT / "tables/calibration_test.csv")
    pi = permutation_importance(main_m, X[te], y[te], scoring="roc_auc", n_repeats=10, random_state=0)
    imp = pd.DataFrame({"feature": CAT + NUM, "auc_drop": pi.importances_mean, "sd": pi.importances_std})
    imp.sort_values("auc_drop", ascending=False).round(4).to_csv(OUT / "tables/driver_importance_test.csv", index=False)

    # 4. After-agreement model
    ia = m[m.ia_date.notna()].copy()
    ia["yrs_to_ia"] = ((ia.ia_date - ia.q_date).dt.days / 365.25).clip(0, 15)
    Xi, yi = xmat(ia, CAT, NUM + ["yrs_to_ia"]), ia.built.values
    tri, tei = (ia.q_year <= 2014).values, (ia.q_year >= 2015).values
    out = []
    for kind in ["logistic", "boosting"]:
        p = build(kind, CAT, NUM + ["yrs_to_ia"]).fit(Xi[tri], yi[tri]).predict_proba(Xi[tei])[:, 1]
        lo, hi = boot_auc(yi[tei], p)
        out.append(dict(model=kind, test_n=int(tei.sum()), test_auc=round(roc_auc_score(yi[tei], p), 3),
                        auc_lo=round(lo, 3), auc_hi=round(hi, 3), brier=round(brier_score_loss(yi[tei], p), 4),
                        brier_flat=round(brier_score_loss(yi[tei], np.full(len(p), yi[tri].mean())), 4)))
    pd.DataFrame(out).to_csv(OUT / "tables/after_ia_model_test.csv", index=False)
    ia.groupby("region").built.agg(projects="size", build_rate="mean").round(3).to_csv(OUT / "tables/after_ia_by_region.csv")

    # 5. Time to operation
    from lifelines import AalenJohansenFitter, CoxPHFitter
    s = raw[(raw.q_year >= 2005) & (raw.q_year <= 2019) & (raw.project_type == "Generation")
            & raw.region.isin(R5) & raw.q_date.notna()].copy()
    s = add_features(s)
    s["event"] = np.select([s.q_status.eq("operational") & s.on_date.notna(),
                            s.q_status.eq("withdrawn") & s.wd_date.notna(),
                            s.q_status.isin(["active", "suspended"])], [1, 2, 0], -1)
    s = s[s.event >= 0]
    s["end"] = pd.to_datetime(np.select([s.event == 1, s.event == 2], [s.on_date, s.wd_date], END))
    s["T"] = (s.end - s.q_date).dt.days / 365.25
    s = s[s["T"] > 0]
    cif = []
    groups = [("all", None)] + [(t, "tech") for t in ["Solar", "Wind", "Battery", "Gas", "Solar+Battery"]] \
        + [(r, "region") for r in R5]
    for grp, col in groups:
        sub = s if col is None else s[s[col] == grp]
        cd = AalenJohansenFitter(calculate_variance=False, seed=0).fit(sub["T"], sub["event"], event_of_interest=1).cumulative_density_
        for yr in [3, 5, 8, 10]:
            v = cd[cd.index <= yr].iloc[-1, 0] if (cd.index <= yr).any() else 0.0
            cif.append(dict(group=grp, by=col or "all", years=yr, cum_share_operational=round(float(v), 3), n=len(sub)))
    pd.DataFrame(cif).to_csv(OUT / "tables/cumulative_operation_by_years.csv", index=False)
    cx = pd.get_dummies(s[["region"]].assign(tech=s.tech.where(s.tech.isin(["Solar", "Wind", "Battery", "Gas", "Solar+Battery"]), "Other")),
                        drop_first=False).astype(float).drop(columns=["region_PJM", "tech_Solar"])
    cx["log_mw"] = s.log_mw.fillna(np.log10(100))
    cx["entry_year"] = s.q_year - 2012
    cx["T"], cx["op"] = s["T"], (s.event == 1).astype(int)
    cph = CoxPHFitter(penalizer=0.01).fit(cx, "T", "op")
    cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3).to_csv(
        OUT / "tables/cox_operation_hazard_ratios.csv")
    print("Cox concordance", round(cph.concordance_index_, 3))

    # 6c. 8-year sensitivity
    sv = s[s.q_year <= 2017].copy()
    sv["built8"] = ((sv.event == 1) & (sv["T"] <= 8)).astype(int)
    Xs = xmat(sv, CAT, NUM)
    trs, tes = (sv.q_year <= 2012).values, (sv.q_year >= 2013).values
    ps = build("boosting", CAT, NUM).fit(Xs[trs], sv.built8.values[trs]).predict_proba(Xs[tes])[:, 1]
    print("8-year check AUC", round(roc_auc_score(sv.built8.values[tes], ps), 3))

    # 7. Screening model and lookup data
    TC, TN = ["region", "tech", "service"], ["log_mw", "lead_yrs", "has_prop", "hybrid"]
    Xt = xmat(m, TC, TN)
    trt = (m.q_year <= 2014).values
    tool = build("boosting", TC, TN).fit(Xt[trt], y[trt])
    pt = tool.predict_proba(Xt[te])[:, 1]
    edges = np.quantile(pt, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -1, 2
    dt = np.clip(np.searchsorted(edges, pt, side="right") - 1, 0, 9)
    deciles = []
    for k in range(10):
        yy = y[te][dt == k]
        lo, hi = wilson(yy.sum(), len(yy))
        deciles.append(dict(decile=k + 1, n=int(len(yy)), rate=round(float(yy.mean()), 3), lo=round(lo, 3), hi=round(hi, 3)))
    regions, techs = sorted(m.region.unique()), TOP
    services, sizes, leads = ["NRIS", "ERIS", "NRIS/ERIS", "Other", "Unknown"], [10, 35, 75, 150, 300, 700], [None, 1, 2, 3, 4, 5, 7]
    grid = pd.DataFrame([dict(region=r, tech=t, service=sv_, log_mw=np.log10(mw),
                              lead_yrs=np.nan if ld is None else ld, has_prop=int(ld is not None), hybrid=int("+" in t))
                         for r in regions for t in techs for sv_ in services for mw in sizes for ld in leads])
    gd = np.clip(np.searchsorted(edges, tool.predict_proba(grid[TC + TN])[:, 1], side="right") - 1, 0, 9)
    crt = m.groupby(["region", "tech"]).built.agg(["size", "sum"]).reset_index()
    crts = m.groupby(["region", "tech", "size_band"], observed=True).built.agg(["size", "sum"]).reset_index()
    data = dict(meta=dict(source="Lawrence Berkeley National Laboratory & GridTracker, Queued Up 2026 edition data file (CC BY 4.0)",
                          train="2005-2014 entries", test="2015-2019 entries", test_n=int(te.sum()),
                          test_auc=round(float(roc_auc_score(y[te], pt)), 3), test_rate=round(float(y[te].mean()), 3),
                          overall_rate=round(float(y.mean()), 3)),
                regions=regions, techs=techs, services=services, sizes=sizes, leads=leads, deciles=deciles,
                grid="".join(str(v) for v in gd),
                comps_rt={f"{a}|{b}": [int(n), int(k)] for a, b, n, k in crt.itertuples(index=False)},
                comps_rts={f"{a}|{b}|{c}": [int(n), int(k)] for a, b, c, n, k in crts.itertuples(index=False)})
    json.dump(data, open(OUT / "app/screening_data.json", "w"))
    print("screening model test AUC", data["meta"]["test_auc"])
    print("Done. Outputs in", OUT)


if __name__ == "__main__":
    main()
