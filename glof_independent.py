"""
Independent GLOF susceptibility study, built from raw public data.

Data (all raw files supplied by the group):
  - Third Pole glacial lake inventory 2018/2020/2022 (+ hazard attributes)
  - HMAGLOFDB v1.3.0 outburst event catalogue (lake coordinates)

Steps: build lake table -> label lakes by matching events within a distance
tolerance -> spatially blocked validation -> models + published hazard-index
benchmark -> calibration -> robustness checks -> SHAP.
Setup (once):  pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm shap matplotlib pyogrio reverse_geocoder
Folder layout next to this script:
    data/Third Pole/   <- the unzipped "Third Pole" folder from Glacial_lake_inventory.zip
    data/HMAGLOFDB.csv <- Database/GLOFs/HMAGLOFDB.csv from the HMAGLOFDB zip
Then just run the script (about 3-8 minutes). Results go to outputs_independent/.
Optional: python glof_independent.py <inventory_dir> <hmaglofdb_csv> <outdir>
"""
import sys, os, warnings, json
import numpy as np, pandas as pd, pyogrio
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, precision_score,
                             recall_score, f1_score, confusion_matrix)
from sklearn.neighbors import BallTree
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) >= 4:
    INV, EVCSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
else:
    INV = os.path.join(HERE, "data", "Third Pole")
    EVCSV = os.path.join(HERE, "data", "HMAGLOFDB.csv")
    OUT = os.path.join(HERE, "outputs_independent")
for need in (os.path.join(INV, "Third_Pole_Glacial Lake_2022.dbf"),
             os.path.join(INV, "Third_Pole_Glacial Lake_Hazard.dbf"), EVCSV):
    if not os.path.exists(need):
        sys.exit(f"Missing file: {need}\nSee the setup notes at the top of this script.")
os.makedirs(OUT, exist_ok=True)
RNG = 42
log = open(os.path.join(OUT, "log.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()

# ---------------------------------------------------------------- build table
def load_lakes():
    a = pyogrio.read_dataframe(f"{INV}/Third_Pole_Glacial Lake_2022.dbf", read_geometry=False)
    h = pyogrio.read_dataframe(f"{INV}/Third_Pole_Glacial Lake_Hazard.dbf", read_geometry=False)
    h = h[["ID_L", "Glacier_D", "Dam_S", "Glacier_S", "Watershed", "Rockfall", "Hazard"]]
    d = a.merge(h, on="ID_L", how="inner")           # lakes that have hazard attributes
    eps = 1e-6
    d["log_area"] = np.log10(d.Area_2022 + eps)
    d["shape_index"] = d.Perimete22 / (2 * np.sqrt(np.pi * d.Area_2022) + eps)
    d["chg_4y"] = (d.Area_2022 - d.Area_2018) / (d.Area_2018 + eps)       # 2018 -> 2022
    d["chg_32y"] = (d.Area_2022 - d.Area_90) / (d.Area_90 + eps)           # 1990 -> 2022
    d["chg_32y"] = d["chg_32y"].clip(-1, 20)
    d["chg_4y"] = d["chg_4y"].clip(-1, 20)
    d["log_glacier_slope"] = np.log10(d.Glacier_S.clip(lower=0) + 1)
    d["log_watershed"] = np.log10(d.Watershed + 1e-3)
    d["log_rockfall"] = np.log10(d.Rockfall + 1e-3)
    d["log_glacier_dist"] = np.log10(d.Glacier_D + 1e-3)
    d["emerged_before_1990"] = (d.Emerge.astype(str).str.lower() == "old").astype(int)
    for t in ["peri", "extra", "pro"]:
        d["dam_" + t] = (d.Dam_T == t).astype(int)
    return d.reset_index(drop=True)

def load_events():
    e = pd.read_csv(EVCSV, encoding="latin-1", low_memory=False)
    e["year"] = pd.to_numeric(e.Year_approx, errors="coerce")
    e = e.dropna(subset=["Lat_lake", "Lon_lake"])
    return e[["GF_ID", "year", "Lat_lake", "Lon_lake", "Country"]].reset_index(drop=True)

def label_lakes(d, ev, tol_km=1.0, min_year=None):
    if min_year is not None:
        ev = ev[ev.year >= min_year]
    bt = BallTree(np.radians(d[["Lat", "Lon"]].values), metric="haversine")
    dist, idx = bt.query(np.radians(ev[["Lat_lake", "Lon_lake"]].values.astype(float)), k=1)
    ok = dist[:, 0] * 6371 <= tol_km
    y = np.zeros(len(d), dtype=int)
    y[np.unique(idx[ok, 0])] = 1
    return y, int(ok.sum())

def add_country(d):
    import reverse_geocoder as rg
    res = rg.search(list(zip(d.Lat, d.Lon)), mode=1)
    d["cc"] = [r["cc"] for r in res]
    return d

FEATS_CORE = ["log_area", "shape_index", "chg_4y", "chg_32y", "Elev", "emerged_before_1990",
              "log_glacier_dist", "Dam_S", "log_glacier_slope", "log_watershed", "log_rockfall"]
FEATS_TYPE = FEATS_CORE + ["dam_peri", "dam_extra", "dam_pro"]

# ---------------------------------------------------------------- models
def make(name):
    if name == "Logistic regression":
        m = LogisticRegression(max_iter=3000)
    elif name == "Random forest":
        m = RandomForestClassifier(n_estimators=300, max_depth=8, n_jobs=-1, random_state=RNG)
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, eval_metric="logloss",
                          n_jobs=4, random_state=RNG, verbosity=0)
    else:
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, n_jobs=4,
                           random_state=RNG, verbose=-1)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()),
                     ("smote", SMOTE(k_neighbors=5, random_state=RNG)), ("m", m)])
MODELS = ["Logistic regression", "Random forest", "XGBoost", "LightGBM"]

def spatial_groups(d, k, seed):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(d[["Lon", "Lat"]].values)

def oof_spatial(d, y, feats, name, k=20, seed=0):
    g = spatial_groups(d, k, seed)
    X = d[feats].values; p = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(X, y, g):
        if y[tr].sum() < 6: continue
        mdl = make(name).fit(X[tr], y[tr]); p[te] = mdl.predict_proba(X[te])[:, 1]
    return p

def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(recall=recall_score(y, yh), precision=precision_score(y, yh, zero_division=0),
                f1=f1_score(y, yh), roc=roc_auc_score(y, p), pr=average_precision_score(y, p))

def boot(y, p, n=300, seed=1):
    r = np.random.RandomState(seed); roc, pr = [], []
    for _ in range(n):
        i = r.randint(0, len(y), len(y))
        if y[i].sum() == 0: continue
        roc.append(roc_auc_score(y[i], p[i])); pr.append(average_precision_score(y[i], p[i]))
    return np.percentile(roc, [2.5, 97.5]), np.percentile(pr, [2.5, 97.5])

# ---------------------------------------------------------------- run
d = load_lakes(); ev = load_events(); d = add_country(d)
y, nmatch = label_lakes(d, ev, 1.0)
d["y"] = y
say(f"lakes with full attributes: {len(d)}; events with coords: {len(ev)}; events matched <=1 km: {nmatch}")
say(f"outburst lakes: {y.sum()} ({y.mean()*100:.2f}%); Pakistan lakes: {(d.cc=='PK').sum()}, outburst: {y[d.cc=='PK'].sum()}")
d.to_csv(os.path.join(OUT, "lake_table_built.csv"), index=False)
pk = (d.cc == "PK").values

rows = []
# --- (1) main spatial CV + benchmark, with and without lake type
store = {}
for tag, feats in [("core", FEATS_CORE), ("with_type", FEATS_TYPE)]:
    for name in MODELS:
        p = oof_spatial(d, y, feats, name); store[(tag, name)] = p
        m = metrics(y, p); rc, pc = boot(y, p)
        rows.append(dict(setting=tag, model=name, **m, roc_lo=rc[0], roc_hi=rc[1], pr_lo=pc[0], pr_hi=pc[1]))
        say(tag, name, {k: round(v, 3) for k, v in m.items()}, "PR CI", np.round(pc, 3))
main = pd.DataFrame(rows); main.to_csv(os.path.join(OUT, "main_spatial_cv.csv"), index=False)
say("random-guess PR (prevalence):", round(y.mean(), 4))

# --- (2) published expert hazard index as benchmark (no training needed)
bench = []
for nm, score in [("Authors' hazard index", d.Hazard.values), ("Lake area only", d.Area_2022.values),
                  ("Fast growth only (1990-2022)", d.chg_32y.values)]:
    rc, pc = boot(y, score)
    bench.append(dict(score=nm, roc=roc_auc_score(y, score), pr=average_precision_score(y, score),
                      roc_lo=rc[0], roc_hi=rc[1], pr_lo=pc[0], pr_hi=pc[1],
                      pk_roc=roc_auc_score(y[pk], score[pk]), pk_pr=average_precision_score(y[pk], score[pk])))
bench = pd.DataFrame(bench); bench.to_csv(os.path.join(OUT, "benchmark_scores.csv"), index=False)
say(bench.round(3).to_string())

# --- (2b) paired bootstrap: each model minus the authors' hazard index (same lakes, same resamples)
pair = []
rs = np.random.RandomState(7); NB = 1000
idxs = [rs.randint(0, len(y), len(y)) for _ in range(NB)]
hz = d.Hazard.values
for name in MODELS:
    p = store[("core", name)]; dr, dp = [], []
    for i in idxs:
        if y[i].sum() == 0: continue
        dr.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], hz[i]))
        dp.append(average_precision_score(y[i], p[i]) - average_precision_score(y[i], hz[i]))
    pair.append(dict(model=name, d_roc=np.mean(dr), d_roc_lo=np.percentile(dr, 2.5), d_roc_hi=np.percentile(dr, 97.5),
                     d_pr=np.mean(dp), d_pr_lo=np.percentile(dp, 2.5), d_pr_hi=np.percentile(dp, 97.5)))
pair = pd.DataFrame(pair); pair.to_csv(os.path.join(OUT, "paired_vs_hazard.csv"), index=False)
say("model minus hazard index (paired bootstrap, 95% CI):"); say(pair.round(3).to_string())

# --- (2c) calibration: are the model scores usable as probabilities? (out-of-fold, unseen map areas)
# SMOTE trains on artificially balanced data, so raw scores tend to overstate risk. We check this directly.
from sklearn.calibration import calibration_curve
base_brier = y.mean() * (1 - y.mean())          # Brier score of always predicting the prevalence
cal = []
for name in MODELS:
    p = store[("core", name)]
    pc_ = np.clip(p, 1e-6, 1 - 1e-6); lg = np.log(pc_ / (1 - pc_)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)      # calibration intercept and slope
    br = brier_score_loss(y, p)
    bb = [brier_score_loss(y[i], p[i]) for i in idxs if y[i].sum() > 0]
    cal.append(dict(model=name, brier=br, brier_lo=np.percentile(bb, 2.5), brier_hi=np.percentile(bb, 97.5),
                    brier_baseline=base_brier, brier_skill=1 - br / base_brier,
                    mean_predicted=p.mean(), observed_rate=y.mean(),
                    cal_intercept=lr.intercept_[0], cal_slope=lr.coef_[0, 0]))
cal = pd.DataFrame(cal); cal.to_csv(os.path.join(OUT, "calibration.csv"), index=False)
say("calibration (out-of-fold). Brier skill <0 means worse than always predicting the prevalence;")
say("mean_predicted far above observed_rate means scores overstate risk; slope <1 means over-confident:")
say(cal.round(4).to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ccol = {"Logistic regression": "#666", "Random forest": "#2a7de1", "XGBoost": "#f37431", "LightGBM": "#05b58e"}
for name in MODELS:
    p = store[("core", name)]
    fo, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax[0].plot(mp, fo, "o-", color=ccol[name], label=name)
    ax[1].hist(p, bins=30, histtype="step", color=ccol[name], label=name)
mx = max(ax[0].get_xlim()[1], ax[0].get_ylim()[1])
ax[0].plot([0, mx], [0, mx], ":", color="gray", label="Perfect calibration")
ax[0].set(xlabel="Mean predicted probability", ylabel="Observed outburst rate", title="Reliability (8 quantile bins)")
ax[1].set(xlabel="Predicted probability", ylabel="Number of lakes", title="Score distribution", yscale="log")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_calibration.png"), dpi=200); plt.close()

# --- (3) Pakistan hold-out (train outside PK, test on PK)
prow = []
for tag, feats in [("core", FEATS_CORE), ("with_type", FEATS_TYPE)]:
    for name in MODELS:
        mdl = make(name).fit(d.loc[~pk, feats].values, y[~pk])
        p = mdl.predict_proba(d.loc[pk, feats].values)[:, 1]
        m = metrics(y[pk], p); tn, fp, fn, tp = confusion_matrix(y[pk], (p >= .5).astype(int)).ravel()
        prow.append(dict(setting=tag, model=name, n=int(pk.sum()), pos=int(y[pk].sum()), tp=tp, fp=fp, fn=fn, tn=tn, **m))
pkdf = pd.DataFrame(prow); pkdf.to_csv(os.path.join(OUT, "pakistan_holdout.csv"), index=False)
say("PK prevalence", round(y[pk].mean(), 3)); say(pkdf.round(3).to_string())

# --- (4) robustness: seeds x cluster counts (core features, boosting models)
rob = []
for name in ["XGBoost", "LightGBM"]:
    for k in [10, 20, 40]:
        for seed in range(5):
            p = oof_spatial(d, y, FEATS_CORE, name, k=k, seed=seed)
            rob.append(dict(model=name, k=k, seed=seed, pr=average_precision_score(y, p), roc=roc_auc_score(y, p)))
rob = pd.DataFrame(rob); rob.to_csv(os.path.join(OUT, "robustness_cluster_seed.csv"), index=False)
say(rob.groupby(["model", "k"])[["pr", "roc"]].agg(["mean", "std"]).round(3).to_string())

# --- (5) robustness: label tolerance and event year
lab = []
for tol in [0.5, 1.0, 2.0]:
    for miny in [None, 1990, 2000]:
        yy, nm = label_lakes(d, ev, tol, miny)
        if yy.sum() < 30: continue
        p = oof_spatial(d, yy, FEATS_CORE, "LightGBM")
        lab.append(dict(tol_km=tol, min_year=miny or 0, pos=int(yy.sum()), pr=average_precision_score(yy, p),
                        roc=roc_auc_score(yy, p), prev=yy.mean(),
                        hazard_roc=roc_auc_score(yy, d.Hazard.values), hazard_pr=average_precision_score(yy, d.Hazard.values)))
lab = pd.DataFrame(lab); lab.to_csv(os.path.join(OUT, "robustness_labels.csv"), index=False)
say(lab.round(3).to_string())

# --- (6) SHAP (XGBoost, core features), fitted on all lakes for explanation only
import shap
mdl = make("XGBoost").fit(d[FEATS_CORE].values, y)
Xt = mdl[:-2].transform(d[FEATS_CORE].values)
sv = shap.TreeExplainer(mdl.named_steps["m"]).shap_values(Xt)
imp = pd.Series(np.abs(sv).mean(0), index=FEATS_CORE).sort_values(ascending=False)
say("mean |SHAP|:\n" + imp.round(3).to_string()); imp.to_csv(os.path.join(OUT, "shap_importance.csv"))
plt.figure(); shap.summary_plot(sv, pd.DataFrame(Xt, columns=FEATS_CORE), show=False, max_display=11)
plt.title("SHAP feature impact (XGBoost, independent dataset)"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_shap.png"), dpi=200); plt.close()

# --- figures: ROC / PR, benchmark bars
from sklearn.metrics import roc_curve, precision_recall_curve
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
cols = {"Logistic regression": "#666", "Random forest": "#2a7de1", "XGBoost": "#f37431", "LightGBM": "#05b58e"}
for name in MODELS:
    p = store[("core", name)]
    f, t, _ = roc_curve(y, p); ax[0].plot(f, t, color=cols[name], label=name)
    pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, color=cols[name], label=name)
f, t, _ = roc_curve(y, d.Hazard.values); ax[0].plot(f, t, "k--", label="Authors' hazard index")
pr, rc, _ = precision_recall_curve(y, d.Hazard.values); ax[1].plot(rc, pr, "k--", label="Authors' hazard index")
ax[0].plot([0, 1], [0, 1], ":", color="gray"); ax[1].axhline(y.mean(), ls=":", color="gray", label="Random guess")
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (unseen map areas)")
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (unseen map areas)")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_roc_pr.png"), dpi=200); plt.close()
say("done")
