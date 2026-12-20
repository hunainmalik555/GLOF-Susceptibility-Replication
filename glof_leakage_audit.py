"""
GLOF hazard classification on hazard_df_lg_2023.csv  -  simple pipeline + honest validation
=========================================================================================

Same libraries and steps as the original notebook (pandas, scikit-learn, XGBoost, LightGBM,
SMOTE, SHAP), with these fixes:

  1. LEAKAGE AUDIT   - the "is_imputed_*" columns reveal the label (25-60% of GLOF lakes have imputed
                       lake area / expansion rates, almost no stable lakes do). We drop them and show
                       how much the score changes.
  2. SOURCE ARTEFACTS- GLOF lakes and stable lakes were processed by different code and come from different
                       catalogues, so "lake type" (mostly 'other' for stable lakes) can reveal the data source.
                       We therefore report a CONSERVATIVE setting without lake type, on complete rows only.
  3. SPATIAL TEST    - lakes close together look alike, so a random split is too easy. We hold out whole
                       map areas (k-means clusters of latitude/longitude).
  4. PAKISTAN TEST   - train on lakes outside Pakistan, test on Pakistani lakes.
  5. BETTER METRICS  - F1, recall, PR-AUC, ROC-AUC with confidence intervals, not just accuracy.
                       (The hand-made "demo lakes" are removed: they prove nothing.)

How to run
  pip install pandas numpy scikit-learn matplotlib xgboost lightgbm imbalanced-learn shap reverse_geocoder
  Optional (exact country borders): pip install geopandas, and put ne_10m_admin_0_countries.shp (+ .dbf/.shx/.prj) in data/.
  Put hazard_df_lg_2023.csv next to this file (or in a folder called data), then run it.
  Everything is saved to the "outputs_hazard" folder. Run time: under a minute.

IMPORTANT for your report: cite the source of the CSV (the GLOF_Risk_ML_Pipeline repository and its authors)
and say clearly what is yours: the leakage audit, spatial validation and the Pakistan hold-out.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "outputs_hazard"
SEED = 42
N_BOOT = 300
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
LOG = []


def say(t=""):
    print(t)
    LOG.append(str(t))


# ------------------------------------------------------------------------------
# 1. LOAD AND CLEAN  (same steps as your original code)
# ------------------------------------------------------------------------------
def load():
    for p in (SCRIPT_DIR / "hazard_df_lg_2023.csv", SCRIPT_DIR / "data" / "hazard_df_lg_2023.csv"):
        if p.exists():
            df = pd.read_csv(p)
            break
    else:
        sys.exit("Put hazard_df_lg_2023.csv next to this script (or inside a folder named data).")
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    say(f"Loaded {n0} rows; after removing duplicates: {len(df)} lakes; GLOF lakes: {int(df.GLOF.sum())} "
        f"({df.GLOF.mean() * 100:.1f}%)")
    return df


def add_country(df):
    boundary = SCRIPT_DIR / "data" / "ne_10m_admin_0_countries.shp"

    if boundary.exists():
        try:
            import geopandas as gpd
        except ImportError as exc:
            sys.exit("geopandas is required for exact country boundaries. Run: pip install geopandas. " + str(exc))

        countries = gpd.read_file(boundary)[["ISO_A2", "geometry"]]
        countries = countries[countries.geometry.notna() & ~countries.geometry.is_empty]
        points = gpd.GeoDataFrame(
            index=df.index,
            geometry=gpd.points_from_xy(df.Longitude, df.Latitude),
            crs="EPSG:4326",
        )
        assigned = gpd.sjoin(points, countries, how="left", predicate="within")
        codes = assigned.groupby(level=0)["ISO_A2"].first().reindex(df.index)
        df["cc"] = codes.fillna("XX").replace("-99", "XX").astype(str).values
        say(f"Exact country boundaries: {(df.cc == 'PK').sum()} Pakistani lakes")
        return df

    try:
        import reverse_geocoder as rg
    except ImportError as exc:
        sys.exit("Exact boundary data is missing and reverse_geocoder is unavailable: " + str(exc))

    res = rg.search(list(zip(df.Latitude, df.Longitude)), mode=1)
    df["cc"] = [r["cc"] for r in res]
    say(f"reverse_geocoder: {(df.cc == 'PK').sum()} Pakistani lakes")
    return df


def feature_matrix(df, drop_flags=True, drop_type=False):
    flags = [c for c in df.columns if c.startswith("is_imputed")]
    X = df.drop(columns=["Unnamed: 0", "Longitude", "Latitude", "GLOF", "Hazard_Prob", "cc"] +
                (flags if drop_flags else []))
    X = pd.get_dummies(X, columns=["Lake_type_simplified"], drop_first=True).astype(float)
    if drop_type:
        X = X.drop(columns=[c for c in X.columns if c.startswith("Lake_type") or c == "is_supraglacial"])
    return X


# ------------------------------------------------------------------------------
# 2. MODELS  (scaler -> SMOTE -> model, exactly as in your code; SMOTE only touches training data)
# ------------------------------------------------------------------------------
def pipe(model):
    return ImbPipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler()), ("smote", SMOTE(k_neighbors=5, random_state=SEED)),
                        ("model", model)])


MODELS = {
    "Logistic regression": lambda: pipe(LogisticRegression(max_iter=3000)),
    "Random forest": lambda: pipe(RandomForestClassifier(n_estimators=300, max_depth=8, random_state=SEED, n_jobs=-1)),
    "XGBoost": lambda: pipe(XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                                          eval_metric="logloss", random_state=SEED, n_jobs=1)),
    "LightGBM": lambda: pipe(LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                            random_state=SEED, verbose=-1)),
}


def spatial_groups(df, k=20):
    return KMeans(k, random_state=0, n_init=10).fit_predict(df[["Longitude", "Latitude"]])


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(y, pred), recall=recall_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), F1=f1_score(y, pred),
                ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p))


def boot_ci(y, p, fn, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.grid(color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


# ------------------------------------------------------------------------------
# 3. ONE FULL EVALUATION (comparison, Pakistan hold-out, figures) FOR A CHOSEN SETTING
# ------------------------------------------------------------------------------
def evaluate_setting(d, kw, tag, title):
    y = d.GLOF.astype(int).to_numpy()
    groups = spatial_groups(d)
    pk = (d.cc == "PK").to_numpy()
    X = feature_matrix(d, **kw)
    say("\n" + "=" * 78)
    say(f"SETTING {title}")
    say(f"{len(d)} lakes, {int(y.sum())} GLOF; Pakistan: {pk.sum()} lakes, {int(y[pk].sum())} GLOF")
    say("=" * 78)

    # model comparison on unseen map areas
    preds, rows = {}, []
    for name, mk in MODELS.items():
        p = cross_val_predict(mk(), X, y, cv=GroupKFold(5), groups=groups, method="predict_proba")[:, 1]
        preds[name] = p
        m = metrics(y, p)
        lo, hi = boot_ci(y, p, average_precision_score)
        lo2, hi2 = boot_ci(y, p, roc_auc_score)
        rows.append({"model": name, **{k: round(v, 3) for k, v in m.items()},
                     "PR_AUC_95CI": f"{lo:.3f}-{hi:.3f}", "ROC_AUC_95CI": f"{lo2:.3f}-{hi2:.3f}"})
    comp = pd.DataFrame(rows)
    say(f"\nModel comparison, spatial 5-fold CV (random-guess PR-AUC = {y.mean():.3f}):")
    say(comp.to_string(index=False))
    comp.to_csv(OUT / f"table_model_comparison_{tag}.csv", index=False)
    best = comp.sort_values("PR_AUC", ascending=False).iloc[0]["model"]
    say(f"Best model by PR-AUC: {best}")

    # Pakistan hold-out
    rows = []
    if pk.sum() and 0 < y[pk].sum() < pk.sum():
        for name, mk in MODELS.items():
            q = mk().fit(X[~pk], y[~pk]).predict_proba(X[pk])[:, 1]
            rows.append({"model": name, **{k: round(v, 3) for k, v in metrics(y[pk], q).items()}})
        pkt = pd.DataFrame(rows)
        say(f"\nPakistan hold-out (trained without any Pakistani lake); random-guess PR-AUC = {y[pk].mean():.3f}:")
        say(pkt.to_string(index=False))
        pkt.to_csv(OUT / f"table_pakistan_holdout_{tag}.csv", index=False)

    # figures
    cols = dict(zip(MODELS, [INK2, BLUE, ORANGE, AQUA]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
    for name in MODELS:
        fpr, tpr, _ = roc_curve(y, preds[name]); a1.plot(fpr, tpr, color=cols[name], lw=2, label=name)
        pr_, rc_, _ = precision_recall_curve(y, preds[name]); a2.plot(rc_, pr_, color=cols[name], lw=2, label=name)
    a1.plot([0, 1], [0, 1], color="#999999", ls=":", label="Random guess")
    a2.axhline(y.mean(), color="#999999", ls=":", label="Random guess")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (unseen map areas)")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (unseen map areas)")
    for a in (a1, a2):
        style(a); a.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Setting {title}", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / f"fig1_roc_pr_{tag}.png", dpi=200); plt.close(fig)

    cm = confusion_matrix(y, (preds[best] >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor="white")
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center", color="white" if v > cm.max() / 2 else INK, fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Stable", "GLOF"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Stable", "GLOF"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{best}: unseen map areas ({tag})", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"fig3_confusion_matrix_{tag}.png", dpi=200); plt.close(fig)

    fitted = MODELS["XGBoost"]().fit(X, y)
    Xs = pd.DataFrame(fitted[:-2].transform(X), columns=X.columns)
    sv = shap.TreeExplainer(fitted.named_steps["model"]).shap_values(Xs)
    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, Xs, max_display=12, show=False)
    plt.title(f"SHAP feature impact (XGBoost, {tag})", fontsize=12, pad=10)
    plt.tight_layout(); plt.savefig(OUT / f"fig4_shap_{tag}.png", dpi=200); plt.close()
    imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
    say("\nMean |SHAP| (top 6):\n" + imp.head(6).round(3).to_string())


# ------------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    say("=" * 78 + "\nGLOF HAZARD CLASSIFICATION - leakage-aware evaluation\n" + "=" * 78)
    df = add_country(load())

    # ---- A. leakage audit ------------------------------------------------------
    say("\n" + "-" * 78 + "\nSTEP A: LEAKAGE AUDIT (XGBoost)\n" + "-" * 78)
    flags = [c for c in df.columns if c.startswith("is_imputed")]
    say("Share of lakes with an 'imputed' value, by class (a good feature should NOT differ like this):")
    say(df.groupby("GLOF")[flags].mean().round(2).T.rename(columns={0: "stable", 1: "GLOF"}).to_string())
    say("\nLake type vs label (stable / GLOF) - 'other' lakes are almost all stable, 'ice' lakes almost all GLOF:")
    say(pd.crosstab(df.Lake_type_simplified, df.GLOF).rename(columns={0: "stable", 1: "GLOF"}).to_string())
    complete = (df[flags].sum(axis=1) == 0).to_numpy()
    variants = [
        ("1. As originally submitted", dict(drop_flags=False), None),
        ("2. Imputed flags removed", dict(drop_flags=True), None),
        ("3. Only complete rows, no imputed values", dict(drop_flags=True), complete),
        ("4. Complete rows + lake type removed (conservative)", dict(drop_flags=True, drop_type=True), complete),
    ]
    rows = []
    for name, kw, mask in variants:
        d = df if mask is None else df[mask].reset_index(drop=True)
        X, yy, g = feature_matrix(d, **kw), d.GLOF.astype(int).to_numpy(), spatial_groups(d)
        Xtr, Xte, ytr, yte = train_test_split(X, yy, test_size=0.25, stratify=yy, random_state=SEED)
        m_rand = metrics(yte, MODELS["XGBoost"]().fit(Xtr, ytr).predict_proba(Xte)[:, 1])
        ps = cross_val_predict(MODELS["XGBoost"](), X, yy, cv=GroupKFold(5), groups=g, method="predict_proba")[:, 1]
        m_sp = metrics(yy, ps)
        te = (d.cc == "PK").to_numpy()
        m_pk = {"ROC_AUC": np.nan, "PR_AUC": np.nan}
        if te.sum() and 0 < yy[te].sum() < te.sum():
            q = MODELS["XGBoost"]().fit(X[~te], yy[~te]).predict_proba(X[te])[:, 1]
            m_pk = metrics(yy[te], q)
        rows.append({"setting": name, "lakes": len(d), "GLOF": int(yy.sum()),
                     "random_split_accuracy": m_rand["accuracy"], "random_split_F1": m_rand["F1"],
                     "spatial_F1": m_sp["F1"], "spatial_ROC": m_sp["ROC_AUC"], "spatial_PR": m_sp["PR_AUC"],
                     "pakistan_ROC": m_pk["ROC_AUC"], "pakistan_PR": m_pk["PR_AUC"]})
        print("  done:", name)
    audit = pd.DataFrame(rows)
    say("\n" + audit.round(3).to_string(index=False))
    say("Reading: the score falls as artefacts are removed; the honest number is the lower one.")
    audit.to_csv(OUT / "table_leakage_audit.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="white")
    xs = np.arange(len(audit)); w = 0.26
    ax.bar(xs - w, audit.random_split_accuracy, w, color=INK2, label="Accuracy, random split (original headline)")
    ax.bar(xs, audit.spatial_F1, w, color=BLUE, label="F1, unseen map areas")
    ax.bar(xs + w, audit.spatial_PR, w, color=ORANGE, label="PR-AUC, unseen map areas")
    ax.set_xticks(xs); ax.set_xticklabels([s.split(". ")[0] for s in audit.setting])
    ax.set_xlabel("Setting (1 = original, 2 = flags removed, 3 = complete rows, 4 = also lake type removed)")
    ax.set_ylim(0, 1.3); ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.set_title("How the score changes as data artefacts are removed", loc="left", fontsize=12)
    style(ax); ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "fig2_leakage_audit.png", dpi=200); plt.close(fig)

    # ---- B/C/D. full evaluation: an upper bound and the conservative headline ---
    evaluate_setting(df, dict(drop_flags=True), "setting2",
                     "2 (imputed flags removed, all rows) - upper bound")
    evaluate_setting(df[complete].reset_index(drop=True), dict(drop_flags=True, drop_type=True), "setting4",
                     "4 (complete rows, lake type removed) - CONSERVATIVE, recommended headline")

  
    (OUT / "summary.txt").write_text("\n".join(LOG), encoding="utf-8")
    say(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()