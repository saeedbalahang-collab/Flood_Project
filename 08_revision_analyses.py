# -*- coding: utf-8 -*-
"""

HOW TO RUN (Colab, GPU runtime)
  1. Run the existing pipeline first, same runtime:
       %run 01_data_preparation.py ; %run 03_model_evaluation.py
       %run 04_spatial_transfer_data_preparation.py
     (they create ./flood_project_workspace/Results/... which this file reads)
  2. For sections I and J also keep the outputs of catchment.py
     (/content/Results/...) and Data.csv from the repository.
  3. %run 08_revision_analyses.py       -> runs everything in RUN below
     or import it and call a single section, e.g. sec_D_block_bootstrap(D)

Nothing here tunes anything on the test set or on the transfer catchments:
thresholds are always the validation-derived F1-optimal ones (as in the paper).
Outputs (csv + png) go to ./revision_outputs/
"""
import os, sys, json, platform, warnings
import numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr, ks_2samp, beta
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss, precision_recall_curve)
warnings.filterwarnings("ignore")

# ----------------------------------------------------------------- CONFIG
WS      = "./flood_project_workspace/Results"
REP_CSV = f"{WS}/ML_Features/Flood_ML_Dataset.csv"
TR_CSV  = f"{WS}/Spatial_Transfer/ML_Features/Flood_ML_Dataset_spatial_transfer.csv"
XGB_PKL = f"{WS}/ML_Models/Optuna_Optimization/Best_XGBoost.pkl"
CAT_PKL = f"{WS}/ML_Models/Optuna_Optimization/Best_CatBoost.pkl"
SEL_DIR = "/content/Results"          # output folder of catchment.py
ATTR_CSV = "Data.csv"                 # CAMELS attributes (in the repository)
OUT     = os.path.abspath("./revision_outputs")   # absolute: independent of later %cd
SEED, N_BOOT = 42, 2000
USE_GPU = True   # CPU run: the Colab CUDA driver is unusable here (CatBoost error 35). Section F then takes ~30-60 min.
DROP = ["Flood_Event", "Q", "gauge_id", "Date"]
MODELS = {"XGBoost": "p_xgb", "CatBoost": "p_cat"}
# the 21 static descriptors used for the distance analysis (script 05; Section 4.4.2).
# (The earlier 19-descriptor list, without pet_mean and high_prec_dur, ranks the seven transfer
#  gauges identically, so outputs F2 and H are unchanged.)
DIST_FEATS = ["p_mean", "pet_mean", "frac_snow", "aridity",
              "high_prec_freq", "high_prec_dur",
              "elev_mean", "slope_mean", "area_gages2",
              "soil_depth_pelletier", "soil_porosity", "soil_conductivity",
              "sand_frac", "clay_frac", "frac_forest",
              "lai_max", "lai_diff", "gvf_max", "gvf_diff",
              "carbonate_rocks_frac", "geol_permeability"]
RUN = dict(A=True, B=True, C=True, D=True, E=True, F=True, G=True, H=True,
           I=True, J=True, K=True, L=True)
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------- UTILITIES
def wilson(k, n, a=0.05):
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    z = 1.959964
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def best_f1_threshold(y, p):
    """Same rule as the paper: F1-maximising threshold on 0.01..0.98 (validation only)."""
    best, bt = -1, 0.5
    for t in np.arange(0.01, 0.99, 0.01):
        pr = p >= t
        tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = ((~pr) & (y == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0
        if f1 > best:
            best, bt = f1, t
    return round(float(bt), 2)


def conf(y, p, t):
    pr = p >= t
    tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum())
    fn = int(((~pr) & (y == 1)).sum()); tn = int(((~pr) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, precision=prec, recall=rec, F1=f1)


def safe_auc(f, y, p):
    return f(y, p) if 0 < y.sum() < len(y) else np.nan


def add_episodes(df):
    """Independent flood episodes = runs of consecutive exceedance days per gauge."""
    df = df.sort_values(["gauge_id", "Date"]).reset_index(drop=True)
    prev_flood = df.groupby("gauge_id")["Flood_Event"].shift(1, fill_value=0)
    prev_date = df.groupby("gauge_id")["Date"].shift(1)
    contiguous = (df["Date"] - prev_date).dt.days == 1
    start = ((df["Flood_Event"] == 1) & ~((prev_flood == 1) & contiguous)).astype(int)
    df["episode"] = np.where(df["Flood_Event"] == 1, start.groupby(df["gauge_id"]).cumsum(), 0)
    return df


def episode_hits(df, pcol, t):
    """Per-episode detection: an episode is hit if >=1 of its days is predicted >= t."""
    f = df[df["episode"] > 0].copy()
    f["hit"] = (f[pcol] >= t).astype(int)
    e = f.groupby(["gauge_id", "episode"])["hit"].max()
    return int(e.sum()), int(len(e))


# ---------------------------------------------------------- DATA / MODELS
def make_dist_table(D):
    """Z-score Euclidean and Mahalanobis distance exactly as in script 05."""
    tr = D["train"].groupby("gauge_id")[DIST_FEATS].first()
    tf = D["transfer"].groupby("gauge_id")[DIST_FEATS].first()
    sc = StandardScaler().fit(tr.values)
    Xt, Xf = sc.transform(tr.values), sc.transform(tf.values)
    mu = Xt.mean(0)
    cov = np.cov(Xt, rowvar=False) + np.eye(Xt.shape[1]) * 1e-6
    ci = np.linalg.inv(cov)
    out = pd.DataFrame({"gauge_id": tf.index,
                        "Euclid": np.sqrt(((Xf - mu) ** 2).sum(1)),
                        "Mahalanobis": [float(np.sqrt((r - mu) @ ci @ (r - mu))) for r in Xf]})
    return out.set_index("gauge_id")


def load_all():
    rep = pd.read_csv(REP_CSV, parse_dates=["Date"])
    tr_all = pd.read_csv(TR_CSV, parse_dates=["Date"])
    feats = [c for c in rep.columns if c not in DROP]
    cut = lambda df, a, b: df[(df.Date >= a) & (df.Date <= b)].copy()
    D = dict(train=cut(rep, "1980-01-01", "2008-12-31"),
             val=cut(rep, "2009-01-01", "2011-12-31"),
             test=cut(rep, "2012-01-01", "2014-12-31"),
             transfer=cut(tr_all, "2012-01-01", "2014-12-31"))
    D["_tr_all"], D["_feats"] = tr_all, feats
    # --- transfer labels: per-gauge Q95 from the 1980-2008 record ONLY, as in script 04 (y_transfer).
    # The Flood_Event column stored in the transfer ML-feature file uses the FULL-record Q95 and must NOT be used.
    q95_tr = tr_all[tr_all.Date <= "2008-12-31"].groupby("gauge_id")["Q"].apply(lambda v: np.percentile(v.dropna(), 95))
    D["transfer"]["Flood_Event"] = (D["transfer"]["Q"] >= D["transfer"]["gauge_id"].map(q95_tr)).astype(int)
    print("transfer flood days per gauge (paper Table 4: 2324400:114, 4045500:64, 5131500:93, 6452000:40, "
          "10259200:1, 13340000:62, 14166500:63):", D["transfer"].groupby("gauge_id")["Flood_Event"].sum().to_dict())
    sc = StandardScaler().fit(D["train"][feats])          # as in script 04 (fit on train only)
    D["_scaler"] = sc
    xgb, cat = joblib.load(XGB_PKL), joblib.load(CAT_PKL)
    D["_models"] = dict(xgb=xgb, cat=cat)
    for k in ("train", "val", "test", "transfer"):
        X = pd.DataFrame(sc.transform(D[k][feats]), columns=feats, index=D[k].index)
        D[k]["p_xgb"] = xgb.predict_proba(X)[:, 1]
        D[k]["p_cat"] = cat.predict_proba(X)[:, 1]
    D["thr"] = {m: best_f1_threshold(D["val"]["Flood_Event"].values, D["val"][c].values)
                for m, c in MODELS.items()}
    D["dist"] = make_dist_table(D)
    print("validation-derived thresholds:", D["thr"])
    return D


# ======================================================================
# A  R2-1  one table of counts for every partition and transfer gauge;
#          threshold stated for every classification result; confusion matrices
# ======================================================================
def sec_A_counts(D):
    rows = []
    for k in ("train", "val", "test"):
        y = D[k]["Flood_Event"]
        rows.append(dict(set=k, gauge="ALL 40", n=len(y), positives=int(y.sum()),
                         negatives=int((1 - y).sum()), positive_rate_pct=100 * y.mean()))
    for g, d in D["transfer"].groupby("gauge_id"):
        y = d["Flood_Event"]
        rows.append(dict(set="transfer(2012-14)", gauge=g, n=len(y), positives=int(y.sum()),
                         negatives=int((1 - y).sum()), positive_rate_pct=100 * y.mean()))
    y = D["transfer"]["Flood_Event"]
    rows.append(dict(set="transfer(2012-14)", gauge="ALL 7", n=len(y), positives=int(y.sum()),
                     negatives=int((1 - y).sum()), positive_rate_pct=100 * y.mean()))
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/A1_sample_counts.csv", index=False)

    cm = []
    scopes = [("test", D["test"])] + [("transfer ALL", D["transfer"])] + \
             [(f"transfer {g}", d) for g, d in D["transfer"].groupby("gauge_id")]
    for m, c in MODELS.items():
        for tname, thr in (("0.50 (Table 3)", 0.5), (f"validation-F1 ({D['thr'][m]})", D["thr"][m])):
            for sname, d in scopes:
                cm.append(dict(model=m, threshold=tname, scope=sname,
                               **conf(d["Flood_Event"].values, d[c].values, thr)))
    cm = pd.DataFrame(cm); cm.to_csv(f"{OUT}/A2_confusion_matrices.csv", index=False)
    return t, cm


# ======================================================================
# B  R2-6 / R2-7 / R1-Results(ii)  extreme events: per-basin definition,
#    counts + denominators + Wilson CIs, day-level and episode-level
# ======================================================================
def sec_B_extreme(D):
    d = add_episodes(D["test"])
    fl = d[d["Flood_Event"] == 1]
    defs = {
        "pooled Q90 of flood-day discharge (as in submitted paper)":
            fl[fl["Q"] >= fl["Q"].quantile(0.90)],
        "per-basin Q90 of flood-day discharge (new definition)":
            fl[fl["Q"] >= fl.groupby("gauge_id")["Q"].transform(lambda s: s.quantile(0.90))]}
    rows = []
    for dn, ext in defs.items():
        for m, c in MODELS.items():
            for tn, thr in (("validation-F1", D["thr"][m]), ("0.50", 0.5)):
                k = int((ext[c] >= thr).sum()); n = len(ext); lo, hi = wilson(k, n)
                rows.append(dict(definition=dn, model=m, threshold=f"{tn} ({thr})",
                                 detected=k, extreme_days=n, rate=k / n, CI95_lo=lo, CI95_hi=hi))
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/B1_extreme_day_detection.csv", index=False)

    # independent episodes (all flood episodes, not only extreme)
    rows = []
    for m, c in MODELS.items():
        for sname, dd in (("test (40 basins)", d),):
            h, n = episode_hits(dd, c, D["thr"][m]); lo, hi = wilson(h, n)
            rows.append(dict(model=m, scope=sname, episodes=n, hit=h, rate=h / n,
                             CI95_lo=lo, CI95_hi=hi))
        tr = add_episodes(D["transfer"])
        for g, dd in tr.groupby("gauge_id"):
            h, n = episode_hits(dd, c, D["thr"][m]); lo, hi = wilson(h, n)
            rows.append(dict(model=m, scope=f"transfer {g}", episodes=n, hit=h,
                             rate=h / n if n else np.nan, CI95_lo=lo, CI95_hi=hi))
    e = pd.DataFrame(rows); e.to_csv(f"{OUT}/B2_episode_detection.csv", index=False)
    return r, e


# ======================================================================
# C  R2-5 / R2-6 / R1-Results(iv)  per-catchment results with positive and
#    episode counts; singleton gauges flagged
# ======================================================================
def sec_C_per_catchment(D):
    rows = []
    for scope, df in (("test", D["test"]), ("transfer", D["transfer"])):
        df = add_episodes(df)
        for g, d in df.groupby("gauge_id"):
            y = d["Flood_Event"].values
            row = dict(scope=scope, gauge=g, n=len(d), positives=int(y.sum()),
                       episodes=int(d["episode"].max()),
                       singleton_or_few=bool(y.sum() < 5))
            for m, c in MODELS.items():
                p, t = d[c].values, D["thr"][m]
                cc = conf(y, p, t)
                h, ne = episode_hits(d, c, t)
                row.update({f"{m}_PR_AUC": safe_auc(average_precision_score, y, p),
                            f"{m}_ROC_AUC": safe_auc(roc_auc_score, y, p),
                            f"{m}_recall": cc["recall"], f"{m}_precision": cc["precision"],
                            f"{m}_F1": cc["F1"], f"{m}_episodes_hit": h})
            rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/C_per_catchment.csv", index=False)
    return t


# ======================================================================
# D  R2-9 / R1-Results(i)  block / hierarchical bootstrap
#    resampling unit: catchments (with replacement), then calendar-month blocks
#    inside each; compared with the naive day-level bootstrap
# ======================================================================
def _blocks(df):
    """Per catchment: list of index arrays, one per calendar month (the resampling blocks)."""
    df = df.reset_index(drop=True)
    key = df["Date"].dt.to_period("M").astype(str)
    by = {}
    for (g, _), ix in df.groupby(["gauge_id", key]).indices.items():
        by.setdefault(g, []).append(np.asarray(ix))
    return df, list(by.values())


def _metrics(y, ps):
    r = {}
    for m, p in ps.items():
        r[f"{m}_PR_AUC"] = average_precision_score(y, p)
        r[f"{m}_ROC_AUC"] = roc_auc_score(y, p)
        r[f"{m}_Brier"] = brier_score_loss(y, p)
    r["PR_AUC_diff"] = r["XGBoost_PR_AUC"] - r["CatBoost_PR_AUC"]
    return r


def hier_indices(blocks, rng):
    gsel = rng.integers(0, len(blocks), len(blocks))
    parts = []
    for gi in gsel:
        bl = blocks[gi]
        sel = rng.integers(0, len(bl), len(bl))
        parts.extend(bl[j] for j in sel)
    return np.concatenate(parts)


def sec_D_block_bootstrap(D, B=N_BOOT, scope="test"):
    df, blocks = _blocks(D[scope])
    y = df["Flood_Event"].values
    ps = {m: df[c].values for m, c in MODELS.items()}
    rng = np.random.default_rng(SEED)
    naive, hier = [], []
    for _ in range(B):
        i = rng.integers(0, len(df), len(df))
        if 0 < y[i].sum() < len(i):
            naive.append(_metrics(y[i], {m: p[i] for m, p in ps.items()}))
        i = hier_indices(blocks, rng)
        if 0 < y[i].sum() < len(i):
            hier.append(_metrics(y[i], {m: p[i] for m, p in ps.items()}))
    pd.DataFrame(hier).to_csv(f"{OUT}/D_bootstrap_draws_{scope}.csv", index=False)   # for redrawing Figure 5
    pt = _metrics(y, ps)
    rows = []
    for k in pt:
        for nm, arr in (("naive day-level", naive), ("catchment + month-block", hier)):
            v = np.array([a[k] for a in arr])
            rows.append(dict(metric=k, bootstrap=nm, point=pt[k], CI_lo=np.percentile(v, 2.5),
                             CI_hi=np.percentile(v, 97.5), width=np.ptp(np.percentile(v, [2.5, 97.5]))))
    r = pd.DataFrame(rows)
    v = np.array([a["PR_AUC_diff"] for a in hier])
    p2 = 2 * min((v <= 0).mean(), (v >= 0).mean())
    r.loc[len(r)] = dict(metric="PR_AUC_diff two-sided p (hierarchical)", bootstrap="catchment + month-block",
                         point=pt["PR_AUC_diff"], CI_lo=np.nan, CI_hi=np.nan, width=p2)
    r.to_csv(f"{OUT}/D_bootstrap_{scope}.csv", index=False)
    return r


# ======================================================================
# E  R2-11  Brier skill score, calibration slope/intercept, reliability curves
#    with uncertainty bands, and calibration for the transfer catchments
# ======================================================================
def _calib(y, p, ref):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(pc / (1 - pc)).reshape(-1, 1)
    out = dict(Brier=brier_score_loss(y, p), Brier_ref=np.mean((ref - y) ** 2))
    out["BSS"] = 1 - out["Brier"] / out["Brier_ref"]
    out["mean_pred"], out["obs_rate"] = p.mean(), y.mean()
    if y.sum() >= 10:
        lr = LogisticRegression(C=1e6, max_iter=2000).fit(lp, y)
        out["slope"], out["intercept"] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    else:
        out["slope"] = out["intercept"] = np.nan
    return out


def _rel_curve(y, p, bins=np.linspace(0, 1, 11)):
    ix = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    mp = np.array([p[ix == b].mean() if (ix == b).any() else np.nan for b in range(len(bins) - 1)])
    of = np.array([y[ix == b].mean() if (ix == b).any() else np.nan for b in range(len(bins) - 1)])
    return mp, of


def sec_E_calibration(D, B=500):
    import matplotlib.pyplot as plt
    ref = D["train"]["Flood_Event"].mean()            # climatological reference = training prevalence
    rows = []
    for scope in ("test", "transfer"):
        for m, c in MODELS.items():
            d = D[scope]
            rows.append(dict(scope=scope + " (pooled)", model=m, **_calib(d["Flood_Event"].values, d[c].values, ref)))
    for g, d in D["transfer"].groupby("gauge_id"):
        for m, c in MODELS.items():
            rows.append(dict(scope=f"transfer {g}", model=m, **_calib(d["Flood_Event"].values, d[c].values, ref)))
    t = pd.DataFrame(rows); t.to_csv(f"{OUT}/E1_calibration_summary.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(9, 8))
    for r_, scope in enumerate(("test", "transfer")):
        df, blocks = _blocks(D[scope]); y = df["Flood_Event"].values
        for c_, (m, col) in enumerate(MODELS.items()):
            p = df[col].values; mp0, of0 = _rel_curve(y, p)
            rng = np.random.default_rng(SEED); cur = []
            for _ in range(B):
                i = hier_indices(blocks, rng)
                cur.append(_rel_curve(y[i], p[i])[1])
            cur = np.array(cur); lo, hi = np.nanpercentile(cur, [2.5, 97.5], axis=0)
            a = ax[r_, c_]
            a.plot([0, 1], [0, 1], "k--", lw=.8); a.plot(mp0, of0, "o-")
            ok = ~np.isnan(mp0); a.fill_between(mp0[ok], lo[ok], hi[ok], alpha=.25)
            a.set_title(f"{m} - {scope}"); a.set_xlabel("mean predicted probability"); a.set_ylabel("observed frequency")
    plt.tight_layout(); plt.savefig(f"{OUT}/E2_reliability_bands.png", dpi=300); plt.close()
    return t


# ======================================================================
# F  R2-6 + R1-Methodology(iii)  Q90 / Q98 sensitivity (retrain on GPU with the
#    SAME tuned hyper-parameters; threshold from validation; Q95 = saved models)
# ======================================================================
def _gpu_models(D, ytr):
    xp = D["_models"]["xgb"].get_params(); cp = D["_models"]["cat"].get_params()
    if USE_GPU:
        xp.update(device="cuda", tree_method="hist")
    if xp.get("scale_pos_weight") is not None:
        xp["scale_pos_weight"] = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier
    if USE_GPU:
        cp["task_type"] = "GPU"
    return (lambda: XGBClassifier(**xp)), (lambda: CatBoostClassifier(**{**cp, "verbose": 0}))


def sec_F_threshold_sensitivity(D, quantiles=(0.90, 0.98), model_factory=None):
    feats, sc = D["_feats"], D["_scaler"]
    tr_all = D["_tr_all"]
    q95_chk = D["train"].groupby("gauge_id")["Q"].quantile(0.95)
    agree = (D["test"]["Q"] >= D["test"]["gauge_id"].map(q95_chk)).astype(int).eq(D["test"]["Flood_Event"]).mean()
    print(f"[check] relabelled Q95 vs stored labels on test: {100*agree:.2f}% agree")
    q95_chk_t = tr_all[tr_all.Date <= "2008-12-31"].groupby("gauge_id")["Q"].apply(lambda v: np.percentile(v.dropna(), 95))
    agree_t = (D["transfer"]["Q"] >= D["transfer"]["gauge_id"].map(q95_chk_t)).astype(int).eq(D["transfer"]["Flood_Event"]).mean()
    print(f"[check] relabelled transfer Q95 vs D['transfer'] labels: {100*agree_t:.2f}% agree (must be 100)")
    rows = []
    for q in quantiles:
        thr_rep = D["train"].groupby("gauge_id")["Q"].quantile(q)
        thr_tr = tr_all[tr_all.Date <= "2008-12-31"].groupby("gauge_id")["Q"].quantile(q)
        lab = {k: (D[k]["Q"] >= D[k]["gauge_id"].map(thr_rep if k != "transfer" else thr_tr)).astype(int)
               for k in ("train", "val", "test", "transfer")}
        X = {k: pd.DataFrame(sc.transform(D[k][feats]), columns=feats) for k in lab}
        mkx, mkc = (model_factory(D, lab["train"].values) if model_factory else _gpu_models(D, lab["train"].values))
        print(f"[F] quantile {q}: fitting XGBoost ...", flush=True)
        xgb_m = mkx().fit(X["train"], lab["train"].values)
        print(f"[F] quantile {q}: fitting CatBoost ...", flush=True)
        cat_m = mkc().fit(X["train"], lab["train"].values)
        fit = {"XGBoost": xgb_m, "CatBoost": cat_m}
        recs = {}
        for m, mod in fit.items():
            t = best_f1_threshold(lab["val"].values, mod.predict_proba(X["val"])[:, 1])
            for scope in ("test", "transfer"):
                d = D[scope].assign(y=lab[scope].values, p=mod.predict_proba(X[scope])[:, 1])
                for g, dd in [("ALL", d)] + list(d.groupby("gauge_id")):
                    y, p = dd["y"].values, dd["p"].values; cc = conf(y, p, t)
                    rows.append(dict(quantile=q, model=m, thr=t, scope=scope, gauge=g,
                                     positives=int(y.sum()), prevalence=y.mean(),
                                     PR_AUC=safe_auc(average_precision_score, y, p),
                                     ROC_AUC=safe_auc(roc_auc_score, y, p),
                                     recall=cc["recall"], precision=cc["precision"], F1=cc["F1"]))
    # reference row-set: the saved Q95 models (no retraining)
    for m, c in MODELS.items():
        for scope in ("test", "transfer"):
            d = D[scope]
            for g, dd in [("ALL", d)] + list(d.groupby("gauge_id")):
                y, p = dd["Flood_Event"].values, dd[c].values; cc = conf(y, p, D["thr"][m])
                rows.append(dict(quantile=0.95, model=m, thr=D["thr"][m], scope=scope, gauge=g,
                                 positives=int(y.sum()), prevalence=y.mean(),
                                 PR_AUC=safe_auc(average_precision_score, y, p),
                                 ROC_AUC=safe_auc(roc_auc_score, y, p),
                                 recall=cc["recall"], precision=cc["precision"], F1=cc["F1"]))
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/F_threshold_sensitivity.csv", index=False)
    # does the (non-)relationship with distance depend on the threshold?
    out = []
    tg = r[(r.scope == "transfer") & (r.gauge != "ALL")].copy(); tg["gauge"] = tg["gauge"].astype(type(D["dist"].index[0]))
    for q, d in tg.groupby("quantile"):
        mr = d.groupby("gauge")["recall"].mean().reindex(D["dist"].index)
        rho, p = spearmanr(D["dist"]["Mahalanobis"], mr, nan_policy="omit")
        out.append(dict(quantile=q, spearman_rho=rho, p=p, n=int(mr.notna().sum())))
    pd.DataFrame(out).to_csv(f"{OUT}/F2_rho_by_threshold.csv", index=False)
    return r


# ======================================================================
# G  R2-Minor 6  PR operating curves for representative gauges
#    (descriptive only; the primary evaluation keeps the fixed validation threshold)
# ======================================================================
def sec_G_operating_curves(D, gauges=None):
    import matplotlib.pyplot as plt
    gs = gauges or list(D["transfer"]["gauge_id"].unique())
    fig, ax = plt.subplots(1, len(MODELS), figsize=(11, 4.5), sharey=True)
    grid = []
    for a, (m, c) in zip(np.atleast_1d(ax), MODELS.items()):
        for g in gs:
            d = D["transfer"][D["transfer"].gauge_id == g]; y = d["Flood_Event"].values
            if y.sum() < 5:
                continue
            P, R, T = precision_recall_curve(y, d[c].values)
            a.plot(R, P, lw=1, label=str(g))
            t = D["thr"][m]; cc = conf(y, d[c].values, t)
            a.plot(cc["recall"], cc["precision"], "k*", ms=9)
            for tt in (0.05, 0.10, 0.20, 0.30, 0.50):
                x = conf(y, d[c].values, tt); grid.append(dict(model=m, gauge=g, threshold=tt, **x))
        a.set_title(f"{m} (star = fixed validation threshold)"); a.set_xlabel("recall"); a.set_ylabel("precision")
    np.atleast_1d(ax)[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/G_pr_operating_curves.png", dpi=300); plt.close()
    pd.DataFrame(grid).to_csv(f"{OUT}/G_threshold_grid.csv", index=False)


# ======================================================================
# H  R2-5  n = 7: leave-one-gauge-out and gauge-level bootstrap
# ======================================================================
def sec_H_leave_one_gauge_out(D, B=5000):
    t = pd.read_csv(f"{OUT}/C_per_catchment.csv")
    t = t[t.scope == "transfer"].set_index("gauge")
    dist = D["dist"]["Mahalanobis"].copy(); dist.index = dist.index.astype(t.index.dtype)
    mr = ((t["XGBoost_recall"] + t["CatBoost_recall"]) / 2).reindex(dist.index)
    rho0 = spearmanr(dist, mr)[0]
    rows = [dict(left_out="none", rho=rho0, mean_recall=mr.mean())]
    for g in dist.index:
        k = dist.index != g
        rows.append(dict(left_out=g, rho=spearmanr(dist[k], mr[k])[0], mean_recall=mr[k].mean()))
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(B):
        i = rng.integers(0, len(dist), len(dist))
        if len(set(i)) > 2:
            bs.append((spearmanr(dist.values[i], mr.values[i])[0], mr.values[i].mean()))
    bs = np.array(bs)
    rows.append(dict(left_out="gauge bootstrap 95% CI (lo)", rho=np.nanpercentile(bs[:, 0], 2.5), mean_recall=np.percentile(bs[:, 1], 2.5)))
    rows.append(dict(left_out="gauge bootstrap 95% CI (hi)", rho=np.nanpercentile(bs[:, 0], 97.5), mean_recall=np.percentile(bs[:, 1], 97.5)))
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/H_leave_one_gauge_out.csv", index=False)
    return r


# ======================================================================
# I  R1-Methodology(i),(ii),(iv)  selection diagnostics
#    (i) number of PCs: Kaiser / scree / parallel analysis
#    (ii) how many candidates the 100 km rule rejected, cluster coverage kept
#    (iv) catchments available per cluster before the transfer selection
# ======================================================================
def _hav(la1, lo1, la2, lo2):
    try:
        from geopy.distance import geodesic
        return geodesic((la1, lo1), (la2, lo2)).km
    except Exception:
        p = np.pi / 180
        a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2
        return 12742 * np.arcsin(np.sqrt(a))


def _first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of: " + ", ".join(paths))


def sec_I_selection(SEL=SEL_DIR):
    import matplotlib.pyplot as plt
    F = f"{SEL}/09_Final_Clustering"
    ca = pd.read_csv(f"{F}/Basin_Cluster_Assignment.csv")
    bd = pd.read_csv(f"{F}/Basin_to_Centroid_Distance.csv")
    rep = pd.read_csv(_first_existing(f"{SEL}/11_Final_Selected_Basins/Representative_40_Basins.csv", f"{SEL}/09_Final_Clustering/Representative_40_Basins.csv"))
    tb = pd.read_csv(f"{SEL}/13_Transfer_Basins/Transfer_Basins.csv")
    # (iv) availability per cluster
    n_all = ca.groupby("Cluster").size(); n_rep = rep.groupby("Cluster").size()
    iv = pd.DataFrame({"basins_in_cluster": n_all, "selected_training": n_rep}).fillna(0).astype(int)
    iv["available_for_transfer"] = iv["basins_in_cluster"] - iv["selected_training"]
    tb = tb.set_index("Cluster")
    iv["transfer_gauge"] = tb["gauge_id"]
    iv["transfer_centroid_dist"] = tb["Distance_to_Centroid"]
    pool = bd[~bd.gauge_id.isin(rep.gauge_id)]
    iv["transfer_dist_percentile_among_available"] = [
        100 * (pool[pool.Cluster == c]["Distance_to_Centroid"] <= iv.loc[c, "transfer_centroid_dist"]).mean() for c in iv.index]
    iv.to_csv(f"{OUT}/I_iv_cluster_availability.csv")
    # (ii) replay of the greedy 100 km rule
    ll = ca.set_index("gauge_id")[["latitude", "longitude"]]
    rows, chosen_all = [], []
    for c, n_sel in n_rep.items():
        cand = bd[bd.Cluster == c].sort_values("Distance_to_Centroid")
        chosen, rejected = [], 0
        for g in cand.gauge_id:
            if len(chosen) >= n_sel:
                break
            ok = all(_hav(*ll.loc[g], *ll.loc[h]) >= 100 for h in chosen)
            if ok:
                chosen.append(g)
            else:
                rejected += 1
        chosen_all += chosen
        rows.append(dict(cluster=c, wanted=int(n_sel), got=len(chosen), candidates_rejected_by_100km=rejected,
                         closest_to_centroid_accepted=bool(chosen and chosen[0] == cand.gauge_id.iloc[0])))
    r = pd.DataFrame(rows)
    r["replay_matches_saved_selection"] = set(chosen_all) == set(rep.gauge_id)
    r.to_csv(f"{OUT}/I_ii_geodesic_rejections.csv", index=False)
    # (i) number of components
    fl = pd.read_csv(f"{SEL}/05_VIF/Final_Feature_List.csv")
    col = "Feature" if "Feature" in fl.columns else fl.columns[0]
    feats = list(fl[col])
    A = pd.read_csv(ATTR_CSV).set_index("gauge_id").loc[ca.gauge_id, feats]
    Z = StandardScaler().fit_transform(A.values)
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]
    rng = np.random.default_rng(SEED)
    pa = np.percentile([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(Z.shape), rowvar=False)))[::-1]
                        for _ in range(500)], 95, axis=0)
    p = len(ev); bs = np.array([sum(1 / np.arange(k, p + 1)) / p for k in range(1, p + 1)]) * p
    tab = pd.DataFrame({"PC": np.arange(1, p + 1), "eigenvalue": ev, "cum_var_pct": 100 * np.cumsum(ev) / p,
                        "parallel_95pct": pa, "broken_stick": bs})
    tab.to_csv(f"{OUT}/I_i_pca_components.csv", index=False)
    print(f"Kaiser (eig>1): {(ev > 1).sum()} | parallel analysis: {(ev > pa).sum()} | "
          f"broken-stick: {(ev > bs).sum()} | >=90% variance: {int(np.argmax(np.cumsum(ev)/p >= .9)) + 1}")
    plt.figure(figsize=(6, 4)); plt.plot(tab.PC, ev, "o-", label="eigenvalue"); plt.plot(tab.PC, pa, "--", label="parallel (95%)")
    plt.axhline(1, color="k", lw=.5); plt.axvline(11, color="r", lw=.5); plt.xlabel("PC"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/I_i_scree.png", dpi=300); plt.close()
    return iv, r, tab


# ======================================================================
# J  R2-12  KS results as descriptive: effect sizes, coverage, comparison with
#    random subsets, permutation test that mimics the selection procedure
# ======================================================================
def sec_J_representativeness(SEL=SEL_DIR, R=1000):
    F = f"{SEL}/09_Final_Clustering"
    ca = pd.read_csv(f"{F}/Basin_Cluster_Assignment.csv")
    rep = pd.read_csv(_first_existing(f"{SEL}/11_Final_Selected_Basins/Representative_40_Basins.csv", f"{SEL}/09_Final_Clustering/Representative_40_Basins.csv"))
    fl = pd.read_csv(f"{SEL}/05_VIF/Final_Feature_List.csv")
    feats = list(fl["Feature"] if "Feature" in fl.columns else fl.iloc[:, 0])
    A = pd.read_csv(ATTR_CSV).set_index("gauge_id").loc[ca.gauge_id, feats]
    sub = A.loc[rep.gauge_id]

    def stat(S):
        Dk = np.array([ks_2samp(S[f], A[f]).statistic for f in feats])
        cov = np.array([(S[f].max() - S[f].min()) / (A[f].max() - A[f].min()) for f in feats])
        return Dk, cov
    Dk, cov = stat(sub)
    per = pd.DataFrame({"descriptor": feats, "KS_D": Dk, "range_coverage": cov,
                        "KS_p_naive(not independent)": [ks_2samp(sub[f], A[f]).pvalue for f in feats]})
    per.to_csv(f"{OUT}/J1_ks_effect_sizes_coverage.csv", index=False)
    ll = ca.set_index("gauge_id")[["latitude", "longitude"]]; ids = list(ca.gauge_id)
    clus = ca.set_index("gauge_id")["Cluster"]; n_rep = rep.groupby("Cluster").size()
    rng = np.random.default_rng(SEED)
    nulls = {"random 40 (unconstrained)": [], "cluster-stratified + 100 km rule": []}
    for _ in range(R):
        s = rng.choice(ids, 40, replace=False)
        d_, c_ = stat(A.loc[s]); nulls["random 40 (unconstrained)"].append((d_.mean(), c_.mean()))
        s = []
        for c, n in n_rep.items():
            order = list(rng.permutation(list(clus[clus == c].index))); ch = []
            for g in order:
                if len(ch) >= n:
                    break
                if all(_hav(*ll.loc[g], *ll.loc[h]) >= 100 for h in ch):
                    ch.append(g)
            s += ch
        d_, c_ = stat(A.loc[s]); nulls["cluster-stratified + 100 km rule"].append((d_.mean(), c_.mean()))
    rows = []
    for k, v in nulls.items():
        v = np.array(v)
        rows.append(dict(null=k, observed_mean_D=Dk.mean(), null_mean_D=v[:, 0].mean(),
                         p_D_as_good_as_selected=(1 + (v[:, 0] <= Dk.mean()).sum()) / (R + 1),
                         observed_mean_range_coverage=cov.mean(), null_mean_coverage=v[:, 1].mean(),
                         p_coverage_as_good_as_selected=(1 + (v[:, 1] >= cov.mean()).sum()) / (R + 1)))
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/J2_random_subset_comparison.csv", index=False)
    return per, r


# ======================================================================
# K  R2-Minor 2 / 10  final class-weight settings, software versions, seeds
# ======================================================================
def sec_K_reproducibility(D=None):
    info = {"python": platform.python_version()}
    for m in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "catboost", "optuna", "shap", "geopy"):
        try:
            info[m] = __import__(m).__version__
        except Exception:
            info[m] = "n/a"
    info["seeds"] = dict(global_numpy=SEED, bootstrap=SEED, kmeans="random_state=42 (catchment.py)",
                         optuna_sampler="default TPE sampler, unseeded (script 02)", models="random_state/random_seed=42")
    if D is not None:
        xp, cp = D["_models"]["xgb"].get_params(), D["_models"]["cat"].get_params()
        info["optimized_XGBoost_class_weight"] = {k: xp.get(k) for k in ("scale_pos_weight",)}
        info["optimized_CatBoost_class_weight"] = {k: cp.get(k) for k in ("auto_class_weights", "class_weights", "scale_pos_weight")}
        info["note_class_weights"] = ("None = no class weighting: in 02_model_training.py the Optuna-optimised models are "
                                      "refitted without scale_pos_weight / auto_class_weights (only the baselines use them).")
    json.dump(info, open(f"{OUT}/K_reproducibility.json", "w"), indent=2, default=str)
    print(json.dumps(info, indent=2, default=str))
    return info


# ======================================================================
# L  data behind Figures 4, 5 and 9 (so that 09_make_figures.py needs only CSV files)
#    reliability curves with hierarchical-bootstrap bands, per-gauge reliability, F1 vs threshold
# ======================================================================
def sec_L_figure_data(D, B=1000):
    bins10 = np.linspace(0, 1, 11); edges = np.array([0, .05, .1, .2, .4, .7, 1.0])
    def curve(df, blocks, col, bins):
        y = df["Flood_Event"].values; p = df[col].values
        ix = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
        n_ = np.array([(ix == b).sum() for b in range(len(bins) - 1)])
        mp, of = _rel_curve(y, p, bins)
        rng = np.random.default_rng(SEED); cur = []
        for _ in range(B):
            i = hier_indices(blocks, rng); cur.append(_rel_curve(y[i], p[i], bins)[1])
        lo, hi = np.nanpercentile(np.array(cur), [2.5, 97.5], axis=0)
        return pd.DataFrame(dict(bin_lo=bins[:-1], bin_hi=bins[1:], n=n_, mean_pred=mp, obs_freq=of, ci_lo=lo, ci_hi=hi))
    rows = []
    for scope in ("test", "transfer"):
        df, blocks = _blocks(D[scope])
        for m, col in MODELS.items():
            c = curve(df, blocks, col, bins10); c.insert(0, "model", m); c.insert(0, "scope", scope); rows.append(c)
    pd.concat(rows).to_csv(f"{OUT}/L1_reliability_pooled.csv", index=False)
    rows = []
    for g, d in D["transfer"].groupby("gauge_id"):
        if d["Flood_Event"].sum() < 10:
            continue
        y = d["Flood_Event"].values
        for m, col in MODELS.items():
            p = d[col].values; ix = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
            for b in range(len(edges) - 1):
                if (ix == b).sum() >= 10:
                    rows.append(dict(model=m, gauge=g, bin_lo=edges[b], bin_hi=edges[b + 1], n=int((ix == b).sum()),
                                     mean_pred=p[ix == b].mean(), obs_freq=y[ix == b].mean()))
    pd.DataFrame(rows).to_csv(f"{OUT}/L2_reliability_per_gauge.csv", index=False)
    yv = D["val"]["Flood_Event"].values; grid = np.arange(0.01, 0.99, 0.01)
    f1 = {m: [conf(yv, D["val"][c].values, t)["F1"] for t in grid] for m, c in MODELS.items()}
    pd.DataFrame(dict(threshold=grid, **{f"{m}_F1": v for m, v in f1.items()})).to_csv(f"{OUT}/L3_f1_vs_threshold.csv", index=False)
    print("figure data written: L1, L2, L3")


# ------------------------------------------------------------------ MAIN
if __name__ == "__main__":
    need_models = any(RUN[k] for k in "ABCDEFGHL")
    D = load_all() if need_models else None
    if RUN["A"]: sec_A_counts(D)
    if RUN["B"]: sec_B_extreme(D)
    if RUN["C"]: sec_C_per_catchment(D)
    if RUN["D"]: sec_D_block_bootstrap(D, scope="test")
    if RUN["E"]: sec_E_calibration(D)
    if RUN["F"]: sec_F_threshold_sensitivity(D)
    if RUN["G"]: sec_G_operating_curves(D)
    if RUN["H"] and RUN["C"]: sec_H_leave_one_gauge_out(D)
    if RUN["I"]: sec_I_selection()
    if RUN["J"]: sec_J_representativeness()
    if RUN["K"]: sec_K_reproducibility(D)
    if RUN["L"]: sec_L_figure_data(D)
    # ---- list what was written, zip it, and (in Colab) trigger the download
    import shutil
    files_written = sorted(os.listdir(OUT))
    print(f"\n{len(files_written)} files in {OUT}:")
    for f in files_written:
        print(f"  {os.path.getsize(os.path.join(OUT, f)):>10,d}  {f}")
    zp = shutil.make_archive(os.path.join(os.path.dirname(OUT), "revision_outputs"), "zip", OUT)
    print("zip:", zp, f"({os.path.getsize(zp):,d} bytes)")
    try:
        from google.colab import files
        files.download(zp)
    except Exception:
        pass
    print("done ->", OUT)