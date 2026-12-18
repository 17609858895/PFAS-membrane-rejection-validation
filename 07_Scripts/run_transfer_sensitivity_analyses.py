"""Sensitivity analyses of the cross-study transfer result.

Outputs go to ``04_Tables/TransferSensitivity`` (or ``$PFAS_OUTPUT_ROOT/04_Tables/TransferSensitivity``).

Sections
--------
summaries   Conditional-median (P50) and conditional-mean predictions of every covariate model, the two
            squared-error models, paired study bootstraps against the training-fold mean, and paired
            ranking contrasts between the AFT and the Tobit models.
holdout     Fixed 13-study holdout and harmonised designs scored with both prediction summaries.
limits      Semi-synthetic censoring with study-specific detection limits.
local       Study-offset calibration with k = 1-5 local measurements.
rounds      Boosting-length sensitivity of the validation designs.
grid        Study-grouped nested tuning over an extended, more strongly regularised grid.
preprints   Exclusion of the three studies available only as preprints.
descriptors Additional workbook descriptors that are not part of the 13-predictor set.
overlap     Repeated feature vectors under the two definitions of an identical vector.
within      Within-study OLS estimates, E-values and placebo/covariate/subset checks on complete-exposure rows.

Run ``python 07_Scripts/run_transfer_sensitivity_analyses.py`` from the repository root; ``--only`` selects
sections.  All seeds and hyperparameters are declared here or imported from the analysis modules.
XGBoost row subsampling depends on the thread count: fits use four threads, the extended grid one.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from numpy.polynomial.hermite import hermgauss
from scipy import optimize, stats
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

SCRIPT_PATH = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT_PATH.parent))
import aft_candidates_row_tuning as audit  # noqa: E402
import generate_pfas_paper_figures as core  # noqa: E402
import run_designs_tuning_diagnostics as base  # noqa: E402

OUT = base.OUTPUT_ROOT / "04_Tables" / "TransferSensitivity"
N_JOBS = base.N_JOBS
CONS = base.CONSERVATIVE
MEAN_REF = "Training-fold exact-row mean"


def save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(f"wrote {name} ({len(frame)} rows)", flush=True)


# --------------------------------------------------------------------------- prediction summaries
_HX, _HW = hermgauss(40)


def logistic_normal_mean(p50: np.ndarray, sigma) -> np.ndarray:
    """Mean of logistic(mu + sigma * eps); rounded so that exact ties in P50 stay ties."""
    mu = base.logit(np.clip(np.asarray(p50, float), 1e-9, 1 - 1e-9))
    s = np.broadcast_to(np.asarray(sigma, float), mu.shape)
    draws = mu[:, None] + math.sqrt(2) * s[:, None] * _HX[None, :]
    return np.round((1 / (1 + np.exp(-np.clip(draws, -40, 40)))) @ _HW / math.sqrt(math.pi), 10)


def mean_lookup(sigma, lo=-16.0, hi=18.0, n=34001):
    """Tabulated logistic-normal mean as a function of the logit-scale location, for repeated evaluation."""
    grid = np.linspace(lo, hi, n)
    table = (1 / (1 + np.exp(-(grid[:, None] + math.sqrt(2) * sigma * _HX[None, :])))) @ _HW / math.sqrt(math.pi)
    return lambda m: np.interp(m, grid, table)


def tobit(df, cols, train, test, log_cols=None, ridge=1e-3):
    """Same estimator as ``base.tobit_fit_predict``; also returns the fitted scale."""
    log_cols = log_cols or set()
    xf = df[cols].astype(float).copy()
    for col in log_cols:
        xf[col] = np.log(xf[col].clip(lower=1e-9))
    imp = SimpleImputer(strategy="median").fit(xf.iloc[train])
    sc = StandardScaler().fit(imp.transform(xf.iloc[train]))
    design = lambda idx: np.column_stack([np.ones(len(idx)), sc.transform(imp.transform(xf.iloc[idx]))])
    xtr, xte = design(train), design(test)
    yv = df["logit_R"].to_numpy(float)[train]
    cens = df["is_censored"].to_numpy(bool)[train]

    def nll(theta):
        beta, log_s = theta[:-1], theta[-1]
        z = (yv - xtr @ beta) / math.exp(log_s)
        return -np.where(cens, stats.norm.logsf(z), stats.norm.logpdf(z) - log_s).sum() + ridge * np.sum(beta[1:] ** 2)

    beta0 = np.linalg.lstsq(xtr, yv, rcond=None)[0]
    theta0 = np.concatenate([beta0, [math.log(np.std(yv - xtr @ beta0) + 1e-3)]])
    res = optimize.minimize(nll, theta0, method="L-BFGS-B")
    return core.logistic(xte @ res.x[:-1]), math.exp(res.x[-1])


def concordance_blocks(df, pred):
    """Study-by-study counts of comparable and concordant pairs (diagonal: within-study pairs)."""
    y = df["Rejection"].to_numpy(float)
    c = df["is_censored"].to_numpy(bool)
    g = df["ref_id"].astype(str).to_numpy()
    labels = np.array(sorted(np.unique(g)))
    z = (g[:, None] == labels[None, :]).astype(float)
    dy = y[:, None] - y[None, :]
    comp = ((~c[:, None]) & (~c[None, :]) & (np.abs(dy) > 1e-12)) | (c[:, None] & ~c[None, :] & (dy > 0)) | (~c[:, None] & c[None, :] & (dy < 0))
    dp = np.sign(pred[:, None] - pred[None, :])
    conc = comp * ((np.sign(dy) == dp) + 0.5 * (dp == 0))
    return labels, z.T @ comp @ z / 2, z.T @ conc @ z / 2


def bootstrap_counts(n_studies, draws=5000, seed=20260831 + 40000):
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, n_studies, size=(draws, n_studies))
    return np.apply_along_axis(lambda row: np.bincount(row, minlength=n_studies), 1, samples).astype(float)


def paired(df, preds, reference, names=None):
    """Observed differences with 2.5-97.5% paired study-bootstrap percentiles (draws of Table S10)."""
    y = df["Rejection"].to_numpy(float)
    exact = ~df["is_censored"].to_numpy(bool)
    g = df["ref_id"].astype(str).to_numpy()
    labels = np.array(sorted(np.unique(g)))
    counts = bootstrap_counts(len(labels))
    gno = np.searchsorted(labels, g)

    def per_study(v):
        return np.bincount(gno[exact], weights=v[exact], minlength=len(labels))

    n, sy, syy = per_study(np.ones(len(y))), per_study(y), per_study(y * y)

    def scores(p, w):
        sse, sae = w @ per_study((p - y) ** 2), w @ per_study(np.abs(p - y))
        nn = w @ n
        sst = w @ syy - (w @ sy) ** 2 / nn
        _, comp, conc = concordance_blocks(df, p)
        d_comp, d_conc = np.diag(comp), np.diag(conc)
        ok = d_comp > 0
        cw = np.where(ok, d_conc / np.where(ok, d_comp, 1), 0)
        within = (w[:, ok] @ cw[ok]) / w[:, ok].sum(1)
        pooled = np.einsum("bi,ij,bj->b", w, conc, w) / np.einsum("bi,ij,bj->b", w, comp, w)
        return {"R2": 1 - sse / sst, "RMSE (pp)": 100 * np.sqrt(sse / nn), "MAE (pp)": 100 * sae / nn,
                "Within-study C": within, "Pooled C": pooled}

    one = np.ones((1, len(labels)))
    ref_b, ref_o = scores(preds[reference], counts), scores(preds[reference], one)
    rows = []
    for name in names or [k for k in preds if k != reference]:
        cur_b, cur_o = scores(preds[name], counts), scores(preds[name], one)
        for metric in cur_b:
            d = cur_b[metric] - ref_b[metric]
            lo, mid, hi = np.quantile(d, [0.025, 0.5, 0.975])
            better = d < 0 if metric in ("RMSE (pp)", "MAE (pp)") else d > 0
            rows.append({"dataset": df.attrs["label"], "predictor": name, "reference": reference, "metric": metric,
                         "observed_difference": float(cur_o[metric][0] - ref_o[metric][0]), "q025": lo, "median": mid, "q975": hi,
                         "fraction_draws_better": float(better.mean()), "draws": len(counts)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- summaries
def _nested_fold(df, x, fold, tr, te):
    return base._outer_fold(df, x, "10-fold study-blocked", "grouped", fold, tr, te)


def section_summaries(sets):
    metric_rows, boots, ranking, row_out = [], [], [], []
    for label in ["P2424", "U2487"]:
        df = sets[label].copy()
        df["is_RO"] = df["mem_class"].astype(str).str.upper().eq("RO").astype(float)
        df.attrs["label"] = label
        low = 0.5 if label == "P2424" else 0.0
        x = core.feature_matrix(df)
        y = df["Rejection"].to_numpy(float)
        c = df["is_censored"].to_numpy(bool)
        groups = df["ref_id"].astype(str).to_numpy()
        ly = df["logit_R"].to_numpy(float)
        folds = list(GroupKFold(10).split(x, y, groups))
        cfg = {**CONS, "rounds": 145}
        size = {"volume_Å3", "pwp_LMH/bar"}
        tob = {"Linear Tobit, 13 features": (core.FEATURES, set()),
               "Size-exclusion Tobit (log volume + log permeance)": (["volume_Å3", "pwp_LMH/bar"], size),
               "Size-exclusion Tobit + RO indicator": (["volume_Å3", "pwp_LMH/bar", "is_RO"], size)}
        aft = {"13-feature censor-aware AFT": x,
               "2-feature AFT (PFAS volume + water permeance)": df[["volume_Å3", "pwp_LMH/bar"]].to_numpy(float),
               "Empirical AFT (logP + PFAS volume)": df[["logP", "volume_Å3"]].to_numpy(float)}
        med, mean, const, sig_rows = {}, {}, {}, []
        blank = lambda: np.full(len(df), np.nan)
        for d in (med, mean):
            for k in [*aft, *tob]:
                d[k] = blank()
        mean_recal = blank()
        for k in ["Squared error, censored rows excluded", "Squared error, bounds treated as exact",
                  "Membrane-specific training mean (shrunk)", "PFAS-specific training mean (shrunk)",
                  "Training-fold exact-row median", MEAN_REF]:
            const[k] = blank()
        for fold, (tr, te) in enumerate(folds, 1):
            for k, m in aft.items():
                med[k][te] = base.fit_predict_aft(df, m, tr, te, cfg, 700 + fold)
                mean[k][te] = logistic_normal_mean(med[k][te], cfg["scale"])
            inner = np.full(len(tr), np.nan)
            for j, (a, b) in enumerate(GroupKFold(3).split(x[tr], groups=groups[tr]), 1):
                inner[b] = base.fit_predict_aft(df, x, tr[a], tr[b], cfg, 8000 + 10 * fold + j, margin=True)
            res, rc = ly[tr] - inner, c[tr]
            nll = lambda s: -np.sum(np.where(rc, stats.norm.logsf(res / math.exp(s)), stats.norm.logpdf(res / math.exp(s)) - s))
            s_hat = math.exp(optimize.minimize_scalar(nll, bounds=(-4, 3), method="bounded").x)
            mean_recal[te] = logistic_normal_mean(med["13-feature censor-aware AFT"][te], s_hat)
            rec = {"dataset": label, "fold": fold, "aft_fixed_sigma": cfg["scale"], "aft_recalibrated_sigma": s_hat}
            for k, (cols, lc) in tob.items():
                med[k][te], s = tobit(df, cols, tr, te, lc)
                mean[k][te] = logistic_normal_mean(med[k][te], s)
                rec[f"sigma {k}"] = s
            sig_rows.append(rec)
            ex = tr[~c[tr]]
            const["Squared error, censored rows excluded"][te] = np.clip(core.fit_naive(x[ex], y[ex], 700 + fold, 145).predict(x[te]), low, 1)
            const["Squared error, bounds treated as exact"][te] = np.clip(core.fit_naive(x[tr], y[tr], 700 + fold, 145).predict(x[te]), low, 1)
            const["Membrane-specific training mean (shrunk)"][te] = base.shrunk_group_mean(df, "mem", tr, te)
            const["PFAS-specific training mean (shrunk)"][te] = base.shrunk_group_mean(df, "PFAS", tr, te)
            const["Training-fold exact-row median"][te] = np.median(y[ex])
            const[MEAN_REF][te] = y[ex].mean()
        if label == "P2424":
            k = "13-feature AFT, grouped-nested selection"
            med[k], mean[k] = blank(), blank()
            with parallel_config(backend="loky", inner_max_num_threads=4):  # thread count affects row subsampling
                res_n = Parallel(n_jobs=N_JOBS)(delayed(_nested_fold)(df, x, f, tr, te) for f, (tr, te) in enumerate(folds, 1))
            for _, _, _, te, pred, best, _ in res_n:
                med[k][te] = pred
                mean[k][te] = logistic_normal_mean(pred, next(q["scale"] for q in audit.CANDIDATES if q["name"] == best))
        save(pd.DataFrame(sig_rows), f"sigma_by_fold_{label}.csv")
        preds = {f"{k} | P50": v for k, v in med.items()} | {f"{k} | mean": v for k, v in mean.items()}
        preds["13-feature censor-aware AFT | mean, recalibrated scale"] = mean_recal
        preds |= const
        for k, p in preds.items():
            metric_rows.append({"dataset": label, "predictor": k, **base.metrics(df, p)})
        boots.append(paired(df, preds, MEAN_REF))
        a = "13-feature censor-aware AFT | P50"
        for ref in ["Linear Tobit, 13 features | P50", "Size-exclusion Tobit (log volume + log permeance) | P50",
                    "Size-exclusion Tobit + RO indicator | P50"]:
            ranking.append(paired(df, preds, ref, [a]))
        row_out.append(pd.DataFrame({"dataset": label, "row_uid": df["row_uid"], "study": groups, "is_censored": c, "rejection": y, **preds}))
        print(f"summaries {label} done", flush=True)
    save(pd.DataFrame(metric_rows), "prediction_summary_metrics.csv")
    save(pd.concat(boots), "paired_bootstrap_vs_training_mean.csv")
    save(pd.concat(ranking), "paired_ranking_aft_vs_tobit.csv")
    for f in row_out:
        save(f, f"row_level_predictions_{f['dataset'].iat[0]}.csv")


# --------------------------------------------------------------------------- holdout and harmonised designs, both summaries
def section_holdout(sets):
    rows = []
    df = sets["P2424"]
    x = core.feature_matrix(df)
    groups = df["ref_id"].fillna("<NA>").astype(str).to_numpy()
    dev, unseen = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=audit.SEED).split(x, groups=groups))
    ftr, fte = train_test_split(dev, test_size=0.15, random_state=audit.SEED + 20, shuffle=True)
    for name in ["d6_c1", "conservative"]:
        cfg = next(q for q in audit.CANDIDATES if q["name"] == name)
        for test_name, te in [("Familiar rows", fte), ("Untouched studies", unseen)]:
            p = base.fit_predict_aft(df, x, ftr, te, cfg, audit.SEED + 900)
            for summary, q in [("P50", p), ("mean", logistic_normal_mean(p, cfg["scale"]))]:
                rows.append({"dataset": "P2424", "design": f"Fixed holdout: {test_name}", "model": name, "summary": summary,
                             **base.metrics(df, q, te)})
            ex = ftr[~df["is_censored"].to_numpy(bool)[ftr]]
            m = np.full(len(te), df["Rejection"].to_numpy(float)[ex].mean())
            rows.append({"dataset": "P2424", "design": f"Fixed holdout: {test_name}", "model": "Fitting-row mean", "summary": "constant",
                         **base.metrics(df, m, te)})
    cfg = {**CONS, "rounds": 130}
    for label in ["P2424", "U2487", "A2353"]:
        df = sets[label]
        x = core.feature_matrix(df)
        y = df["Rejection"].to_numpy(float)
        c = df["is_censored"].to_numpy(bool)
        groups = df["ref_id"].fillna("<NA>").astype(str).to_numpy()
        designs = {"10-fold row-random": list(KFold(10, shuffle=True, random_state=base.SEED).split(x)),
                   "10-fold study-blocked": list(GroupKFold(10).split(x, y, groups))}
        if label != "A2353":
            designs["10-fold cluster-stratified"] = list(StratifiedKFold(10, shuffle=True, random_state=base.SEED).split(x, base.kmeans_clusters(x)))
            for name, col in [("Leave-one-study-out", "ref_id"), ("Leave-one-membrane-out", "mem"), ("Leave-one-PFAS-out", "PFAS")]:
                g = df[col].fillna("<NA>").astype(str).to_numpy()
                designs[name] = [(np.flatnonzero(g != v), np.flatnonzero(g == v)) for v in pd.unique(g)]
            yr = df["ref_year"].to_numpy(float)
            designs["Publication-year holdout"] = [(np.flatnonzero(yr <= 2023), np.flatnonzero(yr > 2023))]
        for name, splits in designs.items():
            p = np.full(len(df), np.nan)
            b = np.full(len(df), np.nan)
            for k, (tr, te) in enumerate(splits, 1):
                p[te] = base.fit_predict_aft(df, x, tr, te, cfg, base.SEED + 1000 + k)
                b[te] = y[tr[~c[tr]]].mean()
            t = np.flatnonzero(np.isfinite(p))
            for summary, q in [("P50", p), ("mean", logistic_normal_mean(p, cfg["scale"])), ("training-fold mean", b)]:
                rows.append({"dataset": label, "design": name, "model": "conservative, 130 rounds", "summary": summary, **base.metrics(df, q[t], t)})
    save(pd.DataFrame(rows), "designs_by_prediction_summary.csv")


# --------------------------------------------------------------------------- study-specific detection limits
def _censored_copy(exact_df, bound, cens):
    sim = exact_df.copy()
    sim["Rejection"] = np.where(cens, bound, exact_df["Rejection"])
    sim["is_censored"] = cens
    r = sim["Rejection"].clip(0.500001, 0.999999)
    sim["odds_R"] = r / (1 - r)
    sim["logit_R"] = np.log(r / (1 - r))
    return sim


def section_limits(sets):
    full = sets["P2424"]
    cens_real = full.loc[full["is_censored"]]
    implied = cens_real["pfas_feed_conc_µg/L"] * (1 - cens_real["Rejection"])
    study_limit = implied.groupby(cens_real["ref_id"]).median()
    d = full.loc[~full["is_censored"]].reset_index(drop=True)
    true_r, feed = d["Rejection"].to_numpy(float), d["pfas_feed_conc_µg/L"].to_numpy(float)
    groups = d["ref_id"].astype(str).to_numpy()
    x = core.feature_matrix(d)
    lim = d["ref_id"].map(study_limit).to_numpy(float)  # NaN where the study reports no censored value
    rows, tabs, by_bound = [], [], []

    def scale_for(target, base_limit):
        lo, hi = 1e-9, 1e9
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            b = 1 - mid * base_limit / feed
            if np.mean(np.isfinite(b) & (true_r > b)) > target:
                hi = mid
            else:
                lo = mid
        return math.sqrt(lo * hi)

    for scenario, base_limit in [("Common limit", np.ones(len(d))), ("Study-specific limits", lim)]:
        for target in (0.05, 0.127):
            k = scale_for(target, base_limit)
            bound = np.clip(1 - k * base_limit / feed, 0.5, 0.9999)
            cens = np.isfinite(bound) & (true_r > bound)
            sim = _censored_copy(d, np.where(np.isfinite(bound), bound, 0.5), cens)
            reported = sim["Rejection"].to_numpy(float)
            preds = {m: np.full(len(d), np.nan) for m in ["AFT P50", "AFT mean", "Bounds treated as exact", "Censored rows excluded"]}
            for fold, (tr, te) in enumerate(GroupKFold(10).split(x, true_r, groups), 1):
                cfg = {**CONS, "rounds": 145}
                preds["AFT P50"][te] = base.fit_predict_aft(sim, x, tr, te, cfg, 700 + fold)
                preds["AFT mean"][te] = logistic_normal_mean(preds["AFT P50"][te], cfg["scale"])
                preds["Bounds treated as exact"][te] = np.clip(core.fit_naive(x[tr], reported[tr], 700 + fold, 145).predict(x[te]), 0.5, 1)
                keep = tr[~cens[tr]]
                preds["Censored rows excluded"][te] = np.clip(core.fit_naive(x[keep], reported[keep], 700 + fold, 145).predict(x[te]), 0.5, 1)
            share = pd.Series(groups[cens]).value_counts()
            for m, p in preds.items():
                e = p - true_r
                rows.append({"scenario": scenario, "target_share": target, "limit_factor": k, "n_censored": int(cens.sum()),
                             "censored_studies": len(share), "top3_studies": "; ".join(share.index[:3]),
                             "top3_share": float(share.iloc[:3].sum() / share.sum()),
                             "median_bound": float(np.median(bound[cens])), "median_true_censored": float(np.median(true_r[cens])), "method": m,
                             "bias_censored_pp": 100 * e[cens].mean(), "rmse_censored_pp": 100 * math.sqrt(np.mean(e[cens] ** 2)),
                             "rmse_uncensored_pp": 100 * math.sqrt(np.mean(e[~cens] ** 2)), "rmse_all_pp": 100 * math.sqrt(np.mean(e ** 2)),
                             "bias_all_pp": 100 * e.mean(),
                             "rmse_bounds_as_observed_pp": 100 * math.sqrt(np.mean((p - reported) ** 2)),
                             "bound_violation": float(np.mean(p[cens] < reported[cens]))})
            tabs.append(share.rename("censored_rows").rename_axis("study").reset_index().assign(
                scenario=scenario, target_share=target, exact_rows=lambda t: t["study"].map(pd.Series(groups).value_counts())))
            by_bound.append(pd.DataFrame({"source": f"{scenario}, {100 * target:.1f}%", "bound": reported[cens], "p50": preds["AFT P50"][cens]}))
    save(pd.DataFrame(rows), "study_specific_limit_simulation.csv")
    save(pd.concat(tabs), "study_specific_limit_censored_rows_by_study.csv")
    save(study_limit.rename("median_implied_limit_ug_per_L").rename_axis("study").reset_index().assign(
        censored_rows=lambda t: t["study"].map(cens_real["ref_id"].value_counts())), "study_implied_detection_limits.csv")
    # Real censored rows: how P50 compares with the reported bound as a function of the bound itself.
    oof = pd.read_csv(OUT / "row_level_predictions_P2424.csv")
    real = oof.loc[oof["is_censored"]]
    by_bound.insert(0, pd.DataFrame({"source": "Real data", "bound": real["rejection"], "p50": real["13-feature censor-aware AFT | P50"]}))
    b = pd.concat(by_bound)
    b["band"] = pd.cut(b["bound"], [0.49, 0.90, 0.95, 0.97, 0.99, 1.0], labels=["<=0.90", "0.90-0.95", "0.95-0.97", "0.97-0.99", ">0.99"])
    b["violation"] = b["p50"] < b["bound"]
    t = b.groupby(["source", "band"], observed=False).agg(rows=("bound", "size"), violation=("violation", "mean"), median_p50=("p50", "median")).reset_index()
    allr = b.groupby("source").agg(rows=("bound", "size"), violation=("violation", "mean"), median_p50=("p50", "median")).reset_index().assign(band="all")
    allr = allr.merge(b.groupby("source")["bound"].median().rename("median_bound").reset_index())
    save(pd.concat([t, allr]), "bound_violation_by_bound_level.csv")
    s = real.assign(v=real["13-feature censor-aware AFT | P50"] < real["rejection"]).groupby("study").agg(
        rows=("v", "size"), violation=("v", "mean"), median_bound=("rejection", "median"), median_p50=("13-feature censor-aware AFT | P50", "median"))
    save(s.sort_values("rows", ascending=False).reset_index(), "real_bound_violation_by_study.csv")


# --------------------------------------------------------------------------- local calibration
def section_local(sets, repeats=500, kmax=5, min_rows=10):
    oof = pd.read_csv(OUT / "row_level_predictions_P2424.csv")
    e = oof.loc[~oof["is_censored"]].reset_index(drop=True)
    y = e["rejection"].to_numpy(float)
    ly = base.logit(y)
    f = base.logit(e["13-feature censor-aware AFT | P50"].to_numpy(float))
    const = e[MEAN_REF].to_numpy(float)
    g = e["study"].astype(str).to_numpy()
    size = pd.Series(g).value_counts()
    studies = np.array(sorted(size.index[size >= min_rows]))
    rng = np.random.default_rng(20261219)
    r = ly - f
    lnm = mean_lookup(CONS["scale"])

    def components(mask):
        """Between- and within-study residual variances from the other studies (method of moments)."""
        t = pd.DataFrame({"g": g[mask], "r": r[mask]}).groupby("g")["r"].agg(["mean", "var", "size"])
        t = t.loc[t["size"] >= 2]
        sw = float(((t["size"] - 1) * t["var"]).sum() / (t["size"] - 1).sum())
        n0 = (t["size"].sum() - (t["size"] ** 2).sum() / t["size"].sum()) / (len(t) - 1)
        msb = float((t["size"] * (t["mean"] - np.average(t["mean"], weights=t["size"])) ** 2).sum() / (len(t) - 1))
        return max((msb - sw) / n0, 1e-6), sw

    per_study = []
    for s in studies:
        idx = np.flatnonzero(g == s)
        tau2, sw2 = components(g != s)
        ex_mean = const[idx][0]
        acc = {}
        for _ in range(repeats):
            perm = rng.permutation(idx)
            cal, te = perm[:kmax], perm[kmax:]
            for k in range(0, kmax + 1):
                if k:
                    off = r[cal[:k]].mean()
                    w = k * tau2 / (k * tau2 + sw2)
                    local = y[cal[:k]].mean()
                else:
                    off = w = 0.0
                    local = ex_mean
                methods = {"AFT P50 + study offset": core.logistic(f[te] + off),
                           "AFT mean + shrunken study offset": lnm(f[te] + w * off),
                           "AFT mean + study offset": lnm(f[te] + off),
                           "AFT P50 + shrunken study offset": core.logistic(f[te] + w * off),
                           "Mean of the k local measurements": np.full(len(te), local),
                           "Training mean + shrunken local mean": np.full(len(te), ex_mean + (k / (k + 5.0)) * (local - ex_mean))}
                for m, p in methods.items():
                    a = acc.setdefault((m, k), [0.0, 0.0, 0])
                    a[0] += float(np.sum((p - y[te]) ** 2)); a[1] += float(np.sum(np.abs(p - y[te]))); a[2] += len(te)
        for (m, k), (sse, sae, n) in acc.items():
            per_study.append({"study": s, "exact_rows": len(idx), "method": m, "k": k, "mse": sse / n, "mae": sae / n, "test_rows": len(idx) - kmax,
                              "tau2": tau2, "sigma2_within": sw2})
    ps = pd.DataFrame(per_study)
    save(ps, "local_calibration_by_study.csv")
    counts = bootstrap_counts(len(studies), seed=20261219)
    rows = []
    n = ps.drop_duplicates("study").set_index("study").loc[studies, "test_rows"].to_numpy(float)
    ref = ps[(ps.method == "AFT P50 + study offset") & (ps.k == 0)].set_index("study").loc[studies]
    def rm(mse, w):
        return 100 * np.sqrt((w * n) @ mse / (w @ n))
    for (m, k), t in ps.groupby(["method", "k"], sort=False):
        mse = t.set_index("study").loc[studies, "mse"].to_numpy(float)
        mae = t.set_index("study").loc[studies, "mae"].to_numpy(float)
        b = rm(mse, counts); d = b - rm(ref["mse"].to_numpy(float), counts)
        rows.append({"method": m, "k": k, "studies": len(studies), "rmse_pp": float(rm(mse, np.ones(len(studies)))),
                     "rmse_q025": np.quantile(b, .025), "rmse_q975": np.quantile(b, .975),
                     "delta_vs_uncalibrated_p50": float(rm(mse, np.ones(len(studies))) - rm(ref["mse"].to_numpy(float), np.ones(len(studies)))),
                     "delta_q025": np.quantile(d, .025), "delta_q975": np.quantile(d, .975),
                     "mae_pp": float(100 * (n @ mae) / n.sum()),
                     "median_study_rmse_pp": float(100 * np.sqrt(np.median(mse))),
                     "studies_improved_vs_k0": int(np.sum(mse < ref["mse"].to_numpy(float)))})
    save(pd.DataFrame(rows), "local_calibration_summary.csv")
    # calibrated model against the local mean at the same k
    cmp_rows = []
    for k in range(1, kmax + 1):
        for m in ["AFT P50 + study offset", "AFT P50 + shrunken study offset", "AFT mean + shrunken study offset", "AFT mean + study offset"]:
            a = ps[(ps.method == m) & (ps.k == k)].set_index("study").loc[studies, "mse"].to_numpy(float)
            for refm in ["Mean of the k local measurements", "Training mean + shrunken local mean"]:
                q = ps[(ps.method == refm) & (ps.k == k)].set_index("study").loc[studies, "mse"].to_numpy(float)
                d = rm(a, counts) - rm(q, counts)
                one = np.ones(len(studies))
                cmp_rows.append({"k": k, "model": m, "reference": refm, "delta_rmse_pp": float(rm(a, one) - rm(q, one)),
                                 "q025": np.quantile(d, .025), "q975": np.quantile(d, .975)})
    save(pd.DataFrame(cmp_rows), "local_calibration_vs_local_mean.csv")


# --------------------------------------------------------------------------- boosting length
def _rounds_fit(df, x, tr, te, seed, lengths):
    import xgboost as xgb
    d = xgb.DMatrix(x[tr], missing=np.nan)
    lower = df["odds_R"].to_numpy(float)[tr]
    d.set_float_info("label_lower_bound", lower)
    d.set_float_info("label_upper_bound", np.where(df["is_censored"].to_numpy(bool)[tr], np.inf, lower))
    c = CONS
    model = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal",
                       "aft_loss_distribution_scale": c["scale"], "tree_method": "hist", "max_depth": c["depth"], "min_child_weight": c["child"],
                       "eta": c["eta"], "subsample": c["sub"], "colsample_bytree": c["col"], "lambda": c["lam"], "alpha": c["alpha"],
                       "seed": int(seed), "nthread": 4}, d, num_boost_round=max(lengths), verbose_eval=False)
    dt = xgb.DMatrix(x[te], missing=np.nan)
    out = []
    for n in lengths:
        o = np.clip(model.predict(dt, iteration_range=(0, n)), 1e-8, 1e8)
        out.append(o / (1 + o))
    return te, out


def section_rounds(sets):
    lengths = [50, 105, 115, 130, 145, 150, 180, 250]
    df = sets["P2424"]
    x = core.feature_matrix(df)
    y = df["Rejection"].to_numpy(float)
    groups = df["ref_id"].fillna("<NA>").astype(str).to_numpy()
    designs = {"10-fold row-random": list(KFold(10, shuffle=True, random_state=base.SEED).split(x)),
               "10-fold study-blocked": list(GroupKFold(10).split(x, y, groups))}
    for name, col in [("Leave-one-study-out", "ref_id"), ("Leave-one-membrane-out", "mem"), ("Leave-one-PFAS-out", "PFAS")]:
        g = df[col].fillna("<NA>").astype(str).to_numpy()
        designs[name] = [(np.flatnonzero(g != v), np.flatnonzero(g == v)) for v in pd.unique(g)]
    yr = df["ref_year"].to_numpy(float)
    designs["Publication-year holdout"] = [(np.flatnonzero(yr <= 2023), np.flatnonzero(yr > 2023))]
    rows = []
    for name, splits in designs.items():
        with parallel_config(backend="loky", inner_max_num_threads=4):
            res = Parallel(n_jobs=N_JOBS)(delayed(_rounds_fit)(df, x, tr, te, base.SEED + 1000 + k, lengths) for k, (tr, te) in enumerate(splits, 1))
        for i, n in enumerate(lengths):
            p = np.full(len(df), np.nan)
            for te, out in res:
                p[te] = out[i]
            t = np.flatnonzero(np.isfinite(p))
            for summary, q in [("P50", p), ("mean", logistic_normal_mean(p, CONS["scale"]))]:
                rows.append({"design": name, "rounds": n, "summary": summary, **base.metrics(df, q[t], t, ranking=False)})
    save(pd.DataFrame(rows), "boosting_length_sensitivity.csv")


# --------------------------------------------------------------------------- extended, more regularised grid
LENGTHS = [10, 20, 40, 60, 80, 100, 130, 180, 250]


def extended_grid():
    grid = []
    for depth in (1, 2, 3):
        for child in (14, 40):
            for lam, alpha in ((7.0, 0.15), (30.0, 1.0), (100.0, 5.0), (300.0, 15.0), (1000.0, 50.0)):
                for scale in (1.2, 2.0):
                    grid.append(dict(name=f"d{depth}_c{child}_l{lam:g}_a{alpha:g}_s{scale:g}", depth=depth, child=child, eta=0.045, lam=lam,
                                     alpha=alpha, sub=0.82, col=0.82, scale=scale))
    return grid


def _staged(df, x, tr, te, cfg, seed, lengths):
    import xgboost as xgb
    d = xgb.DMatrix(x[tr], missing=np.nan)
    lower = df["odds_R"].to_numpy(float)[tr]
    d.set_float_info("label_lower_bound", lower)
    d.set_float_info("label_upper_bound", np.where(df["is_censored"].to_numpy(bool)[tr], np.inf, lower))
    model = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal",
                       "aft_loss_distribution_scale": cfg["scale"], "tree_method": "hist", "max_depth": cfg["depth"],
                       "min_child_weight": cfg["child"], "eta": cfg["eta"], "subsample": cfg["sub"], "colsample_bytree": cfg["col"],
                       "lambda": cfg["lam"], "alpha": cfg["alpha"], "seed": int(seed), "nthread": 1}, d, num_boost_round=max(lengths), verbose_eval=False)
    dt = xgb.DMatrix(x[te], missing=np.nan)
    out = []
    for n in lengths:
        o = np.clip(model.predict(dt, iteration_range=(0, n)), 1e-8, 1e8)
        out.append(o / (1 + o))
    return out


def _grid_select(df, x, train, seed):
    """Mean inner exact-row logit R2 for each configuration and boosting length (three study-grouped folds)."""
    g = df["ref_id"].astype(str).to_numpy()
    y = df["Rejection"].to_numpy(float)
    ex = ~df["is_censored"].to_numpy(bool)
    inner = [(train[a], train[b]) for a, b in GroupKFold(3).split(x[train], groups=g[train])]
    score = {}
    for i, cfg in enumerate(extended_grid()):
        s = np.zeros((len(inner), len(LENGTHS)))
        for k, (tr, va) in enumerate(inner):
            e = va[ex[va]]
            pos = np.flatnonzero(ex[va])
            ly = base.logit(y[e])
            for j, p in enumerate(_staged(df, x, tr, va, cfg, seed + i * 11 + k + 1, LENGTHS)):
                s[k, j] = 1 - np.sum((ly - base.logit(p[pos])) ** 2) / np.sum((ly - ly.mean()) ** 2)
        for j, n in enumerate(LENGTHS):
            score[(cfg["name"], n)] = (float(s[:, j].mean()), float(s[:, j].std(ddof=1)))
    return score


def _grid_outer(df, x, design, fold, tr, te):
    seed = base.SEED + 9000 + 97 * fold
    score = _grid_select(df, x, tr, seed)
    twelve = {}
    for i, c12 in enumerate(audit.CANDIDATES):  # the original 12 stay in the search with their own lengths
        twelve[(c12["name"], c12["rounds"])] = (base._inner_score(df, x, tr, c12, "grouped", base.SEED + 5000 + 97 * fold + i * 11), np.nan)
    allscore = {**score, **twelve}
    best = max(allscore, key=lambda q: allscore[q][0])
    cfg = next(q for q in [*extended_grid(), *audit.CANDIDATES] if q["name"] == best[0])
    p = _staged(df, x, tr, te, cfg, seed + 999, [best[1]])[0]
    return design, fold, te, p, cfg["scale"], best, allscore[best][0]


def section_grid(sets):
    df = sets["P2424"]
    x = core.feature_matrix(df)
    y = df["Rejection"].to_numpy(float)
    groups = df["ref_id"].astype(str).to_numpy()
    outer = {"10-fold study-blocked": list(GroupKFold(10).split(x, y, groups)),
             "10-fold row-random": list(KFold(10, shuffle=True, random_state=base.SEED).split(x))}
    jobs = [(d, f, tr, te) for d, sp in outer.items() for f, (tr, te) in enumerate(sp, 1)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=min(16, os.cpu_count() // 2))(delayed(_grid_outer)(df, x, *j) for j in jobs)
    sel, rows = [], []
    for design in outer:
        p, q = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for d, f, te, pred, scale, best, sc in res:
            if d == design:
                p[te], q[te] = pred, logistic_normal_mean(pred, scale)
                sel.append({"outer_design": d, "fold": f, "selected": best[0], "rounds": best[1], "inner_logit_r2": sc})
        for summary, v in [("P50", p), ("mean", q)]:
            rows.append({"outer_design": design, "summary": summary, **base.metrics(df, v)})
        if design == "10-fold study-blocked":
            b = np.full(len(df), np.nan)
            c = df["is_censored"].to_numpy(bool)
            for tr, te in outer[design]:
                b[te] = y[tr[~c[tr]]].mean()
            df.attrs["label"] = "P2424"
            save(paired(df, {"extended grid | P50": p, "extended grid | mean": q, MEAN_REF: b}, MEAN_REF), "extended_grid_paired_bootstrap.csv")
    save(pd.DataFrame(sel), "extended_grid_selection_by_fold.csv")
    save(pd.DataFrame(rows), "extended_grid_summary.csv")
    # Same 1,679 fitting rows as Table S5.
    dev, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=audit.SEED).split(x, groups=groups))
    ftr, _ = train_test_split(dev, test_size=0.15, random_state=audit.SEED + 20, shuffle=True)
    sc = _grid_select(df, x, ftr, 20260831 + 1000)
    t = pd.DataFrame([{"configuration": k[0], "rounds": k[1], "mean_inner_logit_r2": v[0], "sd": v[1]} for k, v in sc.items()])
    save(t.sort_values("mean_inner_logit_r2", ascending=False), "extended_grid_fixed_fitting_rows.csv")


# --------------------------------------------------------------------------- preprints and additional descriptors
PREPRINTS = ["Bi et al, 2024", "Liu et al, 2023", "Wang et al, 2025 (2)"]


def _two_designs(df, x, tag, rounds=130):
    y = df["Rejection"].to_numpy(float)
    c = df["is_censored"].to_numpy(bool)
    groups = df["ref_id"].fillna("<NA>").astype(str).to_numpy()
    cfg = {**CONS, "rounds": rounds}
    rows = []
    for name, splits in {"10-fold row-random": list(KFold(10, shuffle=True, random_state=base.SEED).split(x)),
                         "10-fold study-blocked": list(GroupKFold(10).split(x, y, groups)),
                         "Leave-one-study-out": [(np.flatnonzero(groups != v), np.flatnonzero(groups == v)) for v in pd.unique(groups)]}.items():
        p, b = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for k, (tr, te) in enumerate(splits, 1):
            p[te] = base.fit_predict_aft(df, x, tr, te, cfg, base.SEED + 1000 + k)
            b[te] = y[tr[~c[tr]]].mean()
        for summary, q in [("P50", p), ("mean", logistic_normal_mean(p, cfg["scale"])), ("training-fold mean", b)]:
            r = 100 * (q - y)[~c]
            s = pd.DataFrame({"g": groups[~c], "r": r}).groupby("g")["r"].agg(["mean", "size"])
            icc = np.average((s["mean"] - np.average(s["mean"], weights=s["size"])) ** 2, weights=s["size"]) / np.var(r, ddof=1)
            rows.append({"analysis": tag, "rows": len(df), "design": name, "summary": summary, "residual_icc": float(icc), **base.metrics(df, q)})
    return rows


def section_preprints(sets):
    df = sets["P2424"]
    keep = df.loc[~df["ref_id"].isin(PREPRINTS)].reset_index(drop=True)
    assert df["ref_id"].isin(PREPRINTS).sum() == 134
    rows = _two_designs(df, core.feature_matrix(df), "All studies") + _two_designs(keep, core.feature_matrix(keep), "Three preprint studies excluded")
    save(pd.DataFrame(rows), "preprint_exclusion.csv")


def section_descriptors(sets):
    df = sets["P2424"]
    x13 = core.feature_matrix(df)
    add_num = ["zp_mV", "wca_º", "tmp_bar", "total_partial_charge", "tpsa_Å2", "polarizability_Å3", "logP"]
    cat = pd.get_dummies(df[["fn", "mem_class"]].astype(str), dtype=float)
    membrane = df[["zp_mV", "wca_º"]].to_numpy(float)
    sets_x = {"13 predictors": x13,
              "+ zeta potential and contact angle": np.column_stack([x13, membrane]),
              "+ all additional descriptors": np.column_stack([x13, df[add_num].to_numpy(float), cat.to_numpy(float)])}
    rows = []
    for tag, x in sets_x.items():
        rows += [{"n_features": x.shape[1], **r} for r in _two_designs(df, x, tag)]
    save(pd.DataFrame(rows), "additional_descriptor_sensitivity.csv")
    miss = pd.DataFrame([{"column": k, "missing_rows": int(df[k].isna().sum()), "missing_pct": 100 * df[k].isna().mean(), "distinct": df[k].nunique()}
                         for k in [*add_num, "fn", "mem_class"]])
    save(miss, "additional_descriptor_missingness.csv")
    lp = df.drop_duplicates("PFAS")[["PFAS", "logP"]].sort_values("PFAS")
    save(lp.assign(rows=lp["PFAS"].map(df["PFAS"].value_counts()), distinct_logP_values=lp["PFAS"].map(df.groupby("PFAS")["logP"].nunique())),
         "logP_by_pfas.csv")


# --------------------------------------------------------------------------- repeated feature vectors, two definitions
def section_overlap(sets):
    df = sets["P2424"]
    x = core.feature_matrix(df)
    key = lambda m: pd.DataFrame(m).round(10).astype(str).agg("|".join, axis=1).to_numpy()
    raw_key = key(x)
    clusters = base.kmeans_clusters(x)
    rows = []
    designs = {}
    for name, strat in [("Cluster-stratified 85:15 x12", clusters), ("Row-random 85:15 x12", None)]:
        designs[name] = [train_test_split(np.arange(len(df)), test_size=0.15, random_state=110 + r, stratify=strat) for r in range(12)]
    designs["10-fold cluster-stratified"] = list(StratifiedKFold(10, shuffle=True, random_state=base.SEED).split(x, clusters))
    designs["10-fold row-random"] = list(KFold(10, shuffle=True, random_state=base.SEED).split(x))
    for name, splits in designs.items():
        a, b = [], []
        for tr, te in splits:
            a.append(np.isin(raw_key[te], raw_key[tr]).mean())
            imp = SimpleImputer(strategy="median").fit(x[tr])
            ktr, kte = key(imp.transform(x[tr])), key(imp.transform(x[te]))
            b.append(np.isin(kte, ktr).mean())
        rows.append({"design": name, "missing_values_must_match_pct": 100 * np.mean(a), "after_training_fold_median_imputation_pct": 100 * np.mean(b)})
    save(pd.DataFrame(rows), "repeated_feature_vector_definitions.csv")


# --------------------------------------------------------------------------- within-study OLS sensitivity checks
def section_within(sets, repeats=180):
    """Unpenalised OLS counterpart of every panel of the within-study figure (complete exposure, exact outcomes)."""
    import run_partitions_threshold_bootstrap_intervals as major

    df = sets["P2424"]
    cov = ["pH", "pwp_LMH/bar", "volume_Å3", "dipole_debye", "pKa", "flux_LMH", "pfas_feed_conc_µg/L", "temp_ºC"]
    med = float(df.loc[~df["is_censored"], "logit_R"].median())
    to_pp = lambda b: 100 * float(core.logistic(med + b) - core.logistic(med))
    e_val = lambda d: (lambda rr: rr + math.sqrt(max(0.0, rr * (rr - 1))))(math.exp(0.91 * abs(d)))
    webb_rng = np.random.default_rng(major.SEED + 50000)  # generator of Table S12
    rng = np.random.default_rng(404)

    def ols(work, treatment, permute=False, extra=None):
        w = work.copy()
        w[cov] = w[cov].fillna(w[cov].median(numeric_only=True))
        cols = [treatment, *cov]
        if extra is not None:
            w["__extra"] = extra
            cols.append("__extra")
        if permute:
            w[treatment] = w.groupby("ref_id")[treatment].transform(lambda q: rng.permutation(q.to_numpy()))
        m = w[cols + ["logit_R"]] - w.groupby("ref_id")[cols + ["logit_R"]].transform("mean")
        x = StandardScaler().fit_transform(m[cols].to_numpy(float))
        return float(np.linalg.lstsq(x, m["logit_R"].to_numpy(float), rcond=None)[0][0])

    rows, checks = [], []
    for t, lab in [("mon_cat_mM", "Monovalent cations"), ("di_cat_mM", "Divalent cations"), ("doc_mg/L", "DOC")]:
        work = major.prepare_within_work(df, t, exact_only=True)
        r = major.fit_within_ols(work, t, webb_rng, webb=True)
        b = r["effect_logit_per_within_sd"]
        sd = float((work["logit_R"] - work.groupby("ref_id")["logit_R"].transform("mean")).std(ddof=1))
        near = 0.0 if r["webb_ci_low"] <= 0 <= r["webb_ci_high"] else min(abs(r["webb_ci_low"]), abs(r["webb_ci_high"]))
        assert abs(ols(work, t) - b) < 1e-9
        rows.append({"exposure": lab, "rows": r["rows"], "studies": r["clusters"], "effect_logit": b, "webb_low": r["webb_ci_low"], "webb_high": r["webb_ci_high"],
                     "effect_pp": to_pp(b), "webb_low_pp": to_pp(r["webb_ci_low"]), "webb_high_pp": to_pp(r["webb_ci_high"]),
                     "e_value": e_val(b / sd), "e_value_interval_limit": e_val(near / sd)})
        if t == "mon_cat_mM":
            st = work["ref_id"].unique()
            sims = {"Placebo exposure": [ols(work, t, permute=True) for _ in range(repeats)],
                    "Random covariate": [ols(work, t, extra=rng.normal(size=len(work))) for _ in range(repeats)],
                    "80% of studies": [ols(work[work["ref_id"].isin(rng.choice(st, size=int(np.ceil(0.8 * len(st))), replace=False))], t) for _ in range(repeats)]}
            checks.append({"check": "Primary OLS", "estimate": b, "low": r["webb_ci_low"], "high": r["webb_ci_high"], "repeats": 1})
            for k, v in sims.items():
                checks.append({"check": k, "estimate": float(np.median(v)), "low": np.quantile(v, .025), "high": np.quantile(v, .975), "repeats": repeats})
    save(pd.DataFrame(rows), "within_study_ols_estimates.csv")
    save(pd.DataFrame(checks), "within_study_ols_checks.csv")


SECTIONS = {"summaries": section_summaries, "holdout": section_holdout, "limits": section_limits, "local": section_local, "rounds": section_rounds,
            "grid": section_grid, "preprints": section_preprints, "descriptors": section_descriptors, "overlap": section_overlap, "within": section_within}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(SECTIONS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _, sets = base.load_datasets()
    for name, fn in SECTIONS.items():
        if args.only and name not in args.only:
            continue
        t = time.time()
        fn(sets)
        print(f"[{name}] {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
