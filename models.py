"""Estimators for the paper: two-way FE, Paris triple-difference / event study, MMQR, heterogeneity.

All functions take the prepared panel returned by prepare().
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import optimize, stats

CTRL = ["lngdppc", "gdpg", "infl", "credit", "trade", "rq"]  # time-varying macro controls
PARIS_YEAR = 2015  # signed December 2015; Post = 2016 onwards, 2015 is the reference year


def zs(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# --------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------
def prepare(raw: pd.DataFrame, y_start: int = 2011, y_end: int = 2022) -> pd.DataFrame:
    d = raw[(raw["year"] >= y_start) & (raw["year"] <= y_end)].copy()
    d["lnz"] = np.log(d["zscore"].where(d["zscore"] > 0))
    d["tr"] = np.log(d["co2_per_gdp"].where(d["co2_per_gdp"] > 0))
    d["lngdppc"] = np.log(d["gdppc"].where(d["gdppc"] > 0))
    d["rent_fossil"] = d[["rent_oil", "rent_gas", "rent_coal"]].sum(axis=1, min_count=1)
    # time-varying standardised variables (full-sample standardisation)
    d["tr_s"] = zs(d["tr"])
    d["dp_s"] = zs(d["dp"])
    d["tr_dp"] = d["tr_s"] * d["dp_s"]
    d["dp_s2"] = d["dp_s"] ** 2
    d["tr_dp2"] = d["tr_s"] * d["dp_s2"]
    d["fossil_s"] = zs(d["fossil_share"])
    d["rentf_s"] = zs(d["rent_fossil"])
    d["fossil_dp"] = d["fossil_s"] * d["dp_s"]
    d["rentf_dp"] = d["rentf_s"] * d["dp_s"]

    # pre-determined (baseline) exposures: 2011-2014 averages; digital payments = Findex 2014 wave
    pre = d[(d["year"] >= 2011) & (d["year"] <= 2014)]
    base = pre.groupby("iso3").agg(tr_b=("tr", "mean"), lngdppc_b=("lngdppc", "mean"),
                                    credit_b=("credit", "mean"), rq_b=("rq", "mean"),
                                    infl_b=("infl", "mean"), fossil_b=("fossil_share", "mean"),
                                    rentf_b=("rent_fossil", "mean"))
    base["dp_b"] = d[d["year"] == 2014].set_index("iso3")["dp"]
    for c in base.columns:
        base[c + "_s"] = zs(base[c])
    d = d.merge(base, left_on="iso3", right_index=True, how="left")
    d["post"] = (d["year"] > PARIS_YEAR).astype(int)
    d["post_tr"] = d["post"] * d["tr_b_s"]
    d["post_dp"] = d["post"] * d["dp_b_s"]
    d["post_trdp"] = d["post"] * d["tr_b_s"] * d["dp_b_s"]
    for c in ["lngdppc_b_s", "credit_b_s", "rq_b_s", "infl_b_s"]:
        d["post_" + c] = d["post"] * d[c]
    d["post_fossil"] = d["post"] * d["fossil_b_s"]
    d["post_rentf"] = d["post"] * d["rentf_b_s"]
    cb = d.drop_duplicates("iso3")
    d["tr_hi"] = np.where(d["tr_b"].isna(), np.nan, (d["tr_b"] >= cb["tr_b"].median()).astype(float))
    d["post_hi"] = d["post"] * d["tr_hi"]  # binary exposure: above-median baseline carbon intensity
    d["dp_hi"] = np.where(d["dp_b"].isna(), np.nan, (d["dp_b"] >= cb["dp_b"].median()).astype(float))
    d["post_tr_rq"] = d["post_tr"] * d["rq_b_s"]
    # sample splits (baseline)
    d["hi_income"] = d["income"].eq("HIC")
    d["rq_hi"] = d["rq_b"] >= d.drop_duplicates("iso3")["rq_b"].median()
    d["credit_hi"] = d["credit_b"] >= d.drop_duplicates("iso3")["credit_b"].median()
    return d


# --------------------------------------------------------------------------------------
# Two-way fixed effects
# --------------------------------------------------------------------------------------
def fe(d: pd.DataFrame, y: str, xs: list[str], dk: bool = False):
    sub = d.dropna(subset=[y] + xs).set_index(["iso3", "year"])
    mod = PanelOLS(sub[y], sub[xs], entity_effects=True, time_effects=True, drop_absorbed=True)
    if dk:
        return mod.fit(cov_type="kernel")  # Driscoll-Kraay
    return mod.fit(cov_type="clustered", cluster_entity=True)


def tidy(res, label: str, keep: list[str] | None = None) -> pd.DataFrame:
    t = pd.DataFrame({"coef": res.params, "se": res.std_errors, "p": res.pvalues})
    if keep is not None:
        t = t.loc[[k for k in keep if k in t.index]]
    t["model"] = label
    t["n_obs"] = int(res.nobs)
    t["n_countries"] = int(res.entity_info["total"])
    t["within_r2"] = float(res.rsquared_within)
    t["sig"] = [stars(p) for p in t["p"]]
    return t.reset_index().rename(columns={"index": "variable"})


def fe_table(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    keep = ["tr_s", "dp_s", "tr_dp"]
    specs = {
        "M1: TR only": ["tr_s"] + CTRL,
        "M2: TR + DF": ["tr_s", "dp_s"] + CTRL,
        "M3: TR x DF": ["tr_s", "dp_s", "tr_dp"] + CTRL,
    }
    out = [tidy(fe(d, y, xs), m, keep) for m, xs in specs.items()]
    # M3 on the same sample as M1 would differ because DF starts in 2014; report both
    d0 = d.dropna(subset=["dp_s"])
    out.append(tidy(fe(d0, y, ["tr_s"] + CTRL), "M1b: TR only, DF-sample", keep))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# Paris Agreement triple-difference and event study
# --------------------------------------------------------------------------------------
BASE_CTRL_POST = ["post_lngdppc_b_s", "post_credit_b_s", "post_rq_b_s", "post_infl_b_s"]


def paris_dd(d: pd.DataFrame, y: str = "lnz") -> tuple[pd.DataFrame, object]:
    xs = ["post_tr", "post_dp", "post_trdp"] + BASE_CTRL_POST + ["gdpg", "infl"]
    res = fe(d, y, xs)
    return tidy(res, "Paris triple-difference", ["post_tr", "post_dp", "post_trdp"]), res


def event_study(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    """Year-specific coefficients on tr_b x dp_b (reference year 2015)."""
    d = d.copy()
    years = sorted(d["year"].unique())
    cols = []
    for k in years:
        if k == PARIS_YEAR:
            continue
        for nm, f in [("es_tr", d["tr_b_s"]), ("es_dp", d["dp_b_s"]), ("es_trdp", d["tr_b_s"] * d["dp_b_s"])]:
            c = f"{nm}_{k}"
            d[c] = f * (d["year"] == k)
            cols.append(c)
    xs = cols + BASE_CTRL_POST + ["gdpg", "infl"]
    res = fe(d, y, xs)
    rows = []
    for k in years:
        if k == PARIS_YEAR:
            rows.append((k, 0.0, 0.0, 0.0))
            continue
        c = f"es_trdp_{k}"
        b, se = res.params[c], res.std_errors[c]
        rows.append((k, b, b - 1.96 * se, b + 1.96 * se))
    out = pd.DataFrame(rows, columns=["year", "coef", "lo", "hi"])
    # joint test that all pre-Paris coefficients are zero
    pre_cols = [f"es_trdp_{k}" for k in years if k < PARIS_YEAR]
    if pre_cols:
        b = res.params[pre_cols].values
        V = res.cov.loc[pre_cols, pre_cols].values
        wald = float(b @ np.linalg.solve(V, b))
        q, G = len(pre_cols), int(res.entity_info["total"])
        # F-form with G-1 denominator d.f. (small-sample correction for cluster-robust Wald tests)
        out.attrs["pretrend_p"] = float(1 - stats.f.cdf(wald / q, q, G - 1))
    return out


def placebo_year(d: pd.DataFrame, y: str = "lnz", fake: int = 2013) -> pd.DataFrame:
    """Re-run the triple difference on pre-Paris years only with a fake event date."""
    p = d[d["year"] <= PARIS_YEAR].copy()
    p["fpost"] = (p["year"] > fake).astype(int)
    p["fpost_tr"] = p["fpost"] * p["tr_b_s"]
    p["fpost_dp"] = p["fpost"] * p["dp_b_s"]
    p["fpost_trdp"] = p["fpost"] * p["tr_b_s"] * p["dp_b_s"]
    res = fe(p, y, ["fpost_tr", "fpost_dp", "fpost_trdp"])
    return tidy(res, f"Placebo event {fake}", ["fpost_trdp"])


def permutation_p(d: pd.DataFrame, y: str = "lnz", reps: int = 200, seed: int = 7) -> tuple[float, float]:
    """Randomisation inference: shuffle baseline digital payments across countries."""
    rng = np.random.default_rng(seed)
    obs = paris_dd(d, y)[0].set_index("variable").loc["post_trdp", "coef"]
    base = d.drop_duplicates("iso3")[["iso3", "dp_b_s"]].dropna()
    draws = []
    for _ in range(reps):
        perm = base.copy()
        perm["dp_b_s"] = rng.permutation(perm["dp_b_s"].values)
        dd = d.drop(columns=["dp_b_s"]).merge(perm, on="iso3", how="inner")
        dd["post_dp"] = dd["post"] * dd["dp_b_s"]
        dd["post_trdp"] = dd["post"] * dd["tr_b_s"] * dd["dp_b_s"]
        try:
            draws.append(paris_dd(dd, y)[0].set_index("variable").loc["post_trdp", "coef"])
        except Exception:  # noqa: BLE001
            continue
    draws = np.array(draws)
    return float(obs), float((np.abs(draws) >= abs(obs)).mean())


# --------------------------------------------------------------------------------------
# Method-of-moments quantile regression with fixed effects (Machado & Santos Silva, 2019)
# --------------------------------------------------------------------------------------
def _within(df: pd.DataFrame, cols: list[str], g: str) -> pd.DataFrame:
    return df[cols] - df.groupby(g)[cols].transform("mean")


def _rho(u: np.ndarray, tau: float) -> np.ndarray:
    return u * (tau - (u < 0))


def mmqr_fit(d: pd.DataFrame, y: str, xloc: list[str], zscale: list[str], taus, gid: str = "iso3") -> pd.DataFrame:
    """Location-scale quantile regression with country fixed effects.

    Location:  Y = alpha_i + X'beta + (delta_i + Z'gamma) * U,  Quantile_tau(U) = q(tau)
    Quantile coefficient of variable k: beta_k + gamma_k * q(tau)   (gamma_k = 0 if k not in Z)
    """
    dd = d.reset_index(drop=True)
    Xw = _within(dd, xloc, gid).values
    yg = dd.groupby(gid)[y].transform("mean").values
    yw = dd[y].values - yg
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    r = yw - Xw @ beta
    a = np.abs(r)
    ag = pd.Series(a).groupby(dd[gid].values).transform("mean").values
    Zw = _within(dd, zscale, gid).values
    gamma, *_ = np.linalg.lstsq(Zw, a - ag, rcond=None)
    zbar = dd.groupby(gid)[zscale].transform("mean").values
    delta_i = ag - zbar @ gamma
    sigma = delta_i + dd[zscale].values @ gamma
    neg_share = float((sigma <= 0).mean())
    sigma = np.where(sigma <= 1e-6, 1e-6, sigma)
    rows = []
    for tau in taus:
        f = lambda q: _rho(r - sigma * q, tau).sum()  # noqa: E731
        q = optimize.minimize_scalar(f, bounds=(-15, 15), method="bounded").x
        coef = {k: beta[i] for i, k in enumerate(xloc)}
        for j, k in enumerate(zscale):
            coef[k] = coef[k] + gamma[j] * q
        rows.append({"tau": tau, "q": q, **coef, "neg_scale_share": neg_share})
    return pd.DataFrame(rows)


def mmqr_boot(d: pd.DataFrame, y: str, xvars: list[str], taus=(0.1, 0.25, 0.5, 0.75, 0.9), boot: int = 200,
              seed: int = 11) -> pd.DataFrame:
    """MMQR with year dummies in the location equation and a cluster (country) bootstrap."""
    dd = d.dropna(subset=[y] + xvars).copy()
    yd = pd.get_dummies(dd["year"], prefix="yr", drop_first=True, dtype=float)
    dd = pd.concat([dd, yd], axis=1)
    xloc = xvars + list(yd.columns)
    point = mmqr_fit(dd, y, xloc, xvars, taus)
    rng = np.random.default_rng(seed)
    ids = dd["iso3"].unique()
    groups = {k: g for k, g in dd.groupby("iso3")}
    draws = []
    for b in range(boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        parts = []
        for j, k in enumerate(pick):
            g = groups[k].copy()
            g["iso3"] = f"{k}_{j}"
            parts.append(g)
        bs = pd.concat(parts, ignore_index=True)
        try:
            draws.append(mmqr_fit(bs, y, xloc, xvars, taus)[["tau"] + xvars].assign(rep=b))
        except Exception:  # noqa: BLE001
            continue
    bd = pd.concat(draws, ignore_index=True)
    long = point[["tau"] + xvars].melt(id_vars="tau", var_name="variable", value_name="coef")
    se = bd.melt(id_vars=["tau", "rep"], var_name="variable", value_name="v").groupby(["tau", "variable"])["v"]
    long = long.merge(se.std().rename("se").reset_index(), on=["tau", "variable"])
    long = long.merge(se.quantile(0.025).rename("lo").reset_index(), on=["tau", "variable"])
    long = long.merge(se.quantile(0.975).rename("hi").reset_index(), on=["tau", "variable"])
    # marginal effect of TR at DF = -1, 0, +1 sd, with bootstrap CI (only when those terms are in the model)
    me = []
    for lvl in ((-1.0, 0.0, 1.0) if {"tr_s", "tr_dp"} <= set(xvars) else ()):
        pt = point.assign(me=point["tr_s"] + point["tr_dp"] * lvl)[["tau", "me"]]
        dr = bd.assign(me=bd["tr_s"] + bd["tr_dp"] * lvl)
        g = dr.groupby("tau")["me"]
        pt = pt.merge(g.std().rename("se").reset_index(), on="tau")
        pt = pt.merge(g.quantile(0.025).rename("lo").reset_index(), on="tau")
        pt = pt.merge(g.quantile(0.975).rename("hi").reset_index(), on="tau")
        pt["df_level_sd"] = lvl
        me.append(pt)
    long.attrs["marginal"] = pd.concat(me, ignore_index=True) if me else pd.DataFrame()
    long.attrs["neg_scale_share"] = float(point["neg_scale_share"].iloc[0])
    return long


# --------------------------------------------------------------------------------------
# Heterogeneity and robustness
# --------------------------------------------------------------------------------------
def heterogeneity(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    xs = ["tr_s", "dp_s", "tr_dp"] + CTRL
    groups = {
        "All": d,
        "High-income": d[d["hi_income"]],
        "Other economies (EMDE)": d[~d["hi_income"]],
        "Regulatory quality: high (baseline)": d[d["rq_hi"]],
        "Regulatory quality: low (baseline)": d[~d["rq_hi"]],
        "Private credit depth: high (baseline)": d[d["credit_hi"]],
        "Private credit depth: low (baseline)": d[~d["credit_hi"]],
    }
    out = []
    for name, g in groups.items():
        if g["iso3"].nunique() < 15:
            continue
        try:
            out.append(tidy(fe(g, y, xs), name, ["tr_s", "tr_dp"]))
        except Exception:  # noqa: BLE001
            continue
    # continuous triple interaction with baseline regulatory quality
    t = d.copy()
    t["tr_rq"] = t["tr_s"] * t["rq_b_s"]
    t["dp_rq"] = t["dp_s"] * t["rq_b_s"]
    t["tr_dp_rq"] = t["tr_dp"] * t["rq_b_s"]
    out.append(tidy(fe(t, y, ["tr_s", "dp_s", "tr_dp", "tr_rq", "dp_rq", "tr_dp_rq"] + CTRL),
                    "Triple interaction with baseline RQ", ["tr_dp", "tr_dp_rq"]))
    return pd.concat(out, ignore_index=True)


def robustness(d: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(label, res, var="tr_dp"):
        rows.append({"check": label, "coef": res.params[var], "se": res.std_errors[var],
                     "p": res.pvalues[var], "n_obs": int(res.nobs), "n_countries": int(res.entity_info["total"])})

    base = ["tr_s", "dp_s", "tr_dp"] + CTRL
    add("Baseline (M3)", fe(d, "lnz", base))
    add("Driscoll-Kraay SEs", fe(d, "lnz", base, dk=True))
    # lagged regressors (simultaneity)
    L = d.sort_values(["iso3", "year"]).copy()
    for c in ["tr_s", "dp_s", "tr_dp"] + CTRL:
        L[c + "_l"] = L.groupby("iso3")[c].shift(1)
    add("Regressors lagged one year", fe(L, "lnz", [c + "_l" for c in ["tr_s", "dp_s", "tr_dp"] + CTRL]), "tr_dp_l")
    # squared DF (H3c)
    add("Adds squared DF (see tr_dp2 for concavity)", fe(d, "lnz", base + ["dp_s2", "tr_dp2"]))
    rows.append({"check": "  -> coefficient on TR x DF^2", **_row(fe(d, "lnz", base + ["dp_s2", "tr_dp2"]), "tr_dp2")})
    # alternative transition-risk measures
    add("TR = fossil share of energy", fe(d, "lnz", ["fossil_s", "dp_s", "fossil_dp"] + CTRL), "fossil_dp")
    add("TR = fossil-fuel rents (% GDP)", fe(d, "lnz", ["rentf_s", "dp_s", "rentf_dp"] + CTRL), "rentf_dp")
    # alternative outcomes (higher NPL = less stable, so expect opposite sign)
    add("Outcome = NPL ratio (opposite sign expected)", fe(d, "npl", base))
    add("Outcome = capital-to-assets ratio", fe(d, "capital", base))
    # sample restrictions
    add("Drop 2020-2021 (COVID)", fe(d[~d["year"].isin([2020, 2021])], "lnz", base))
    hi_rent = d.groupby("iso3")["rent_fossil"].mean()
    keep = hi_rent[hi_rent.fillna(0) < hi_rent.quantile(0.9)].index
    add("Drop top-decile fossil-rent economies", fe(d[d["iso3"].isin(keep)], "lnz", base))
    # winsorised outcome
    w = d.copy()
    lo, hi = w["lnz"].quantile([0.01, 0.99])
    w["lnz"] = w["lnz"].clip(lo, hi)
    add("Outcome winsorised 1%/99%", fe(w, "lnz", base))
    # Findex wave years only (no interpolation)
    wv = d[d["dp_wave"].notna()]
    if wv["iso3"].nunique() > 20:
        add("Findex wave years only (no interpolation)", fe(wv, "lnz", base))
    out = pd.DataFrame(rows)
    out["sig"] = [stars(p) if pd.notna(p) else "" for p in out["p"]]
    return out


def _row(res, var):
    return {"coef": res.params[var], "se": res.std_errors[var], "p": res.pvalues[var],
            "n_obs": int(res.nobs), "n_countries": int(res.entity_info["total"])}


def descriptives(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["zscore", "lnz", "npl", "capital", "co2_per_gdp", "tr", "dp", "fossil_share", "rent_fossil",
            "gdppc", "gdpg", "infl", "credit", "trade", "rq"]
    cols = [c for c in cols if c in d.columns]
    t = d[cols].describe().T[["count", "mean", "std", "min", "max"]]
    t["countries"] = [d.loc[d[c].notna(), "iso3"].nunique() for c in cols]
    return t.reset_index().rename(columns={"index": "variable"})


# ======================================================================================
# Post-Paris transition-risk effect (primary analysis): Post x baseline carbon intensity
# ======================================================================================
MAIN_X = ["post_tr"] + BASE_CTRL_POST + ["gdpg", "infl"]


def fe_ry(d: pd.DataFrame, y: str, xs: list[str]):
    """Country effects plus region-by-year effects (absorbs region-specific shocks in every year)."""
    sub = d.dropna(subset=[y] + xs + ["region"]).copy()
    sub["ry"] = sub["region"].astype(str) + "_" + sub["year"].astype(str)
    sub = sub.set_index(["iso3", "year"])
    other = pd.DataFrame({"ry": pd.Categorical(sub["ry"])}, index=sub.index)
    mod = PanelOLS(sub[y], sub[xs], entity_effects=True, other_effects=other, drop_absorbed=True)
    return mod.fit(cov_type="clustered", cluster_entity=True)


def paris_main(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    """Post x TR_b in five specifications. Specification (2) is the pre-specified primary one."""
    ctrl = BASE_CTRL_POST + ["gdpg", "infl"]
    out = [
        tidy(fe(d, y, ["post_tr", "gdpg", "infl"]), "(1) Post x TR_b, no baseline controls", ["post_tr"]),
        tidy(fe(d, y, MAIN_X), "(2) Primary: + baseline controls x Post", ["post_tr"]),
        tidy(fe_ry(d, y, MAIN_X), "(3) Region x year effects", ["post_tr"]),
        tidy(fe(d.dropna(subset=["dp_b"]), y, MAIN_X), "(4) Primary, economies with digital-payment data", ["post_tr"]),
        tidy(fe(d, y, ["post_hi"] + ctrl), "(5) Binary: above-median baseline carbon intensity", ["post_hi"]),
    ]
    return pd.concat(out, ignore_index=True)


def event_study_tr(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    """Year-specific coefficients on baseline TR (reference year 2015) and a joint pre-trend test."""
    d = d.copy()
    years = sorted(d["year"].unique())
    cols = []
    for k in years:
        if k == PARIS_YEAR:
            continue
        c = f"es_tr_{k}"
        d[c] = d["tr_b_s"] * (d["year"] == k)
        cols.append(c)
    res = fe(d, y, cols + BASE_CTRL_POST + ["gdpg", "infl"])
    rows = []
    for k in years:
        if k == PARIS_YEAR:
            rows.append((k, 0.0, 0.0, 0.0))
        else:
            b, se = res.params[f"es_tr_{k}"], res.std_errors[f"es_tr_{k}"]
            rows.append((k, b, b - 1.96 * se, b + 1.96 * se))
    out = pd.DataFrame(rows, columns=["year", "coef", "lo", "hi"])
    pre_cols = [f"es_tr_{k}" for k in years if k < PARIS_YEAR]
    post_cols = [f"es_tr_{k}" for k in years if k > PARIS_YEAR]
    G = int(res.entity_info["total"])
    for nm, cs in (("pretrend_p", pre_cols), ("posttrend_p", post_cols)):
        if cs:
            b = res.params[cs].values
            V = res.cov.loc[cs, cs].values
            wald = float(b @ np.linalg.solve(V, b))
            out.attrs[nm] = float(1 - stats.f.cdf(wald / len(cs), len(cs), G - 1))  # F-form, G-1 d.f.
    return out


def placebo_main(d: pd.DataFrame, y: str = "lnz", fakes=(2012, 2013)) -> pd.DataFrame:
    """Re-run the primary model on 2011-2015 with a fake event date."""
    out = []
    p0 = d[d["year"] <= PARIS_YEAR].copy()
    for fake in fakes:
        p = p0.copy()
        p["fpost"] = (p["year"] > fake).astype(int)
        p["fpost_tr"] = p["fpost"] * p["tr_b_s"]
        cs = []
        for c in ["lngdppc_b_s", "credit_b_s", "rq_b_s", "infl_b_s"]:
            p["fpost_" + c] = p["fpost"] * p[c]
            cs.append("fpost_" + c)
        res = fe(p, y, ["fpost_tr"] + cs + ["gdpg", "infl"])
        out.append(tidy(res, f"Placebo event {fake}", ["fpost_tr"]))
    return pd.concat(out, ignore_index=True)


def permutation_main(d: pd.DataFrame, y: str = "lnz", reps: int = 200, seed: int = 7) -> tuple[float, float]:
    """Randomisation inference: shuffle baseline carbon intensity across countries."""
    rng = np.random.default_rng(seed)
    obs = fe(d, y, MAIN_X).params["post_tr"]
    base = d.drop_duplicates("iso3")[["iso3", "tr_b_s"]].dropna()
    draws = []
    for _ in range(reps):
        perm = base.copy()
        perm["tr_b_s"] = rng.permutation(perm["tr_b_s"].values)
        dd = d.drop(columns=["tr_b_s"]).merge(perm, on="iso3", how="inner")
        dd["post_tr"] = dd["post"] * dd["tr_b_s"]
        try:
            draws.append(fe(dd, y, MAIN_X).params["post_tr"])
        except Exception:  # noqa: BLE001
            continue
    draws = np.array(draws)
    return float(obs), float((1 + (np.abs(draws) >= abs(obs)).sum()) / (1 + len(draws)))


def robustness_main(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    def add(label, res, var="post_tr", note=""):
        rows.append({"check": label, "variable": var, "coef": res.params[var], "se": res.std_errors[var],
                     "p": res.pvalues[var], "n_obs": int(res.nobs), "n_countries": int(res.entity_info["total"]),
                     "note": note})

    ctrl = BASE_CTRL_POST + ["gdpg", "infl"]
    add("Primary", fe(d, "lnz", MAIN_X))
    add("Driscoll-Kraay standard errors", fe(d, "lnz", MAIN_X, dk=True))
    add("Alternative exposure: baseline fossil share of energy", fe(d, "lnz", ["post_fossil"] + ctrl), "post_fossil")
    add("Alternative exposure: baseline fossil-fuel rents", fe(d, "lnz", ["post_rentf"] + ctrl), "post_rentf")
    add("Outcome = NPL ratio", fe(d, "npl", MAIN_X), note="higher NPL = less stable, so a positive sign is the same direction")
    add("Outcome = capital-to-assets ratio", fe(d, "capital", MAIN_X))
    add("Drop 2020 and 2021 (COVID)", fe(d[~d["year"].isin([2020, 2021])], "lnz", MAIN_X))
    hi_rent = d.groupby("iso3")["rent_fossil"].mean()
    keep = hi_rent[hi_rent.fillna(0) < hi_rent.quantile(0.9)].index
    add("Drop top-decile fossil-rent economies", fe(d[d["iso3"].isin(keep)], "lnz", MAIN_X))
    w = d.copy()
    lo, hi = w["lnz"].quantile([0.01, 0.99])
    w["lnz"] = w["lnz"].clip(lo, hi)
    add("Outcome winsorised at 1% and 99%", fe(w, "lnz", MAIN_X))
    w2 = d.copy()
    for c in ["gdpg", "infl"]:
        a, b = w2[c].quantile([0.01, 0.99])
        w2[c] = w2[c].clip(a, b)
    add("Controls winsorised at 1% and 99%", fe(w2, "lnz", MAIN_X))
    # leave-one-region-out
    loo = []
    for r in sorted(d["region"].dropna().unique()):
        sub = d[d["region"] != r]
        if sub["iso3"].nunique() < 40:
            continue
        res = fe(sub, "lnz", MAIN_X)
        loo.append({"dropped_region": r, "coef": res.params["post_tr"], "se": res.std_errors["post_tr"],
                    "p": res.pvalues["post_tr"], "n_obs": int(res.nobs), "n_countries": int(res.entity_info["total"])})
    out = pd.DataFrame(rows)
    out["sig"] = [stars(p) for p in out["p"]]
    loo = pd.DataFrame(loo)
    if len(loo):
        loo["sig"] = [stars(p) for p in loo["p"]]
    return out, loo


def heterogeneity_main(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    """Does the post-Paris effect differ by income, institutions, credit depth, or digital payments?"""
    groups = {
        "All": d,
        "High-income": d[d["hi_income"]],
        "Other economies": d[~d["hi_income"]],
        "Regulatory quality high (baseline)": d[d["rq_hi"]],
        "Regulatory quality low (baseline)": d[~d["rq_hi"]],
        "Private credit high (baseline)": d[d["credit_hi"]],
        "Private credit low (baseline)": d[~d["credit_hi"]],
        "Digital payments high (baseline, 2014)": d[d["dp_hi"] == 1.0],
        "Digital payments low (baseline, 2014)": d[d["dp_hi"] == 0.0],
    }
    out = []
    for name, g in groups.items():
        if g["iso3"].nunique() < 15:
            continue
        try:
            out.append(tidy(fe(g, y, MAIN_X), name, ["post_tr"]))
        except Exception:  # noqa: BLE001
            continue
    # continuous interactions (secondary analyses)
    ctrl = BASE_CTRL_POST + ["gdpg", "infl"]
    out.append(tidy(fe(d, y, ["post_tr", "post_tr_rq"] + ctrl), "Interaction with baseline regulatory quality",
                    ["post_tr", "post_tr_rq"]))
    out.append(tidy(fe(d.dropna(subset=["dp_b"]), y, ["post_tr", "post_dp", "post_trdp"] + ctrl),
                    "Interaction with baseline digital payments (secondary)", ["post_tr", "post_trdp"]))
    return pd.concat(out, ignore_index=True)


def region_split(d: pd.DataFrame, y: str = "lnz", focus: str = "ECS") -> pd.DataFrame:
    """Is the post-Paris effect concentrated in one region? Subsamples plus a formal difference test.

    Rows: focus region only; all other regions; high-income inside / outside the focus region;
    and one pooled model with Post x TR_b and Post x TR_b x focus-region (the difference).
    """
    d = d.copy()
    d["focus"] = (d["region"] == focus).astype(float)
    d["post_focus"] = d["post"] * d["focus"]
    d["post_tr_focus"] = d["post_tr"] * d["focus"]
    groups = {
        f"{focus} only": d[d["focus"] == 1],
        f"All regions except {focus}": d[d["focus"] == 0],
        f"High-income inside {focus}": d[(d["focus"] == 1) & d["hi_income"]],
        f"High-income outside {focus}": d[(d["focus"] == 0) & d["hi_income"]],
        f"Non-high-income inside {focus}": d[(d["focus"] == 1) & ~d["hi_income"]],
        f"Non-high-income outside {focus}": d[(d["focus"] == 0) & ~d["hi_income"]],
    }
    out = []
    for name, g in groups.items():
        if g["iso3"].nunique() < 15:
            continue
        try:
            out.append(tidy(fe(g, y, MAIN_X), name, ["post_tr"]))
        except Exception:  # noqa: BLE001
            continue
    ctrl = BASE_CTRL_POST + ["gdpg", "infl"]
    out.append(tidy(fe(d, y, ["post_tr", "post_tr_focus", "post_focus"] + ctrl),
                    f"Pooled: difference for {focus} (Post x TR_b x {focus})", ["post_tr", "post_tr_focus"]))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# Reviewer-driven checks (added 1 Dec 2026). Reported whatever they show.
# --------------------------------------------------------------------------------------
def paris_extra(d: pd.DataFrame, y: str = "lnz") -> pd.DataFrame:
    """Three checks on the primary specification (2).

    (1b) Spec (1), no baseline controls, on exactly the sample of spec (2), so the difference between (1b) and (2)
         is the effect of the controls and not of the sample (spec (1) in Table P1 has more economies).
    (2b) Spec (2) plus baseline fossil-fuel rents x Post: a direct control for differential exposure to the
         2014-2016 oil-price collapse and the end of the commodity super-cycle.
    (2c) Spec (2) without contemporaneous GDP growth and inflation (possible 'bad controls' that may respond to the event).
    (2d) (2b) and (2c) together.
    """
    same = d.dropna(subset=[y] + MAIN_X)
    same_rent = d.dropna(subset=[y] + MAIN_X + ["post_rentf"])
    no_m = ["post_tr"] + BASE_CTRL_POST
    out = [
        tidy(fe(same, y, ["post_tr", "gdpg", "infl"]), "(1b) No baseline controls, same sample as (2)", ["post_tr"]),
        tidy(fe(same, y, MAIN_X), "(2) Primary (reference)", ["post_tr"]),
        tidy(fe(same_rent, y, MAIN_X + ["post_rentf"]), "(2b) Primary + Post x baseline fossil rents", ["post_tr"]),
        tidy(fe(same, y, no_m), "(2c) Primary without GDP growth and inflation", ["post_tr"]),
        tidy(fe(same_rent, y, no_m + ["post_rentf"]), "(2d) (2b) without GDP growth and inflation", ["post_tr"]),
    ]
    return pd.concat(out, ignore_index=True)
