"""Simulate a country-year panel with KNOWN effects, to check that the estimators recover them.

This is a software test only. The numbers it produces say nothing about the real world.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_FE = dict(b_tr=-0.12, b_dp=0.03, b_int=0.08, scale0=0.20, scale_tr=0.08, scale_int=-0.03)
TRUE_DD = dict(post_tr=-0.05, post_trdp=0.10)


def make(seed: int = 1, mode: str = "fe", n: int = 130, effect: float = 1.0) -> pd.DataFrame:
    """effect scales the planted Paris effects in mode='dd' (0 gives a true null)."""
    rng = np.random.default_rng(seed)
    years = list(range(2010, 2024))
    iso = [f"C{i:03d}" for i in range(n)]
    inc = rng.choice(["HIC", "UMC", "LMC", "LIC"], size=n, p=[0.35, 0.30, 0.25, 0.10])
    reg = rng.choice(["EAP", "ECA", "LAC", "MENA", "SAS", "SSA"], size=n)
    trb = rng.normal(0, 1, n)       # baseline log carbon intensity (standardised units)
    dpb = rng.normal(0, 1, n) + 0.5 * (inc == "HIC")  # richer economies have more digital finance
    a0 = rng.normal(-1.0, 0.6, n)   # level of log carbon intensity
    alpha = rng.normal(2.5, 0.4, n)
    rqc = rng.normal(0, 0.8, n) + 0.8 * (inc == "HIC")
    creditc = rng.normal(50, 25, n) + 20 * (inc == "HIC")
    rows = []
    for i in range(n):
        walk = np.cumsum(rng.normal(0, 0.12, len(years)))  # country-specific drift in carbon intensity
        for t in years:
            k = t - 2011
            tr = a0[i] + 0.4 * trb[i] - 0.03 * k - 0.02 * k * trb[i] + walk[t - 2010] + rng.normal(0, 0.05)
            dp = np.nan
            if t >= 2014:
                dp = float(np.clip(35 + 18 * dpb[i] + 3 * (t - 2014) * (1 + 0.3 * dpb[i]) + rng.normal(0, 1.5), 1, 99))
            rows.append(dict(
                iso3=iso[i], year=t, co2_per_gdp=np.exp(tr), dp=dp,
                dp_wave=dp if t in (2014, 2017, 2021) else np.nan,
                gdppc=np.exp(8.5 + 0.9 * (inc[i] == "HIC") + 0.05 * k + rng.normal(0, 0.8) * 0 + 0.5 * rqc[i]),
                gdpg=rng.normal(3, 2), infl=abs(rng.normal(4, 3)), credit=creditc[i] + rng.normal(0, 3),
                trade=rng.normal(70, 10), rq=rqc[i] + rng.normal(0, 0.05),
                fossil_share=np.clip(70 + 10 * trb[i] + rng.normal(0, 3), 5, 98),
                rent_oil=abs(rng.normal(2 + 1.5 * trb[i], 2)), rent_gas=abs(rng.normal(0.5, 0.5)),
                rent_coal=abs(rng.normal(0.3, 0.3)),
                name=iso[i], region=reg[i], income=inc[i], _trb=trb[i], _dpb=dpb[i], _alpha=alpha[i], _t=t,
                _tr=tr))
    d = pd.DataFrame(rows)
    # standardise the same way the pipeline will (2011-2022)
    w = d[(d.year >= 2011) & (d.year <= 2022)]
    tr_s = (d["_tr"] - w["_tr"].mean()) / w["_tr"].std(ddof=0)
    dp_mu, dp_sd = w["dp"].mean(), w["dp"].std(ddof=0)
    dp_s = (d["dp"] - dp_mu) / dp_sd
    gam = {t: rng.normal(0, 0.05) for t in years}
    ctrl = 0.01 * d["gdpg"] - 0.005 * d["infl"] + 0.002 * d["credit"] / 10
    if mode == "fe":
        p = TRUE_FE
        sigma = np.clip(p["scale0"] + p["scale_tr"] * tr_s - 0.0 + p["scale_int"] * (tr_s * dp_s).fillna(0), 0.05, None)
        mean = d["_alpha"] + d["_t"].map(gam) + p["b_tr"] * tr_s + p["b_dp"] * dp_s.fillna(0) + p["b_int"] * (tr_s * dp_s).fillna(0) + ctrl
        lnz = mean + sigma * rng.normal(0, 1, len(d))
    else:  # 'dd': effect arrives only through the Paris shock, with pre-determined exposures
        p = {k: v * effect for k, v in TRUE_DD.items()}
        # exposures exactly as the pipeline builds them: 2011-14 mean of log carbon intensity, 2014 digital payments
        pre = d[(d["_t"] >= 2011) & (d["_t"] <= 2014)].groupby("iso3")["_tr"].mean()
        dp14 = d[d["_t"] == 2014].set_index("iso3")["dp"]
        trb_c = (pre - pre.mean()) / pre.std(ddof=0)
        dpb_c = (dp14 - dp14.mean()) / dp14.std(ddof=0)
        trb_s = d["iso3"].map(trb_c)
        dpb_s = d["iso3"].map(dpb_c)
        post = (d["_t"] > 2015).astype(float)
        mean = d["_alpha"] + d["_t"].map(gam) + p["post_tr"] * post * trb_s + p["post_trdp"] * post * trb_s * dpb_s + ctrl
        lnz = mean + 0.2 * rng.normal(0, 1, len(d))
    d["zscore"] = np.exp(lnz)
    d["npl"] = 5 - 2 * lnz + rng.normal(0, 1, len(d))
    d["capital"] = 10 + lnz + rng.normal(0, 1, len(d))
    return d.drop(columns=[c for c in d.columns if c.startswith("_")])
