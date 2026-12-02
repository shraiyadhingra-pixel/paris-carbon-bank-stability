"""Build the country-year panel for the IRCABF 2027 paper.

Digital finance, climate transition risk and banking stability.

Run on a machine with internet access:
    pip install pandas numpy wbgapi
    python build_data.py

Output: data/panel_raw.csv  (one row per country-year, 2010-2023)

Sources (all free):
  * World Bank Global Financial Development (db 32): bank Z-score
  * World Bank WDI (db 2): NPLs, capital ratio, GDP, inflation, credit, trade, fossil energy share, fossil rents
  * World Bank WGI (db 3): regulatory quality
  * World Bank Global Findex (db 28): digital payments (waves 2011, 2014, 2017, 2021, 2024)
  * Our World in Data CO2 dataset (GitHub): CO2 per unit of GDP (carbon intensity)

If any API call fails, drop a long-format CSV (columns: iso3, year, value) named
data/raw/<alias>.csv and it will be used instead.  Aliases are the keys of WB_SERIES below,
plus 'dp_wave' (Findex digital payments) and 'co2_per_gdp'.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data")
YEARS = list(range(2010, 2024))
OWID_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"

# alias: (World Bank database id, series code)
WB_SERIES = {
    "zscore": (32, "GFDD.SI.01"),        # Bank Z-score
    "npl": (2, "FB.AST.NPER.ZS"),        # Bank NPLs to gross loans (%)
    "capital": (2, "FB.BNK.CAPA.ZS"),    # Bank capital to assets (%)
    "gdppc": (2, "NY.GDP.PCAP.KD"),      # GDP per capita, constant US$
    "gdpg": (2, "NY.GDP.MKTP.KD.ZG"),    # GDP growth (%)
    "infl": (2, "FP.CPI.TOTL.ZG"),       # CPI inflation (%)
    "credit": (2, "FS.AST.PRVT.GD.ZS"),  # Domestic credit to private sector (% GDP)
    "trade": (2, "NE.TRD.GNFS.ZS"),      # Trade (% GDP)
    "fossil_share": (2, "EG.USE.COMM.FO.ZS"),  # Fossil fuel energy consumption (% total)
    "rent_oil": (2, "NY.GDP.PETR.RT.ZS"),
    "rent_gas": (2, "NY.GDP.NGAS.RT.ZS"),
    "rent_coal": (2, "NY.GDP.COAL.RT.ZS"),
    "rq": (3, "RQ.EST"),                 # WGI regulatory quality (estimate)
}
FINDEX_WAVES = [2011, 2014, 2017, 2021, 2024]
# words that disqualify a Findex series name when auto-selecting the headline digital-payments series
FINDEX_EXCLUDE = ("female", "male", "women", "men", "young", "older", "rural", "urban", "poorest",
                   "richest", "education", "labor", "labour", "merchant", "utility", "wage", "government",
                   "remittance", "private sector", "public sector", "agricultur", "online", "in-store",
                   "bill", "send", "receive,")


def retry(fn, tries: int = 6, wait: int = 10):
    """Call fn(); on temporary World Bank API errors (rate limit, bad JSON, timeouts) wait and try again."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            transient = any(k in msg for k in ("429", "Too Many", "JSON decoding", "timed out", "Timeout",
                                               "Connection", "502", "503", "504"))
            if i == tries - 1 or not transient:
                raise
            delay = wait * (2 ** i)
            print(f"    temporary error ({msg[:70]}...); waiting {delay}s, retry {i + 1} of {tries - 1}")
            time.sleep(delay)


def to_long(df: pd.DataFrame, alias: str) -> pd.DataFrame:
    """Turn a wbgapi DataFrame (economy x year, int columns) into long format."""
    d = df.copy()
    if isinstance(d.index, pd.MultiIndex):
        d = d.iloc[:, 0].unstack(level=-1)
    d.columns = [int(str(c).replace("YR", "")) for c in d.columns]
    d.index.name = "iso3"
    long = d.reset_index().melt(id_vars="iso3", var_name="year", value_name=alias)
    long["year"] = long["year"].astype(int)
    return long


def read_override(alias: str) -> pd.DataFrame | None:
    p = RAW / f"{alias}.csv"
    if p.exists():
        d = pd.read_csv(p)
        d = d.rename(columns={"value": alias})
        print(f"  using manual file {p}")
        return d[["iso3", "year", alias]]
    return None


def fetch_wb(alias: str, db: int, code: str, years=YEARS) -> pd.DataFrame:
    manual = read_override(alias)
    if manual is not None:
        return manual
    cached = RAW / f"{alias}_api.csv"
    if cached.exists() and cached.stat().st_size > 0:
        print(f"  using saved download {cached}")
        return pd.read_csv(cached)
    import wbgapi as wb

    print(f"  World Bank {code} (db {db}) ...")
    df = retry(lambda: wb.data.DataFrame(code, time=list(years), db=db, numericTimeKeys=True, labels=False))
    long = to_long(df, alias)
    long.to_csv(cached, index=False)
    time.sleep(2)  # be gentle with the API rate limit
    return long


def pick_findex_series(forced: str | None = None) -> str:
    """Find the headline 'made or received a digital payment (% age 15+)' series in Findex (db 28).

    Pass a series code with:  python build_data.py --findex <CODE>   to skip the search.
    """
    if forced:
        print(f"  Findex series set by you: {forced}")
        return forced
    saved = RAW / "findex_series.txt"
    if saved.exists():
        sid = saved.read_text().strip()
        print(f"  using saved Findex series {sid} (delete {saved} to search again)")
        return sid
    import wbgapi as wb

    cands = [(s["id"], s["value"]) for s in retry(lambda: list(wb.series.list(q="digital payment", db=28)))]
    keep = []
    for sid, name in cands:
        low = name.lower()
        # whole-word matching: a plain substring test wrongly rejects "payment" because it contains "men"
        if "% age 15+" in low and not any(re.search(r"\b" + re.escape(w), low) for w in FINDEX_EXCLUDE):
            keep.append((sid, name))
    print("  Findex candidates found:")
    for sid, name in (keep if keep else cands[:15]):
        print(f"    {sid}: {name}")
    if not keep:
        sys.exit("\nNo clear 'digital payment (% age 15+)' series was found automatically.\n"
                 "Look at the list above, pick the series for 'made or received a digital payment (% age 15+)',\n"
                 "and run again with:  python build_data.py --findex <CODE>")
    print(f"  -> using {keep[0][0]}: {keep[0][1]}  (check this is the headline adult digital-payment series)")
    saved.write_text(keep[0][0])
    return keep[0][0]


def fetch_findex(forced: str | None = None) -> pd.DataFrame:
    manual = read_override("dp_wave")
    if manual is not None:
        return manual
    cached = RAW / "dp_wave_api.csv"
    if cached.exists() and cached.stat().st_size > 0 and forced is None:
        print(f"  using saved download {cached}")
        return pd.read_csv(cached)
    import wbgapi as wb

    sid = pick_findex_series(forced)
    df = retry(lambda: wb.data.DataFrame(sid, time=FINDEX_WAVES, db=28, numericTimeKeys=True, labels=False))
    long = to_long(df, "dp_wave")
    long.to_csv(cached, index=False)
    if forced:
        (RAW / "findex_series.txt").write_text(forced)
    return long


def fetch_owid() -> pd.DataFrame:
    manual = read_override("co2_per_gdp")
    if manual is not None:
        return manual
    print("  OWID CO2 data ...")
    d = pd.read_csv(OWID_URL, usecols=["iso_code", "year", "co2_per_gdp"])
    d = d[d["iso_code"].notna() & (d["iso_code"].str.len() == 3)]
    d = d.rename(columns={"iso_code": "iso3"})
    return d[["iso3", "year", "co2_per_gdp"]]


def fetch_meta() -> pd.DataFrame:
    import wbgapi as wb

    m = retry(lambda: wb.economy.DataFrame(skipAggs=True, labels=False)).reset_index()
    m = m.rename(columns={"id": "iso3", "incomeLevel": "income"})
    return m[["iso3", "name", "region", "income"]]


def interpolate_findex(wave: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation of Findex waves between observed waves (no extrapolation)."""
    w = wave.pivot(index="year", columns="iso3", values="dp_wave").reindex(range(2011, 2025))
    wi = w.interpolate(method="linear", limit_area="inside")
    out = wi.reset_index().melt(id_vars="year", var_name="iso3", value_name="dp")
    return out


def assemble(frames: dict[str, pd.DataFrame], wave: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    panel = None
    for alias, f in frames.items():
        panel = f if panel is None else panel.merge(f, on=["iso3", "year"], how="outer")
    dp = interpolate_findex(wave)
    panel = panel.merge(dp, on=["iso3", "year"], how="left")
    panel = panel.merge(wave, on=["iso3", "year"], how="left")  # keeps raw wave values in 'dp_wave'
    panel = panel.merge(meta, on="iso3", how="inner")  # inner join drops aggregates / non-economies
    panel = panel[panel["year"].between(min(YEARS), max(YEARS))]
    return panel.sort_values(["iso3", "year"]).reset_index(drop=True)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for alias, (db, code) in WB_SERIES.items():
        try:
            frames[alias] = fetch_wb(alias, db, code)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Could not fetch {alias} ({code}): {e}\n"
                     f"Download it from the World Bank DataBank and save as data/raw/{alias}.csv "
                     f"with columns iso3,year,value.")
    frames["co2_per_gdp"] = fetch_owid()
    forced = sys.argv[sys.argv.index("--findex") + 1] if "--findex" in sys.argv else None
    wave = fetch_findex(forced)
    meta = fetch_meta()
    panel = assemble(frames, wave, meta)
    panel.to_csv(OUT / "panel_raw.csv", index=False)
    n = panel["iso3"].nunique()
    print(f"\nSaved data/panel_raw.csv: {len(panel)} rows, {n} economies.")
    cov = panel.groupby("iso3")[["zscore", "co2_per_gdp", "dp"]].apply(lambda g: g.notna().all(axis=1).sum())
    print(f"Economies with at least 5 complete years of Z-score, carbon intensity and digital payments: {(cov >= 5).sum()}")


if __name__ == "__main__":
    main()
