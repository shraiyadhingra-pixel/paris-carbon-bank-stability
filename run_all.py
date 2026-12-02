"""Run every estimation in the paper and write tables and figures to results/.

Usage:
    python run_all.py                 # uses data/panel_raw.csv from build_data.py
    python run_all.py --boot 500      # more bootstrap replications for the quantile results
    python run_all.py --input path.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import models as m  # noqa: E402

OUT = Path("results")


def fmt(df: pd.DataFrame, cols=("coef", "se")) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def fig_event(es: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(m.PARIS_YEAR + 0.5, color="firebrick", ls="--", lw=0.9)
    ax.errorbar(es["year"], es["coef"], yerr=[es["coef"] - es["lo"], es["hi"] - es["coef"]], fmt="o-", capsize=3,
                color="#1f4e79")
    ax.set_xlabel("Year")
    ax.set_ylabel("Coefficient on baseline carbon intensity x baseline digital payments")
    ax.set_title("Event study around the Paris Agreement (reference year 2015)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_mmqr(q: pd.DataFrame, path: Path) -> None:
    mg = q.attrs["marginal"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for v, c, lab in [("tr_s", "#1f4e79", "TR"), ("tr_dp", "#c55a11", "TR x DF")]:
        s = q[q["variable"] == v].sort_values("tau")
        ax.plot(s["tau"], s["coef"], "o-", color=c, label=lab)
        ax.fill_between(s["tau"], s["lo"], s["hi"], color=c, alpha=0.15)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Quantile of bank Z-score (log)")
    ax.set_ylabel("Coefficient")
    ax.legend()
    ax.set_title("MMQR coefficients", fontsize=10)
    ax = axes[1]
    for lvl, c in [(-1.0, "#7f7f7f"), (0.0, "#1f4e79"), (1.0, "#c55a11")]:
        s = mg[mg["df_level_sd"] == lvl].sort_values("tau")
        ax.plot(s["tau"], s["me"], "o-", color=c, label=f"DF = {lvl:+.0f} s.d.")
        ax.fill_between(s["tau"], s["lo"], s["hi"], color=c, alpha=0.12)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Quantile of bank Z-score (log)")
    ax.set_ylabel("Marginal effect of transition risk")
    ax.legend()
    ax.set_title("Effect of transition risk by digital-finance level", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/panel_raw.csv")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--start", type=int, default=2011)
    ap.add_argument("--end", type=int, default=2021)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    global OUT
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(a.input)
    d = m.prepare(raw, a.start, a.end)
    d = d.dropna(subset=["lnz", "tr"])  # require outcome and exposure
    print(f"Prepared panel: {len(d)} rows, {d['iso3'].nunique()} economies, {a.start}-{a.end}")

    summary = [f"# Results summary\n\nSample: {len(d)} country-years, {d['iso3'].nunique()} economies, {a.start}-{a.end}.\n"]

    t1 = m.descriptives(d)
    t1.to_csv(OUT / "table1_descriptives.csv", index=False)
    summary.append("## Table 1. Descriptive statistics\n\n" + fmt(t1))

    t2 = m.fe_table(d)
    t2.to_csv(OUT / "table2_fixed_effects.csv", index=False)
    summary.append("## Table 2. Two-way fixed effects (cluster-robust by country)\n\n" + fmt(t2))

    t3, _ = m.paris_dd(d)
    obs, perm_p = m.permutation_p(d, reps=a.perms)
    plc = m.placebo_year(d)
    t3 = pd.concat([t3, plc], ignore_index=True)
    t3["randomisation_p_(post_trdp)"] = [perm_p if v == "post_trdp" and mod_ == "Paris triple-difference" else float("nan")
                                         for v, mod_ in zip(t3["variable"], t3["model"])]
    t3.to_csv(OUT / "table3_paris_triple_difference.csv", index=False)
    summary.append("## Table 3. Paris Agreement triple-difference and placebo\n\n" + fmt(t3))

    es = m.event_study(d)
    es.to_csv(OUT / "event_study_coefficients.csv", index=False)
    fig_event(es, OUT / "fig1_event_study.png")
    summary.append(f"Pre-Paris joint test (all pre-2015 event-study coefficients = 0): p = {es.attrs.get('pretrend_p', float('nan')):.3f}\n")

    xv = ["tr_s", "dp_s", "tr_dp"] + m.CTRL
    q = m.mmqr_boot(d, "lnz", xv, boot=a.boot)
    q.to_csv(OUT / "table4_mmqr.csv", index=False)
    q.attrs["marginal"].to_csv(OUT / "table4b_mmqr_marginal_effects.csv", index=False)
    fig_mmqr(q, OUT / "fig2_mmqr.png")
    keep = q[q["variable"].isin(["tr_s", "dp_s", "tr_dp"])].sort_values(["variable", "tau"])
    summary.append("## Table 4. Method-of-moments quantile regression (bootstrap SEs)\n\n" + fmt(keep))

    t5 = m.heterogeneity(d)
    t5.to_csv(OUT / "table5_heterogeneity.csv", index=False)
    summary.append("## Table 5. Heterogeneity\n\n" + fmt(t5))

    t6 = m.robustness(d)
    t6.to_csv(OUT / "table6_robustness.csv", index=False)
    summary.append("## Table 6. Robustness (coefficient on TR x DF unless stated)\n\n" + fmt(t6))

    (OUT / "summary.md").write_text("\n\n".join(summary))
    print(f"Done. Tables and figures are in {OUT}/ (see summary.md).")


if __name__ == "__main__":
    main()
