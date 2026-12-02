"""Primary analysis: the effect of the Paris Agreement on banking stability by baseline carbon intensity.

Usage:
    python run_paris.py                          # quick settings
    python run_paris.py --boot 500 --perms 500   # final settings for the paper
Writes tables and figures to results_paris/ and a readable summary.md.

Specification (fixed before looking at further results): see models.MAIN_X, specification (2) in Table P1.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import models as m  # noqa: E402


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def fig_event(es: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(m.PARIS_YEAR + 0.5, color="firebrick", ls="--", lw=0.9)
    ax.errorbar(es["year"], es["coef"], yerr=[es["coef"] - es["lo"], es["hi"] - es["coef"]], fmt="o-", capsize=3,
                color="#1f4e79")
    ax.set_xlabel("Year")
    ax.set_ylabel("Coefficient on baseline carbon intensity")
    ax.set_title("Bank stability and baseline carbon intensity, by year (reference 2015)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_mmqr(q: pd.DataFrame, path: Path) -> None:
    s = q[q["variable"] == "post_tr"].sort_values("tau")
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(s["tau"], s["coef"], "o-", color="#1f4e79")
    ax.fill_between(s["tau"], s["lo"], s["hi"], color="#1f4e79", alpha=0.15)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Quantile of bank Z-score (log)")
    ax.set_ylabel("Post-Paris effect of baseline carbon intensity")
    ax.set_title("Quantile effects (method of moments)", fontsize=10)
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
    ap.add_argument("--out", default="results_paris")
    ap.add_argument("--focus-region", default="ECS", help="region code for Table P7 (World Bank code)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = m.prepare(pd.read_csv(a.input), a.start, a.end).dropna(subset=["lnz", "tr"])
    n_c = d["iso3"].nunique()
    print(f"Prepared panel: {len(d)} rows, {n_c} economies, {a.start}-{a.end}")
    parts = [f"# Post-Paris transition-risk effect: results summary\n\nSample: {len(d)} country-years, {n_c} economies, "
             f"{a.start}-{a.end}. Bootstrap replications: {a.boot}. Permutations: {a.perms}.\n"]

    t1 = m.paris_main(d)
    obs, perm_p = m.permutation_main(d, reps=a.perms)
    t1["randomisation_p"] = [perm_p if "(2)" in s else float("nan") for s in t1["model"]]
    t1.to_csv(out / "tableP1_main.csv", index=False)
    parts.append("## Table P1. Post x baseline carbon intensity (log Z-score)\n\n" + md(t1))

    es = m.event_study_tr(d)
    es.to_csv(out / "tableP2_event_study.csv", index=False)
    fig_event(es, out / "figP1_event_study.png")
    parts.append("## Table P2. Event study (reference year 2015)\n\n" + md(es) +
                 f"\n\nJoint test, all pre-2015 coefficients = 0: p = {es.attrs.get('pretrend_p', float('nan')):.3f}\n"
                 f"Joint test, all post-2015 coefficients = 0: p = {es.attrs.get('posttrend_p', float('nan')):.3f}\n")

    plc = m.placebo_main(d)
    plc.to_csv(out / "tableP3_placebo.csv", index=False)
    parts.append("## Table P3. Placebo event dates (2011-2015 only)\n\n" + md(plc))

    rob, loo = m.robustness_main(d)
    rob.to_csv(out / "tableP4_robustness.csv", index=False)
    loo.to_csv(out / "tableP4b_leave_one_region_out.csv", index=False)
    parts.append("## Table P4. Robustness\n\n" + md(rob) + "\n\n### Leave-one-region-out\n\n" + (md(loo) if len(loo) else "n/a"))

    het = m.heterogeneity_main(d)
    het.to_csv(out / "tableP5_heterogeneity.csv", index=False)
    parts.append("## Table P5. Heterogeneity (secondary)\n\n" + md(het))

    reg = m.region_split(d, focus=a.focus_region)
    reg.to_csv(out / "tableP7_region_split.csv", index=False)
    parts.append(f"## Table P7. Is the effect concentrated in {a.focus_region}? (exploratory; region chosen after seeing Table P4)\n\n" + md(reg))

    q = m.mmqr_boot(d, "lnz", m.MAIN_X, boot=a.boot)
    q.to_csv(out / "tableP6_mmqr.csv", index=False)
    fig_mmqr(q, out / "figP2_mmqr.png")
    keep = q[q["variable"] == "post_tr"].sort_values("tau")
    ns = q.attrs.get("neg_scale_share", float("nan"))
    pd.DataFrame({"neg_scale_share": [ns]}).to_csv(out / "tableP6b_nonpositive_scale_share.csv", index=False)
    parts.append("## Table P6. Quantile regression, coefficient on Post x baseline carbon intensity\n\n" + md(keep) +
                 f"\n\nShare of observations with a non-positive fitted scale (set to a small positive value): {ns:.3f}. "
                 "A share above about 5% means the quantile results should be treated with caution.")

    (out / "summary.md").write_text("\n\n".join(parts))
    print(f"Done. Tables and figures are in {out}/ (see summary.md).")


if __name__ == "__main__":
    main()
