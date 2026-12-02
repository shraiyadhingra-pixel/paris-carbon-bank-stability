"""Software test for the post-Paris primary analysis, on simulated data with known effects. Run: python test_paris.py"""
from __future__ import annotations

import time

import models as m
import simulate as s


def main() -> None:
    t0 = time.time()
    d = m.prepare(s.make(seed=2, mode="dd")).dropna(subset=["lnz", "tr"])
    t1 = m.paris_main(d).set_index("model")
    print(t1[["variable", "coef", "se", "p", "n_obs"]].round(3).to_string())
    prim = t1.loc["(2) Primary: + baseline controls x Post"]
    true = s.TRUE_DD["post_tr"]
    print(f"\nPrimary post x TR: est {prim['coef']:+.3f} true {true:+.3f} se {prim['se']:.3f}")
    assert abs(prim["coef"] - true) < 3 * prim["se"], "post x TR not recovered"
    assert t1.loc["(3) Region x year effects", "coef"] < 0 and t1.loc["(5) Binary: above-median baseline carbon intensity", "coef"] < 0

    es = m.event_study_tr(d)
    print(f"Event study: pre-trend p {es.attrs['pretrend_p']:.3f}, post p {es.attrs['posttrend_p']:.3f}")
    assert es.attrs["pretrend_p"] > 0.01, "pre-trend test rejects strongly in a design with no pre-trends"
    assert es.attrs["posttrend_p"] < 0.05, "post-period effects should be detected"
    assert es[es["year"] > m.PARIS_YEAR]["coef"].mean() < 0, "post-Paris coefficients should be negative"

    plc = m.placebo_main(d)
    print(plc[["model", "coef", "se", "p"]].round(3).to_string(index=False))
    assert (plc["p"] > 0.01).all(), "placebo rejects"

    obs, pp = m.permutation_main(d, reps=60)
    print(f"Randomisation: obs {obs:+.3f}, p {pp:.3f}")
    assert pp < 0.1

    rob, loo = m.robustness_main(d)
    print(f"Robustness rows {len(rob)}, leave-one-region-out rows {len(loo)}")
    assert len(rob) >= 10 and len(loo) >= 4
    # region split: plant an effect only in one region and check it is detected there and the difference is positive
    dr = m.prepare(s.make(seed=4, mode="dd")).dropna(subset=["lnz", "tr"]).copy()
    dr["lnz"] = dr["lnz"] - 0.12 * dr["post"] * dr["tr_b_s"] * (dr["region"] == "ECA")
    rs = m.region_split(dr, focus="ECA").set_index("model")
    print(rs[["variable", "coef", "se", "p"]].round(3).to_string())
    only = rs.loc["ECA only"]
    assert only["coef"] < -0.08 and only["p"] < 0.05, "regional effect not found in the focus region"
    diff = rs[rs["variable"] == "post_tr_focus"].iloc[0]
    assert diff["coef"] < 0 and abs(diff["coef"] - (-0.12)) < 3 * diff["se"], "difference term not recovered"
    het = m.heterogeneity_main(d)
    assert "All" in set(het["model"])
    q = m.mmqr_boot(d, "lnz", m.MAIN_X, taus=(0.1, 0.5, 0.9), boot=25)
    pt = q[q["variable"] == "post_tr"].set_index("tau")["coef"]
    print("MMQR post_tr:", pt.round(3).to_dict())
    assert abs(pt[0.5] - true) < 0.05

    # true null: no Paris effect planted
    dn = m.prepare(s.make(seed=3, mode="dd", effect=0.0)).dropna(subset=["lnz", "tr"])
    tn = m.paris_main(dn).set_index("model").loc["(2) Primary: + baseline controls x Post"]
    print(f"Null world: est {tn['coef']:+.3f}, p {tn['p']:.3f}")
    assert tn["p"] > 0.01
    print(f"\nALL CHECKS PASSED in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
