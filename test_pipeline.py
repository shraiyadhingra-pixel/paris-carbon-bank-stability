"""Software test: do the estimators recover effects planted in simulated data?  Run: python test_pipeline.py"""
from __future__ import annotations

import time

import numpy as np

import models as m
import simulate as s


def main() -> None:
    t0 = time.time()
    # ---------------- fixed effects + MMQR -----------------
    d = m.prepare(s.make(seed=1, mode="fe"))
    d = d.dropna(subset=["lnz", "tr"])
    fe3 = m.fe_table(d).set_index(["model", "variable"])
    b = fe3.loc[("M3: TR x DF", "tr_s"), "coef"]
    se_b = fe3.loc[("M3: TR x DF", "tr_s"), "se"]
    bi = fe3.loc[("M3: TR x DF", "tr_dp"), "coef"]
    se_i = fe3.loc[("M3: TR x DF", "tr_dp"), "se"]
    print(f"FE   tr_s   est {b:+.3f}   true {s.TRUE_FE['b_tr']:+.3f}   se {se_b:.3f}")
    print(f"FE   tr_dp  est {bi:+.3f}   true {s.TRUE_FE['b_int']:+.3f}   se {se_i:.3f}")
    # sampling error is expected, so test within 3 standard errors rather than a fixed tolerance
    assert abs(b - s.TRUE_FE["b_tr"]) < 3 * se_b, "FE main effect not recovered"
    assert abs(bi - s.TRUE_FE["b_int"]) < 3 * se_i, "FE interaction not recovered"

    xv = ["tr_s", "dp_s", "tr_dp"] + m.CTRL
    q = m.mmqr_boot(d, "lnz", xv, taus=(0.1, 0.5, 0.9), boot=40)
    qq = q.set_index(["variable", "tau"])["coef"]
    for tau, z in [(0.1, -1.2816), (0.5, 0.0), (0.9, 1.2816)]:
        tr_true = s.TRUE_FE["b_tr"] + s.TRUE_FE["scale_tr"] * z
        int_true = s.TRUE_FE["b_int"] + s.TRUE_FE["scale_int"] * z
        print(f"MMQR tau={tau}: tr_s est {qq[('tr_s', tau)]:+.3f} true {tr_true:+.3f} | "
              f"tr_dp est {qq[('tr_dp', tau)]:+.3f} true {int_true:+.3f}")
        assert abs(qq[("tr_s", tau)] - tr_true) < 0.06, f"MMQR tr_s off at tau={tau}"
        assert abs(qq[("tr_dp", tau)] - int_true) < 0.06, f"MMQR tr_dp off at tau={tau}"
    assert qq[("tr_s", 0.1)] < qq[("tr_s", 0.9)], "MMQR should show larger damage in the lower tail"

    het = m.heterogeneity(d)
    assert set(["All", "High-income"]).issubset(set(het["model"]))
    rob = m.robustness(d)
    print(f"Robustness table rows: {len(rob)}")

    # ---------------- Paris triple difference -----------------
    d2 = m.prepare(s.make(seed=2, mode="dd"))
    d2 = d2.dropna(subset=["lnz", "tr"])
    t3, _ = m.paris_dd(d2)
    t3 = t3.set_index("variable")
    print(f"DD   post_trdp est {t3.loc['post_trdp','coef']:+.3f} true {s.TRUE_DD['post_trdp']:+.3f} (se {t3.loc['post_trdp','se']:.3f})")
    print(f"DD   post_tr   est {t3.loc['post_tr','coef']:+.3f} true {s.TRUE_DD['post_tr']:+.3f}")
    assert abs(t3.loc["post_trdp", "coef"] - s.TRUE_DD["post_trdp"]) < 0.04, "DD triple term not recovered"
    assert abs(t3.loc["post_tr", "coef"] - s.TRUE_DD["post_tr"]) < 0.04, "DD TR x post not recovered"
    es = m.event_study(d2)
    pre = es[es["year"] < m.PARIS_YEAR]["coef"].abs().max()
    post = es[es["year"] > m.PARIS_YEAR]["coef"].mean()
    print(f"Event study: max |pre| {pre:.3f}, mean post {post:+.3f}, pre-trend p {es.attrs['pretrend_p']:.3f}")
    # one seed can reject by chance at the nominal rate (simulated size over 40 seeds: about 10% at the 5% level)
    assert es.attrs["pretrend_p"] > 0.01, "pre-trend test rejects strongly in a design with no pre-trends"
    assert post > 0.05, "event study should show a positive post-Paris effect"
    plc = m.placebo_year(d2)
    pp = plc["p"].iloc[0]
    print(f"Placebo event 2013: coef {plc['coef'].iloc[0]:+.3f}, p {pp:.3f}")
    assert pp > 0.01, "placebo should not reject in the simulation"
    obs, pperm = m.permutation_p(d2, reps=60)
    print(f"Randomisation inference: obs {obs:+.3f}, p {pperm:.3f}")
    assert pperm < 0.05, "randomisation test should reject when the effect is real"
    # true null: Paris effects set to zero, the triple term should not be significant
    dn = m.prepare(s.make(seed=3, mode="dd", effect=0.0)).dropna(subset=["lnz", "tr"])
    t3n, _ = m.paris_dd(dn)
    pn = t3n.set_index("variable").loc["post_trdp", "p"]
    print(f"Null world: post_trdp coef {t3n.set_index('variable').loc['post_trdp','coef']:+.3f}, p = {pn:.3f}")
    assert pn > 0.01, "triple term significant in a true null"
    print(f"\nALL CHECKS PASSED in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
