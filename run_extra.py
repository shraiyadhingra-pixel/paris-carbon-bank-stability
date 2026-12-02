"""Reviewer-driven checks (Table P8). Quick to run: no bootstrap.

Usage (Command Prompt, inside the project folder, venv active):
    python run_extra.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import models as m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/panel_raw.csv")
    ap.add_argument("--start", type=int, default=2011)
    ap.add_argument("--end", type=int, default=2021)
    ap.add_argument("--out", default="results_paris")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = m.prepare(pd.read_csv(a.input), a.start, a.end).dropna(subset=["lnz", "tr"])
    t = m.paris_extra(d)
    t.to_csv(out / "tableP8_reviewer_checks.csv", index=False)
    cols = ["model", "coef", "se", "p", "n_obs", "n_countries"]
    print(t[cols].round(3).to_string(index=False))
    print(f"\nSaved {out / 'tableP8_reviewer_checks.csv'}")


if __name__ == "__main__":
    main()
