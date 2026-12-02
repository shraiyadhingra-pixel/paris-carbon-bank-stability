# Replication materials: carbon intensity and banking stability after the Paris Agreement

Code, analysis panel and result tables for the paper *Carbon Intensity and Banking Stability after the Paris Agreement:
Cross-Country Evidence and the Role of Digital Finance* (Arora, 2027; IRCABF 2027, IIM Bodh Gaya).

## Contents

| Path | What it is |
|---|---|
| `build_data.py`, `fetch_rq.py` | Download the World Bank and Our World in Data series and build the panel |
| `data/panel_raw.csv` | The analysis panel used in the paper (country-year, 2010-2023 columns; the models use 2011-2021) |
| `models.py` | Estimators: two-way fixed effects, event study, placebo dates, randomisation inference, MMQR, Table P8 checks |
| `run_paris.py`, `run_extra.py` | Main post-Paris analysis and the control-structure checks |
| `run_all.py` | Older descriptive and fixed-effects run |
| `simulate.py`, `test_paris.py`, `test_pipeline.py` | Software tests on simulated data (they check the code, not the real data) |
| `results_paris/` | Output tables (CSV) and `summary.md` from the real-data run |

## Data sources

Bank Z-score (GFDD.SI.01), GDP per capita, GDP growth, inflation, domestic credit, trade, fossil-fuel rents, regulatory quality
(Worldwide Governance Indicators) and Global Findex digital payments are from the World Bank. CO2 emissions are from the Global
Carbon Project as processed by Our World in Data. `data/panel_raw.csv` is a derived panel of these series; please cite the original
sources (see the paper's reference list) and check their terms of use before reuse.

## Licence and citation

Code: MIT licence (see `LICENSE`). Data in `data/` stay under the terms of their original providers.
To cite, use `CITATION.cff` (GitHub shows a "Cite this repository" button) or the DOI shown on the Zenodo record once it exists.

---

# Replication pipeline: digital finance, climate transition risk and banking stability

## Run order (Windows, Command Prompt)

```
cd C:\Users\ASUS\OneDrive\Desktop\IRCABF
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python build_data.py                          # downloads the data -> data\panel_raw.csv (needs internet)
python test_paris.py                          # optional: software test on simulated data
python run_paris.py --boot 500 --perms 500    # main paper results -> results_paris\ (Tables P1-P7, figures, summary.md)
python run_extra.py                           # reviewer checks -> results_paris\tableP8_reviewer_checks.csv
```

`run_all.py` is the older descriptive and fixed-effects run (Tables 1-2). `fetch_rq.py` is a helper that build_data.py uses for regulatory quality.
If an API call fails, save the series as `data/raw/<alias>.csv` (columns `iso3, year, value`) and re-run `build_data.py`.

## Things to check on the first real run (not yet verified)

1. `build_data.py` picks the Findex digital-payments series at run time (`wb.series.list(q='digital payment', db=28)`).
   Print which series code was chosen and confirm it is the share of adults making or receiving a digital payment.
2. The Z-score code `GFDD.SI.01` (database 32) must return values for roughly 150 economies. Check coverage by year.
3. Findex digital-payment waves are 2014, 2017, 2021 and 2024 (series g20.any; run `python build_data.py --findex g20.any`). The panel interpolates linearly between waves and uses the 2014 wave
   as the pre-determined baseline. The wave-only robustness check in Table 6 guards against interpolation artefacts.
4. The sample window is 2011 to 2021 (the Z-score series ends in 2021). Digital payments start with the 2014 Findex wave, so the models with time-varying digital finance use 2014 to 2021.

## What the simulation test shows (and what it does not)

Recovered within sampling error: the TR and TR x DF fixed-effects coefficients, the MMQR location-scale heterogeneity
(noisier in the upper tail), the Paris triple-difference and its event study, and a true null (p about 0.05, not rejected at 1%).
The clustered pre-trend Wald test, corrected with the F form, rejected in about 10% of 40 null simulations at the 5% level,
so treat a pre-trend p-value between 0.05 and 0.10 as weak evidence only.
This shows the code does what the equations say. It says nothing about the real data.

## System GMM

Not implemented in Python (pydynpd breaks under numpy 2). Use the Stata snippet in the paper (untested):

```stata
xtset id year
xtabond2 lnz L.lnz tr_s dp_s c.tr_s#c.dp_s lngdppc gdpg infl credit trade rq i.year, ///
    gmm(L.lnz, lag(2 4) collapse) iv(tr_s dp_s lngdppc gdpg infl credit trade rq i.year) ///
    robust twostep small
* report AR(2) and Hansen p-values, instrument count must stay below the number of countries
```

## Post-Paris primary analysis (run_paris.py)

After the first run, the paper leads with the post-Paris effect of baseline carbon intensity (no digital-payments data needed, so the sample is larger).

    cd C:\Users\ASUS\OneDrive\Desktop\IRCABF
    venv\Scripts\activate
    python test_paris.py
    python run_paris.py --boot 500 --perms 500   (adds Table P7, the region split for ECS)

Outputs go to results_paris\ (summary.md, tableP1 to tableP6b, figP1_event_study.png, figP2_mmqr.png).
Specification (2) in Table P1 is the primary one and is fixed. Everything else is a check, reported whatever it shows.

## Reviewer-driven checks (Table P8)

After `run_paris.py` has produced `data/panel_raw.csv` and the results, run (takes a few seconds, no bootstrap):

    python run_extra.py

It writes `results_paris/tableP8_reviewer_checks.csv` with: (1b) no baseline controls on the same sample as the primary
model; (2b) primary + Post x baseline fossil rents (oil-price collapse); (2c) primary without GDP growth and inflation;
(2d) both changes together.
