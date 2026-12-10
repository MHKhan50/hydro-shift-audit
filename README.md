# hydro-shift-audit

**Question.** A river-flow forecaster trained on the past is usually deployed for years without retraining. As rivers change, how much does it lose, and how much does yearly retraining win back?

**Status:** in progress (first runs on Kaggle).

## Design
- **Data:** daily mean discharge (USGS NWIS, parameter 00060) for stream gauges with near-complete records from 1985 to 2024, four gauges per state in 18 states, run as three regions (east, central, west).
- **Task:** forecast log flow 1 and 7 days ahead from the last seven days, the 30-day mean and the season.
- **Models:** persistence, day-of-year climatology, ridge regression and gradient boosting, each as one model across all gauges (flow standardised per gauge from training years).
- **Schemes:** *frozen*, trained once on 1985-1999 and used for every year from 2000 to 2024; *retrained*, refitted each year on the 15 years before it.
- **Metric:** Nash-Sutcliffe efficiency on log flow per gauge and year; differences paired by gauge with 95% bootstrap intervals over gauges.

## Run
```bash
pip install numpy pandas scikit-learn requests pytest
python -m pytest -q tests
python hydro_shift.py --region east     # also: central, west
```
Kaggle (CPU, Internet on): `notebooks/hydro_shift_{east,central,west}_cpu.ipynb`, each self-contained.

## Data
USGS water data are public domain. Gauges are chosen by rule from the NWIS site catalogue (see `sites_used.csv` in each results folder); no data are stored in this repository.

## Licence
MIT.
