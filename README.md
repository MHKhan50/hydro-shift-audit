# hydro-shift-audit

**Question.** A river-flow forecaster trained on the past is usually deployed for years without retraining. As rivers change, how much does it lose, and how much does yearly retraining win back?

**Status:** first full run done (72 gauges, December 2026).

## Design
- **Data:** daily mean discharge (USGS NWIS, parameter 00060) for stream gauges with near-complete records from 1985 to 2024, four gauges per state in 18 states, run as three regions (east, central, west).
- **Task:** forecast log flow 1 and 7 days ahead from the last seven days, the 30-day mean and the season.
- **Models:** persistence, day-of-year climatology, ridge regression and gradient boosting, each as one model across all gauges (flow standardised per gauge from training years).
- **Schemes:** *frozen*, trained once on 1985-1999 and used for every year from 2000 to 2024; *retrained*, refitted each year on the 15 years before it.
- **Metric:** Nash-Sutcliffe efficiency on log flow per gauge and year; differences paired by gauge with 95% bootstrap intervals over gauges.

## Results
72 gauges in 18 states, 2000-2024 scored year by year. Means of per-gauge differences with 95% bootstrap intervals over gauges; full numbers in `results/pooled_summary.json`.

| | 1 day ahead | 7 days ahead |
|---|---|---|
| Median NSE, boosting frozen on 1985-99 | 0.93 | 0.55 |
| Boosting minus persistence | +0.013 (+0.002 to +0.024) | +0.115 (+0.085 to +0.147) |
| Frozen boosting, 2020-24 minus 2000-04 | +0.008 (−0.013 to +0.027) | +0.025 (−0.073 to +0.093) |
| Retrained minus frozen boosting, 2020-24 | +0.007 (+0.001 to +0.016) | +0.033 (+0.003 to +0.087) |
| Retrained minus frozen ridge, 2020-24 | +0.002 (0.000 to +0.005) | +0.024 (0.000 to +0.069) |

![Median skill by year](results/skill_by_year.png)

1. **Models frozen on 1985-1999 had not decayed by the 2020s.** Their skill in 2020-24 was no lower than in 2000-04 at either horizon; year-to-year swings (dry and wet years) are far larger than any trend.
2. **Retraining every year gains little.** About 0.003 to 0.007 NSE a day ahead and 0.03 a week ahead, and the week-ahead gain comes from a minority of gauges (positive at 60% of them; mostly central and western rivers).
3. **The learned models matter at a week, not a day.** A day ahead, yesterday's flow is almost as good (NSE 0.93); a week ahead, boosting beats persistence by 0.115 NSE at 83% of gauges.
4. **Mean flow barely moved.** Average log flow after 2010 differs from 1985-1999 by less than 0.04 in every region, with intervals spanning zero, which is consistent with the lack of decay.

Five gauges have names that point to dams, canals or powerhouses (rule in `pooled.py`). Without them (67 gauges) every number above changes by less than 0.004, so they do not drive the result.

## Limitations
- Gauges are chosen by record length, not from a list of natural (reference) catchments.
- Inputs are past flow and season only; no rain, snow or temperature, which is where real forecasters gain most.
- Fifteen-year training windows and one gradient-boosting setting; no tuning.
- NSE on log flow weights low flows; peak-flow skill could behave differently.

## Run
```bash
pip install numpy pandas scikit-learn requests pytest
python -m pytest -q tests
python hydro_shift.py --region east     # also: central, west
python pooled.py && python figure.py      # pooled intervals and figure
```
Kaggle (CPU, Internet on): `notebooks/hydro_shift_{east,central,west}_cpu.ipynb`, each self-contained.

## Data
USGS water data are public domain. Gauges are chosen by rule from the NWIS site catalogue (see `sites_used.csv` in each results folder); no data are stored in this repository.

## Licence
MIT.
