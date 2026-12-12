# hydro-shift-audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25127353.svg)](https://doi.org/10.5281/zenodo.25127353)

**Question.** A river-flow forecaster trained on the past is usually deployed for years without retraining. As rivers change, how much does it lose, and how much does yearly retraining win back?

**Status:** main run done (187 gauges with weather, December 2026).

## Design
- **Data:** daily mean discharge (USGS NWIS, parameter 00060) for stream gauges with near-complete records from 1985 to 2024, four gauges per state in 18 states, run as three regions (east, central, west).
- **Task:** forecast log flow 1 and 7 days ahead from the last seven days, the 30-day mean and the season.
- **Models:** persistence, day-of-year climatology, ridge regression and gradient boosting, each as one model across all gauges (flow standardised per gauge from training years).
- **Schemes:** *frozen*, trained once on 1985-1999 and used for every year from 2000 to 2024; *retrained*, refitted each year on the 15 years before it.
- **Metric:** Nash-Sutcliffe efficiency on log flow per gauge and year; differences paired by gauge with 95% bootstrap intervals over gauges.

## Main run: rain and temperature, 187 gauges
Eight gauges per state in 24 states, with daily rain and temperature from NASA POWER (`--weather --per-state 8`, notebooks `*_weather_x8_cpu.ipynb`). Four gauges the catalogue listed under the wrong state (two in Alberta, one in Arizona, one on the Canadian border) are left out, which leaves 187. Means of per-gauge differences with 95% bootstrap intervals; `results_x8/pooled_summary.json` (`python pooled_weather.py`).

| | 1 day ahead | 7 days ahead |
|---|---|---|
| Median NSE: persistence / boosting / + past weather / + observed future rain | 0.894 / 0.906 / 0.928 / 0.937 | 0.416 / 0.505 / 0.528 / 0.742 |
| Past weather minus flow-only boosting | +0.020 (+0.015 to +0.024) | +0.013 (+0.010 to +0.017) |
| Observed future rain minus past weather (upper bound) | +0.010 (+0.008 to +0.013) | **+0.182 (+0.163 to +0.202)** |
| Frozen weather model, 2020-24 minus 2000-04 | −0.010 (−0.034 to +0.011) | +0.028 (−0.038 to +0.091) |
| Retrained minus frozen weather model, 2020-24 | +0.010 (+0.003 to +0.021) | +0.040 (+0.011 to +0.083) |

- **Still no decay.** With weather inputs too, models frozen on 1985-1999 score as well in 2020-24 as in 2000-04.
- **Retraining helps a little, and at barely more than half of gauges.** The mean gain is positive but is positive at only 53-63% of gauges; the median gauge gains almost nothing.
- **A week ahead, the missing piece is the rain forecast.** Knowing the rain that will actually fall adds 0.18 NSE (positive at 92% of gauges); past weather adds only 0.013. Better rainfall forecasts, not retraining, are where the gain is.
- Without the 11 gauges named after dams, canals or powerhouses (176 left), every number moves by less than 0.01.

### Sensitivity: retraining on only the last 5 years
Same 187 gauges, retraining window 5 years instead of 15, horizons 1, 3, 7 and 14 days (`notebooks/*_window5_cpu.ipynb`, `results_w5/pooled_summary.json`). Weather model, retrained minus frozen, all test years:

| Horizon | 1 day | 3 days | 7 days | 14 days |
|---|---|---|---|---|
| 5-year retraining minus frozen | −0.001 (−0.004 to +0.002) | −0.010 (−0.014 to −0.006) | −0.018 (−0.024 to −0.011) | −0.023 (−0.032 to −0.012) |
| Gauges where retraining helped | 30% | 18% | 18% | 21% |
| Observed future rain minus past weather | +0.010 | +0.099 | +0.182 | +0.219 |

- **Chasing recency hurts.** A model refitted every year on the last five years is worse than the one frozen on 1985-1999 at four of five gauges for forecasts of 3 days or more: fifteen old years beat five recent ones.
- **The value of a rain forecast grows with the horizon**, from 0.01 NSE a day ahead to 0.22 two weeks ahead.

## CAMELS: 602 near-natural basins with basin-mean weather

The same design on CAMELS v1.2 (Newman et al., 2015; Addor et al., 2017; CC BY 4.0): HCDN-2009 basins with little
regulation, daily USGS flow and Daymet weather averaged over each basin, 1980-2014. 602 of 671 basins had flow on at
least 90% of days. Frozen models trained on 1981-1995; retrained models refitted each test year on the 15 years before
it; test years 1996-2014. `camels_study.py`, notebook `notebooks/hydro_camels_cpu.ipynb` (Kaggle CPU, about 3 hours;
the archive is downloaded at run time and not stored). In `summary.json` the drift and retraining keys keep the main
run's names (`..._2020s`, `..._2000_04`); here they mean 2010-2014 and 1996-2000.

![Median NSE by horizon and the gains from retraining, past weather and observed rain](results_camels/camels.png)

| Horizon | Persistence | Boosting | + past weather | + observed rain ahead | Retraining gain, 2010-14 [95% CI] (basins improved) |
|---|---|---|---|---|---|
| 1 day | 0.844 | 0.864 | 0.866 | 0.922 | +0.004 [+0.001, +0.007] (54%) |
| 7 days | 0.238 | 0.426 | 0.434 | 0.711 | +0.042 [+0.018, +0.077] (55%) |
| 14 days | 0.002 | 0.302 | 0.325 | 0.601 | +0.098 [+0.039, +0.183] (58%) |

Median NSE of the retrained models; gains are means over basins of paired differences.

1. **The main run's pattern holds in near-natural basins.** Knowing the rain in the forecast window is worth far more
   than anything else: +0.06, +0.24 and +0.26 NSE at 1, 7 and 14 days (positive in 79-98% of basins). Past rain and
   temperature add only +0.002 to +0.026.
2. **Retraining helps on average but not in most places.** At 7 and 14 days the mean gain is real (+0.04, +0.10) but
   it improves only 55-58% of basins; the median model is almost unchanged (0.423 vs 0.426 at 7 days). A few basins
   gain a lot. With dams and diversions largely absent, this is change in climate and land, not in management.
3. **Skill drifted down slightly.** All models scored a little lower in 2010-2014 than in 1996-2000 (boosting at 1 day:
   -0.013 NSE), and mean log flow was lower after 2005 than before 1996 (-0.024, 95% CI -0.037 to -0.011).

### CAMELS sensitivity: retraining on only the last 5 years

Same 602 basins, each retrained model fitted on the 5 years before its test year instead of 15
(`results_camels_w5/`, about 1 hour on a Kaggle CPU).

| Horizon | Frozen (1981-95) | Retrained, 15 years | Retrained, 5 years | 5-year gain over frozen, 2010-14 [95% CI] (basins improved) |
|---|---|---|---|---|
| 1 day | 0.862 | 0.864 | 0.858 | +0.000 [-0.002, +0.003] (32%) |
| 7 days | 0.423 | 0.426 | 0.413 | +0.032 [+0.005, +0.070] (45%) |
| 14 days | 0.300 | 0.302 | 0.280 | +0.081 [+0.012, +0.178] (44%) |

Median NSE of boosting (flow only). A 5-year window scored below both the frozen model and the 15-year window at every
horizon, and improved fewer than half of the basins; its small positive mean comes from a minority of basins with large
gains. As in the main run, a short window trades away more data than it gains in recency.

## First run: flow only, 72 gauges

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
2. **Retraining every year gains little.** About 0.003 to 0.007 NSE a day ahead and 0.03 a week ahead, and the week-ahead gain is concentrated in a subset of gauges (positive at 60% of them; mostly central and western rivers).
3. **The learned models matter at a week, not a day.** A day ahead, yesterday's flow is almost as good (NSE 0.93); a week ahead, boosting beats persistence by 0.115 NSE at 83% of gauges.
4. **Mean flow barely moved.** Average log flow after 2010 differs from 1985-1999 by less than 0.04 in every region, with intervals spanning zero, which is consistent with the lack of decay.

Five gauges have names that point to dams, canals or powerhouses (rule in `pooled.py`). Without them (67 gauges) every number above changes by less than 0.005, so they do not drive the result.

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
