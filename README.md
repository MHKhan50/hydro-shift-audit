# hydro-shift-audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25127352.svg)](https://doi.org/10.5281/zenodo.25127352)

**Question.** A river-flow forecaster trained on the past is usually deployed for years without retraining. As rivers change, how much does it lose, and how much does yearly retraining win back?

**Status:** complete (December 2026). Paper: [`paper/main.pdf`](paper/main.pdf), *Retrain or Wait for Rain?*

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
   than anything else: +0.06, +0.23 and +0.24 NSE over past weather at 1, 7 and 14 days (positive in 75-91% of basins). Past rain and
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

### CAMELS sensitivity: window length, boosting size and a peak-weighted score

Four more runs on the same 602 basins, each changing one thing (`results_camels_w10/`, `results_camels_gbm_small/`,
`results_camels_gbm_large/`, `results_camels_raw/`; notebooks `notebooks/hydro_camels_{w10,gbm_small,gbm_large,peakflow}_cpu.ipynb`;
figure by `python camels_sensitivity_figure.py`). Small boosting: 150 trees, 15 leaves; default: 300 trees, 31 leaves;
large: 600 trees, 63 leaves. "NSE on flow" scores the same forecasts on flow itself instead of log flow, which gives
floods far more weight.

![Retraining gain under each sensitivity setting](results_camels/camels_sensitivity.png)

| Setting | Boosting median NSE, retrained (1 / 7 / 14 days) | Retraining gain, 2010-14 [95% CI]: 7 days | 14 days | Basins improved (7 / 14 days) |
|---|---|---|---|---|
| 15-year window, default (main) | 0.864 / 0.426 / 0.302 | +0.042 [+0.018, +0.077] | +0.098 [+0.039, +0.183] | 55% / 58% |
| 10-year window | 0.861 / 0.422 / 0.290 | +0.043 [+0.015, +0.083] | +0.099 [+0.032, +0.198] | 49% / 47% |
| 5-year window | 0.858 / 0.413 / 0.280 | +0.032 [+0.005, +0.070] | +0.081 [+0.012, +0.178] | 45% / 44% |
| Small boosting | 0.863 / 0.425 / 0.302 | +0.060 [+0.026, +0.108] | +0.119 [+0.048, +0.220] | 59% / 58% |
| Large boosting | 0.865 / 0.424 / 0.302 | +0.030 [+0.011, +0.056] | +0.074 [+0.026, +0.142] | 54% / 57% |
| NSE on flow (peaks) | 0.611 / 0.098 / 0.051 | +0.037 [+0.013, +0.072] | +0.088 [+0.029, +0.174] | 49% / 54% |

4. **The conclusions do not rest on one setting.** Under every window length, model size and score, retraining gives a
   small positive mean gain at 7 and 14 days that improves only about half of the basins, and the median model barely
   moves. Boosting size changes the size of the gain (larger models gain less from retraining) but not its sign or spread.
5. **Shorter windows are worse, not better.** 10 years matches 15 on the mean but improves fewer basins (47-49%), and
   5 years is below both. There is no window at which recency beats data.
6. **Floods are much harder, and rain ahead still matters most.** Scored on flow itself, median NSE falls to 0.61, 0.10
   and 0.05 at 1, 7 and 14 days (persistence: 0.52, -0.47, -0.64), and the observed-rain model reaches only 0.72, 0.38
   and 0.26. The retraining gain is about the same as on log flow (+0.04, +0.09), so the low-flow weighting of log NSE
   did not hide a larger or smaller effect of drift on peaks.

### CAMELS: an imperfect rain forecast, and Kling-Gupta efficiency

The observed-rain model above is an upper bound: no forecast knows the rain exactly. Three runs give the same model a
*noisy* rain forecast instead, multiplying the true forecast-window rain by a log-normal error (sd 0.5, 1.0 and 2.0,
i.e. a typical error of a factor of 1.6, 2.7 and 7.4; the mean is unchanged). The error is applied in training and
testing, as it would be for a model trained on archived forecasts. A fourth run scores the main run with the
Kling-Gupta efficiency (KGE) instead of NSE (`results_camels_rain05/`, `_rain10/`, `_rain20/`, `results_camels_kge/`;
notebooks `notebooks/hydro_camels_rain_noise{05,10,20}_cpu.ipynb`, `notebooks/hydro_camels_kge_cpu.ipynb`).

![Value of an imperfect rain forecast against yearly retraining](results_camels/rain_noise.png)

Rain gain = forecast model minus past-weather model; compared with the retraining gain of flow-only boosting on the
same basins and the same years, 2010-2014 (`python camels_rain_gain.py` -> `results_camels/rain_vs_retraining.json`).
The noisy-rain runs fit only the frozen models (`notebooks/hydro_camels_rain_frozen_cpu.ipynb`); a frozen-only rerun
with perfect rain (`results_camels_rain00/`) reproduces the main run's numbers.

| Rain forecast | Rain gain, 7 days [95% CI] | Rain gain, 14 days [95% CI] | Rain minus retraining, median basin, 7 / 14 days (basins where rain wins) |
|---|---|---|---|
| perfect | +0.142 [+0.021, +0.224] | +0.186 [+0.101, +0.245] | +0.238 / +0.217 (86% / 86%) |
| typical error x1.6 | +0.086 [-0.015, +0.155] | +0.099 [+0.023, +0.152] | +0.167 / +0.131 (85% / 84%) |
| typical error x2.7 | +0.057 [+0.001, +0.094] | +0.043 [-0.009, +0.081] | +0.100 / +0.067 (83% / 81%) |
| typical error x7.4 | +0.023 [-0.013, +0.047] | +0.012 [-0.023, +0.037] | +0.046 / +0.023 (79% / 71%) |
| *Yearly retraining* | *+0.042 [+0.018, +0.077]* | *+0.098 [+0.039, +0.183]* | |

7. **For most basins even a poor rain forecast beats retraining; on average it must be fairly good.** Per basin, the
   forecast gains more than retraining at 71-86% of basins at every error level. In mean terms, which retraining's few
   large gains dominate, a factor-2.7 forecast matches retraining a week ahead (+0.057 against +0.042) but two weeks
   ahead only a factor-1.6 forecast does (+0.099 against +0.098); a factor-7.4 forecast is clearly worse at 14 days.
8. **Under KGE, persistence beats boosting.** KGE rewards matching the variability of flow, which a regression model
   smooths. Median KGE of retrained boosting is 0.90, 0.57 and 0.46 at 1, 7 and 14 days against 0.92, 0.62 and 0.50
   for persistence, which it beats at only 5-14% of basins. The rain model is the only one above persistence (0.94,
   0.78, 0.69), and the retraining gain is again small (+0.004, +0.030, +0.056 KGE; 56-67% of basins improved).

### CAMELS: a multi-basin LSTM gives the same answers
One LSTM layer (64 units) reads the last 90 days of flow, rain, temperature and season for all 602 basins at once,
frozen on 1981-1995 and retrained for each of 2010-2014, scored on the same site-days as boosting
(`camels_lstm.py`, notebooks `notebooks/hydro_camels_lstm_*.ipynb`, 11 Kaggle runs; `results_camels_lstm/summary.json`
from `python camels_lstm_summary.py`).

![Rain forecast against retraining, LSTM](results_camels_lstm/rain_vs_retraining_lstm.png)

| | 7 days | 14 days |
|---|---|---|
| Median NSE: LSTM (3 seeds) / larger LSTM / boosting | 0.428-0.431 / 0.435 / 0.438 | 0.314-0.317 / 0.323 / 0.329 |
| Retraining gain, 2010-14 (basins improved) | +0.049 [+0.020, +0.085] (59%) | +0.068 [+0.031, +0.118] (53%) |
| Perfect rain forecast gain, 2010-14 (beats retraining at) | +0.232 [+0.186, +0.268] (92%) | +0.257 [+0.203, +0.306] (91%) |
| Rain forecast wrong by ×2.7 (beats retraining at) | +0.101 [+0.093, +0.109] (85%) | +0.107 [+0.082, +0.137] (84%) |

- The LSTM is as skilful as boosting, not better; a larger network changes median NSE by less than 0.01.
- Retraining again helps on average through a minority of basins (medians below 0.005); rain in the forecast window is worth 4-5 times more, and a forecast wrong by a factor of 2.7 still matches retraining on average.
- At 1 day the result differs: observed rain helps the median basin (+0.034 NSE) but lowers the mean (-0.059) because the LSTM does much worse with it at a few basins.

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
- Weather is observed (NASA POWER at the gauge, Daymet basin means in CAMELS). The observed-rain model is an upper
  bound; the noisy-rain runs replace it with synthetic forecast errors, not real numerical weather predictions.
- Boosting is not tuned per basin; on CAMELS three sizes (150-600 trees) and windows of 5, 10 and 15 years were checked
  and gave the same conclusions.
- Scores are NSE on log flow, checked on CAMELS with NSE on flow itself (which weights floods) and with KGE; no
  flood-event or threshold scores were computed.

## Run
```bash
pip install numpy pandas scikit-learn requests pytest
python -m pytest -q tests
python hydro_shift.py --region east     # also: central, west
python pooled.py && python figure.py      # pooled intervals and figure
```
Kaggle (CPU, Internet on): `notebooks/hydro_shift_{east,central,west}_cpu.ipynb`, each self-contained.

CAMELS (downloads CAMELS v1.2 at run time):
```bash
python camels_study.py --out results_camels                   # boosting, frozen and retrained
python camels_rain_gain.py                                     # rain forecast against retraining
pip install torch && python camels_lstm.py --horizons 7 14     # multi-basin LSTM (GPU used if present)
python camels_lstm_summary.py                                  # LSTM summary next to boosting
python paper/make_figures.py                                   # every figure in the paper
```

## Data

Per-site, per-year scores for every model are published as a dataset: [Hugging Face](https://huggingface.co/datasets/MHkhan50/hydro-shift-forecast-skill) and [Kaggle](https://www.kaggle.com/datasets/muzammalhussain11/hydro-shift-forecast-skill) (CC BY 4.0; build with `python3 dataset/build_dataset.py`).

USGS water data are public domain. Gauges are chosen by rule from the NWIS site catalogue (see `sites_used.csv` in each results folder); no data are stored in this repository.

## Licence
MIT.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
