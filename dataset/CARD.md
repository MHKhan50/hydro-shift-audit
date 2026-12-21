---
license: cc-by-4.0
pretty_name: Hydro shift forecast skill (CAMELS and USGS)
language:
- en
tags:
- hydrology
- streamflow
- forecasting
- distribution-shift
- camels
- usgs
size_categories:
- 1M<n<10M
configs:
- config_name: camels_main
  data_files: camels/site_year_scores.csv.gz
- config_name: camels_rain_forecast_error
  data_files: camels/rain_forecast_error.csv.gz
- config_name: camels_window5
  data_files: camels/window5_site_year_scores.csv.gz
- config_name: usgs_main
  data_files: usgs/site_year_scores.csv.gz
- config_name: usgs_window5
  data_files: usgs/window5_site_year_scores.csv.gz
- config_name: usgs_gauges
  data_files: usgs/gauges.csv
---

# Hydro shift forecast skill: frozen versus retrained streamflow models

Per-site, per-year skill of daily streamflow forecasts 1 to 14 days ahead, from the study *Retrain or Wait for Rain?
Frozen and Yearly Retrained Streamflow Forecasts at 187 USGS Gauges and 602 CAMELS Basins*. Every number in the
paper's tables can be recomputed from these files.

- **Code and paper:** https://github.com/MHKhan50/hydro-shift-audit
- **Author:** Muzammal Hussain, independent researcher, Glasgow, United Kingdom (ORCID 0009-0001-2570-5686)

## What is in it

| File | Rows | Content |
|---|---|---|
| `camels/site_year_scores.csv.gz` | {camels_rows} | {camels_basins} CAMELS basins, test years 1996-2014, horizons 1/7/14 days, frozen (trained 1981-1995) and yearly retrained (15-year window) models |
| `camels/window5_site_year_scores.csv.gz` | {camels_window5_rows} | the same, retrained on a 5-year window |
| `camels/rain_forecast_error.csv.gz` | {rain_rows} | frozen models only; the forecast-window rain given to the oracle model carries a log-normal error with sd `rain_error_sd` (0 = observed rain, 0.5, 1.0, 2.0); also NSE on raw flow and Kling-Gupta efficiency |
| `usgs/site_year_scores.csv.gz` | {usgs_rows} | {usgs_gauges} USGS gauges in 24 states with NASA POWER point weather, test years 2000-2024, horizons 1 and 7 days |
| `usgs/window5_site_year_scores.csv.gz` | {usgs_window5_rows} | the same gauges, retrained on a 5-year window, horizons 1/3/7/14 days |
| `usgs/gauges.csv` | {usgs_gauges} | name, latitude, longitude, state, region and whether the name suggests regulation (dam, canal, powerhouse) |
| `summaries/*.json` | | the summary files behind the paper's tables |

## Columns

- `site`: USGS gauge id (8 or more digits, kept as text with its leading zero)
- `region` (USGS only): east, central, west or south
- `year`: test year; `horizon`: days ahead
- `scheme`: `frozen` or `retrained`
- `model`: `persistence`, `climatology`, `ridge`, `gbm` (gradient boosting on past flow), `gbm_wx` (plus past rain
  and temperature), `gbm_wx_oracle` (plus the rain that fell in the forecast window: an upper bound, not a forecast)
- `nse`: Nash-Sutcliffe efficiency on log(1 + flow) for that site and year; `mae`: mean absolute error on log flow
- `nse_raw`, `kge` (rain file only): NSE on flow itself and Kling-Gupta efficiency
- `rain_error_sd` (rain file only): standard deviation of the log-normal rain error (typical factor 1.6, 2.7, 7.4)

## Example

```python
import pandas as pd
d = pd.read_csv("hf://datasets/MHkhan50/hydro-shift-forecast-skill/camels/site_year_scores.csv.gz", dtype={"site": str})
late = d[(d.year >= 2010) & (d.model == "gbm")].groupby(["horizon", "scheme", "site"]).nse.median().unstack("scheme")
print((late.retrained - late.frozen).groupby("horizon").mean())   # retraining gain: about +0.004, +0.042, +0.098
```

## Sources and licence

Derived from CAMELS v1.2 (Newman et al., 2015; Addor et al., 2017; CC BY 4.0), USGS National Water Information
System daily discharge (public domain) and NASA POWER daily weather (free to use). No raw flow or weather series are
included, only forecast scores. This dataset is released under CC BY 4.0: please cite the paper and the sources above.

## Citation

```bibtex
@misc{hussain2026hydroshiftforecastskill,
  author       = {Hussain, Muzammal},
  title        = {Hydro shift forecast skill (CAMELS and USGS)},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/MHkhan50/hydro-shift-forecast-skill}}
}
```

## Author

Muzammal Hussain, software engineer, data scientist and AI researcher, Glasgow, United Kingdom. ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686) · [masmatixinnovations.co.uk/muzammal-hussain.html](https://masmatixinnovations.co.uk/muzammal-hussain.html)
