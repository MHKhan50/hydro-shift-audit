"""Build the public dataset "hydro-shift-forecast-skill" from the result files in this repository.

Per-site, per-year forecast skill for every model and scheme in the paper, so the results can be re-analysed
without re-running the forecasts:

    camels/site_year_scores.csv.gz          602 CAMELS basins, frozen and yearly retrained, 1996-2014 (main run)
    camels/window5_site_year_scores.csv.gz  the same with a 5-year retraining window
    camels/rain_forecast_error.csv.gz       frozen models with a perfect or noisy rain forecast (sd 0, 0.5, 1, 2)
    usgs/site_year_scores.csv.gz            187 USGS gauges with point weather, frozen and retrained, 2000-2024
    usgs/window5_site_year_scores.csv.gz    the same with a 5-year retraining window
    usgs/gauges.csv                         gauge name, location, state, region and regulation flag
    summaries/*.json                        the summary files behind the paper's tables

    python dataset/build_dataset.py          # writes dataset/hydro-shift-forecast-skill/
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "hydro-shift-forecast-skill"
REGIONS = ("east_weather", "central_weather", "west_weather", "south_weather")
RAIN = {0.0: "results_camels_rain00", 0.5: "results_camels_rain05", 1.0: "results_camels_rain10",
        2.0: "results_camels_rain20"}


def camels(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"site": str})
    d["site"] = d.site.str.zfill(8)          # CAMELS gauge ids are 8 digits with a leading zero
    return d


def usgs(root: Path, name: str, keep: set) -> pd.DataFrame:
    parts = []
    for reg in REGIONS:
        f = root / reg / name
        r = pd.read_csv(f, dtype={"site": str})
        r.insert(1, "region", reg.replace("_weather", ""))
        parts.append(r)
    d = pd.concat(parts, ignore_index=True)
    return d[d.site.isin(keep)].reset_index(drop=True)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("camels", "usgs", "summaries"):
        (OUT / sub).mkdir(parents=True)

    # CAMELS
    main_run = camels(ROOT / "results_camels" / "site_year_scores.csv.gz")
    main_run.to_csv(OUT / "camels" / "site_year_scores.csv.gz", index=False)
    w5 = camels(ROOT / "results_camels_w5" / "site_year_scores.csv.gz")
    w5.to_csv(OUT / "camels" / "window5_site_year_scores.csv.gz", index=False)
    rain = []
    for sd, d in RAIN.items():
        r = camels(ROOT / d / "site_year_scores.csv.gz")
        r.insert(0, "rain_error_sd", sd)
        rain.append(r)
    rain = pd.concat(rain, ignore_index=True)
    rain.to_csv(OUT / "camels" / "rain_forecast_error.csv.gz", index=False)

    # USGS: the 187 gauges of the paper (four listed under the wrong state are left out, as in pooled_weather.py)
    sites = pd.concat([pd.read_csv(ROOT / "results_x8" / reg / "sites_used.csv", dtype={"site_no": str})
                       .assign(region=reg.replace("_weather", "")) for reg in REGIONS], ignore_index=True)
    bad = sites.station_nm.str.contains(r"Alberta|International Boundary|, AZ", case=False)
    sites["regulated_by_name"] = sites.station_nm.str.contains(
        r"CANAL|\bPH\b|POWERHOUSE|REGULATING|\bDAM\b|RESERVOIR|TOTAL FLOW", case=False, regex=True)
    sites = sites[~bad].rename(columns={"site_no": "site", "station_nm": "name", "dec_lat_va": "lat",
                                        "dec_long_va": "lon"}).reset_index(drop=True)
    keep = set(sites.site)
    sites.to_csv(OUT / "usgs" / "gauges.csv", index=False)
    u = usgs(ROOT / "results_x8", "site_year_scores.csv", keep)
    u.to_csv(OUT / "usgs" / "site_year_scores.csv.gz", index=False)
    u5 = usgs(ROOT / "results_w5", "site_year_scores.csv", keep)
    u5.to_csv(OUT / "usgs" / "window5_site_year_scores.csv.gz", index=False)

    for src, dst in [("results_camels/summary.json", "camels_main.json"),
                     ("results_camels/rain_vs_retraining.json", "camels_rain_vs_retraining.json"),
                     ("results_x8/pooled_summary.json", "usgs_main.json"),
                     ("results_w5/pooled_summary.json", "usgs_window5.json")]:
        shutil.copy(ROOT / src, OUT / "summaries" / dst)

    stats = {"camels_basins": int(main_run.site.nunique()), "camels_rows": len(main_run),
             "camels_window5_rows": len(w5), "rain_rows": len(rain),
             "usgs_gauges": int(u.site.nunique()), "usgs_rows": len(u), "usgs_window5_rows": len(u5),
             "usgs_window5_gauges": int(u5.site.nunique())}
    card = (ROOT / "dataset" / "CARD.md").read_text()
    for k, v in stats.items():
        card = card.replace("{" + k + "}", f"{v:,}")
    (OUT / "README.md").write_text(card)
    meta = json.loads((ROOT / "dataset" / "kaggle-metadata.json").read_text())
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
