"""The same frozen-vs-retrained question on CAMELS: 671 near-natural US basins with basin-averaged weather.

CAMELS (Newman et al., 2015, HESS 19:209; Addor et al., 2017, HESS 21:5293; CC BY 4.0) gives daily USGS
streamflow and Daymet basin-mean weather for 671 HCDN-2009 basins, 1980-2014. HCDN basins have little regulation
or diversion, so a change in skill reflects climate and land, not dams. The archive (3.2 GB) is read from Zenodo at
run time and not stored.

Design (hydro_shift.py, unchanged models and scoring): frozen model on 1981-1995 vs a model retrained each year on the
15 years before it, test years 1996-2014; horizons 1, 7 and 14 days; persistence, climatology, ridge, boosting,
boosting with past weather, and an oracle that also sees the observed rain in the forecast window (upper bound of a
perfect rain forecast). Weather here is Daymet averaged over each basin, not a point value.
"""
from __future__ import annotations

import argparse, io, json, re, sys, urllib.request, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import hydro_shift as hs

RECORD = "https://zenodo.org/api/records/15529996"
ARCHIVE = "basin_timeseries_v1p2_metForcing_obsFlow.zip"
FLOW_RX = re.compile(r"usgs_streamflow/\d+/(\d{8})_streamflow_qc\.txt$")
WX_RX = re.compile(r"basin_mean_forcing/daymet/\d+/(\d{8})_lump_cida_forcing_leap\.txt$")
CFS_TO_M3S = 0.0283168
GBM = {"default": {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31},
       "small": {"max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 15},
       "large": {"max_iter": 600, "learning_rate": 0.05, "max_leaf_nodes": 63}}


def download(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ARCHIVE
    if not path.exists():
        meta = json.load(urllib.request.urlopen(RECORD, timeout=120))
        f = next(x for x in meta["files"] if x["key"] == ARCHIVE)
        print("downloading", ARCHIVE, round(f["size"] / 1e9, 2), "GB", flush=True)
        urllib.request.urlretrieve(f["links"]["self"], path)
    return path


def read_flow(text: str) -> pd.Series:
    d = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, names=["g", "y", "m", "d", "q", "flag"],
                    dtype={"g": str})
    s = pd.Series(d.q.to_numpy(float), index=pd.to_datetime(dict(year=d.y, month=d.m, day=d.d)))
    return s.where(s >= 0) * CFS_TO_M3S                          # -999 = missing


def read_forcing(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().lower().startswith("year"))
    d = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=r"\s+")
    d.columns = [c.lower() for c in d.columns]
    pcol = next(c for c in d.columns if c.startswith("prcp")); tx = next(c for c in d.columns if c.startswith("tmax"))
    tn = next(c for c in d.columns if c.startswith("tmin")); mcol = next(c for c in d.columns if c.startswith("mnth"))
    idx = pd.to_datetime(dict(year=d.year, month=d[mcol], day=d.day))
    return pd.DataFrame({"precip": d[pcol].to_numpy(float), "tmean": ((d[tx] + d[tn]) / 2).to_numpy(float)}, index=idx)


def load(zpath: Path, max_sites: int | None = None, min_coverage: float = 0.9):
    flows, wx = {}, {}
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        fmap = {m.group(1): n for n in names if (m := FLOW_RX.search(n))}
        wmap = {m.group(1): n for n in names if (m := WX_RX.search(n))}
        gauges = sorted(set(fmap) & set(wmap))[: max_sites or None]
        for g in gauges:
            flows[g] = read_flow(z.read(fmap[g]).decode())
            wx[g] = read_forcing(z.read(wmap[g]).decode())
    flow = pd.DataFrame(flows).loc["1980-01-01":"2014-12-31"]
    keep = flow.columns[flow.notna().mean() >= min_coverage]
    print(f"{len(gauges)} basins with flow and weather; {len(keep)} with >= {min_coverage:.0%} of days", flush=True)
    return flow[keep], {g: wx[g] for g in keep}


def configure():
    hs.FROZEN_TRAIN = (1981, 1995)
    hs.TEST_YEARS = list(range(1996, 2015))
    hs.WINDOW = 15
    hs.HORIZONS = (1, 7, 14)
    hs.EARLY_END, hs.LATE_START = 2000, 2010      # 1996-2000 vs 2010-2014
    hs.BASE_END, hs.SHIFT_START = 1995, 2005      # flow shift: 1980-1995 vs 2005-2014


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_camels"); ap.add_argument("--cache", default="camels_cache")
    ap.add_argument("--max-sites", type=int, default=None)
    ap.add_argument("--window", type=int, default=15, help="years in each retraining window")
    ap.add_argument("--gbm", choices=list(GBM), default="default", help="boosting size (sensitivity to the one fixed setting)")
    ap.add_argument("--rain-noise", type=float, default=0.0,
                    help="log-normal error (sd) on the future rain given to the oracle model: an imperfect rain forecast")
    ap.add_argument("--frozen-only", action="store_true",
                    help="fit only the frozen models (enough for the rain-forecast runs; retraining is unchanged by rain error)")
    ap.add_argument("--metric", choices=["nse", "nse_raw", "kge"], default="nse",
                    help="summarise NSE on log flow (default) or on flow itself, which weights peaks")
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    configure(); hs.WINDOW = a.window; hs.GBM_PARAMS = dict(GBM[a.gbm]); hs.RAIN_NOISE = a.rain_noise
    flow, weather = load(download(Path(a.cache)), a.max_sites)
    res = hs.run(flow, weather=weather, frozen_only=a.frozen_only)
    res.to_csv(out / "site_year_scores.csv.gz", index=False)
    s = hs.summarise(res.assign(nse=res[a.metric]), flow)
    s.update({"data": "CAMELS v1.2 (Daymet basin means, USGS streamflow)", "frozen_train": list(hs.FROZEN_TRAIN),
              "test_years": [hs.TEST_YEARS[0], hs.TEST_YEARS[-1]], "window": hs.WINDOW, "gbm": a.gbm, "metric": a.metric, "rain_noise": a.rain_noise, "frozen_only": a.frozen_only, "horizons": list(hs.HORIZONS)})
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({h: {k: round(v["median_nse"], 3) for k, v in r.items() if "median_nse" in v}
                      for h, r in s["results"].items()}, indent=1))


if __name__ == "__main__":
    main()
