"""Does a river-flow forecaster trained on the past keep working as rivers change?

Daily discharge from USGS gauges, 1985-2024. A model frozen on 1985-1999 is compared,
year by year from 2000 to 2024, with the same model retrained each year on the
fifteen years just before it. Baselines: persistence and day-of-year climatology.
"""
from __future__ import annotations

import zlib
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

NWIS = "https://waterservices.usgs.gov/nwis"
START, END = "1985-01-01", "2024-12-31"
FROZEN_TRAIN = (1985, 1999)
TEST_YEARS = list(range(2000, 2025))
WINDOW = 15
HORIZONS = (1, 7)
LAGS = 7
EARLY_END, LATE_START = 2004, 2020          # summary periods: first and last test years compared
BASE_END, SHIFT_START = 1999, 2010          # flow-shift check: years before / after
MODELS = ("persistence", "climatology", "ridge", "gbm")
RAIN_NOISE = 0.0   # log-normal error on the observed future rain (0 = perfect rain forecast)
GBM_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31}   # one fixed setting; see camels_study --gbm
REGIONS = {
    "east": ["VA", "NC", "PA", "NY", "GA", "ME"],
    "central": ["OH", "WI", "MN", "IA", "MO", "TX"],
    "west": ["CO", "OR", "WA", "ID", "MT", "CA"],
    "south": ["FL", "AL", "LA", "OK", "KS", "NM"],
}
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
WX = ["p1", "p3", "p7", "p30", "t7", "snow30", "melt7"]


def _get(url: str, params: dict, tries: int = 8) -> requests.Response:
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if k == tries - 1:
                raise
            print(f"  retry {k + 1} after {e}", flush=True)
            time.sleep(min(30 * (k + 1), 180))
    raise RuntimeError("unreachable")


def read_rdb(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 2:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)


def pick_sites(state: str, per_state: int, seed: int) -> pd.DataFrame:
    """Stream gauges with near-complete daily mean discharge over the whole period."""
    r = _get(f"{NWIS}/site/", {"format": "rdb", "stateCd": state, "parameterCd": "00060",
                               "siteType": "ST", "hasDataTypeCd": "dv", "seriesCatalogOutput": "true"})
    df = read_rdb(r.text)
    if df.empty:
        return df
    df = df[(df.data_type_cd == "dv") & (df.parm_cd == "00060") & (df.stat_cd == "00003")].copy()
    df["begin"] = pd.to_datetime(df.begin_date, errors="coerce")
    df["end"] = pd.to_datetime(df.end_date, errors="coerce")
    df["count"] = pd.to_numeric(df.count_nu, errors="coerce")
    need = (pd.Timestamp(END) - pd.Timestamp(START)).days + 1
    ok = df[(df.begin <= pd.Timestamp(START)) & (df.end >= pd.Timestamp("2024-12-01"))
            & (df["count"] >= 0.97 * (df.end - df.begin).dt.days.clip(lower=need))]
    ok = ok.drop_duplicates("site_no").sort_values("site_no")
    ok = ok.sample(frac=1.0, random_state=seed).head(per_state)
    ok["state"] = state
    return ok[["site_no", "station_nm", "dec_lat_va", "dec_long_va", "state"]]


def fetch_flow(site: str) -> pd.Series:
    r = _get(f"{NWIS}/dv/", {"format": "json", "sites": site, "parameterCd": "00060",
                             "statCd": "00003", "startDT": START, "endDT": END})
    if r.status_code == 404:
        return pd.Series(dtype=float)
    ts = r.json()["value"]["timeSeries"]
    if not ts:
        return pd.Series(dtype=float)
    vals = ts[0]["values"][0]["value"]
    s = pd.Series({pd.Timestamp(v["dateTime"][:10]): float(v["value"]) for v in vals}, dtype=float)
    s = s[s >= 0]                                   # -999999 marks missing
    return s.asfreq("D")


def fetch_weather(lat: float, lon: float) -> pd.DataFrame:
    """Daily precipitation (mm) and mean 2 m temperature (C) from NASA POWER (0.5 degree grid)."""
    r = _get(POWER, {"parameters": "PRECTOTCORR,T2M", "community": "AG", "latitude": round(lat, 3),
                     "longitude": round(lon, 3), "start": START.replace("-", ""), "end": END.replace("-", ""),
                     "format": "JSON"})
    par = r.json()["properties"]["parameter"]
    w = pd.DataFrame({"precip": par["PRECTOTCORR"], "tmean": par["T2M"]})
    w.index = pd.to_datetime(w.index, format="%Y%m%d")
    return w.mask(w <= -900).astype(float).asfreq("D")


def download_weather(sites: pd.DataFrame, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, row in enumerate(sites.itertuples(), 1):
        f = cache / f"wx_{row.site_no}.csv"
        if f.exists():
            w = pd.read_csv(f, index_col=0, parse_dates=True)
        else:
            w = fetch_weather(float(row.dec_lat_va), float(row.dec_long_va))
            w.to_csv(f)
            time.sleep(1)
        print(f"  weather {i}/{len(sites)} {row.site_no}: {w.precip.notna().sum()} days", flush=True)
        out[row.site_no] = w
    return out


def download(sites: pd.DataFrame, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, s in enumerate(sites.site_no, 1):
        f = cache / f"{s}.csv"
        if f.exists():
            q = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            q = fetch_flow(s)
            q.rename("q").to_csv(f)
        print(f"  {i}/{len(sites)} {s}: {q.notna().sum()} days", flush=True)
        out[s] = q
    return pd.DataFrame(out)


def features(flow: pd.DataFrame, h: int, weather: dict | None = None) -> pd.DataFrame:
    """One row per site-day: lags of log flow known at day t, target log flow at t+h.

    With weather, adds rain and temperature up to day t, a snow-store proxy (precipitation on
    freezing days over 30 days), a melt proxy (degree-days over 7 days) and, for the oracle
    model only, observed precipitation over the forecast window (t+1 .. t+h)."""
    rows = []
    for s in flow.columns:
        y = np.log1p(flow[s])
        d = pd.DataFrame({f"lag{k}": y.shift(k) for k in range(LAGS)})
        d["mean30"] = y.rolling(30, min_periods=20).mean()
        doy = (y.index.dayofyear + h) / 365.25 * 2 * np.pi
        d["sin"], d["cos"] = np.sin(doy), np.cos(doy)
        if weather is not None:
            w = weather[s].reindex(y.index)
            p, t = w.precip, w.tmean
            d["p1"], d["p3"], d["p7"], d["p30"] = p, p.rolling(3).sum(), p.rolling(7).sum(), p.rolling(30).sum()
            d["t7"] = t.rolling(7).mean()
            d["snow30"] = p.where(t < 0, 0.0).rolling(30).sum()
            d["melt7"] = t.clip(lower=0).rolling(7).sum()
            d["pfut"] = p[::-1].rolling(h).sum()[::-1].shift(-1)
            if RAIN_NOISE > 0:  # imperfect rain forecast: multiplicative log-normal error, mean preserved
                rng = np.random.default_rng(zlib.crc32(f"{s}|{h}".encode()))
                d["pfut"] = d["pfut"] * np.exp(rng.normal(-RAIN_NOISE**2 / 2, RAIN_NOISE, len(d)))
        d["target"] = y.shift(-h)
        when = y.index + pd.Timedelta(days=h)
        d["site"], d["year"], d["doy"] = s, when.year, np.minimum(when.dayofyear, 365)
        rows.append(d.dropna())
    return pd.concat(rows)


XCOLS = [f"lag{k}" for k in range(LAGS)] + ["mean30", "sin", "cos"]


def standardise(train: pd.DataFrame, *frames: pd.DataFrame):
    """Per-site centring and scaling from the training years only, so one model serves every site."""
    st = train.groupby("site").lag0.agg(["mean", "std"])
    out = []
    for f in (train,) + frames:
        f = f.copy()
        m, sd = f.site.map(st["mean"]), f.site.map(st["std"]).clip(lower=1e-6)
        for c in [f"lag{k}" for k in range(LAGS)] + ["mean30", "target"]:
            f[c] = (f[c] - m) / sd
        out.append(f)
    return out


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> dict:
    """Baselines, ridge and boosting on flow history; with weather columns present, also
    boosting with past weather and an oracle that also sees the observed future rain."""
    tr, te = standardise(train, test)
    sd = test.site.map(train.groupby("site").lag0.std()).clip(lower=1e-6).to_numpy()
    mu = test.site.map(train.groupby("site").lag0.mean()).to_numpy()
    clim = train.groupby(["site", "doy"]).target.mean()
    pred = {"persistence": test.lag0.to_numpy(),
            "climatology": clim.reindex(pd.MultiIndex.from_arrays([test.site, test.doy])).to_numpy()}
    y = tr.target.to_numpy()
    pred["ridge"] = Ridge(alpha=1.0).fit(tr[XCOLS].to_numpy(), y).predict(te[XCOLS].to_numpy()) * sd + mu
    specs = {"gbm": XCOLS}
    if "p1" in train:
        specs.update({"gbm_wx": XCOLS + WX, "gbm_wx_oracle": XCOLS + WX + ["pfut"]})
    for name, cols in specs.items():
        gbm = HistGradientBoostingRegressor(**GBM_PARAMS, random_state=seed, early_stopping=False)
        pred[name] = gbm.fit(tr[cols].to_numpy(), y).predict(te[cols].to_numpy()) * sd + mu
    return pred


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """Kling-Gupta efficiency (Gupta et al. 2009): correlation, variability ratio and bias ratio."""
    ok = np.isfinite(sim)
    obs, sim = obs[ok], sim[ok]
    if len(obs) <= 200 or obs.std() == 0 or obs.mean() == 0 or sim.std() == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2))


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    ok = np.isfinite(sim)
    obs, sim = obs[ok], sim[ok]
    den = np.sum((obs - obs.mean()) ** 2)
    return float(1 - np.sum((obs - sim) ** 2) / den) if den > 0 and len(obs) > 200 else np.nan


def score(test: pd.DataFrame, pred: dict, scheme: str, h: int) -> list[dict]:
    rows = []
    for (s, yr), idx in test.groupby(["site", "year"]).indices.items():
        obs = test.target.to_numpy()[idx]
        for m in pred:
            sim = pred[m][idx]
            rows.append({"site": s, "year": int(yr), "horizon": h, "scheme": scheme, "model": m,
                         "nse": nse(obs, sim), "nse_raw": nse(np.expm1(obs), np.expm1(sim)), "kge": kge(obs, sim),
                         "mae": float(np.nanmean(np.abs(obs - sim)))})
    return rows


def run(flow: pd.DataFrame, seed: int = 0, weather: dict | None = None, frozen_only: bool = False) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        f = features(flow, h, weather)
        frozen_tr = f[f.year.between(*FROZEN_TRAIN)]
        test_all = f[f.year.isin(TEST_YEARS)]
        print(f"h={h}: frozen model on {len(frozen_tr):,} rows", flush=True)
        rows += score(test_all, fit_predict(frozen_tr, test_all, seed), "frozen", h)
        for yr in ([] if frozen_only else TEST_YEARS):
            tr, te = f[f.year.between(yr - WINDOW, yr - 1)], f[f.year == yr]
            rows += score(te, fit_predict(tr, te, seed), "retrained", h)
            print(f"  h={h} retrained {yr}", flush=True)
    return pd.DataFrame(rows)


def summarise(res: pd.DataFrame, flow: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    sites = res.site.unique()
    out = {"n_sites": int(len(sites)), "results": {}}
    for h in HORIZONS:
        r = res[res.horizon == h]
        site_m = r.groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        early = r[r.year <= EARLY_END].groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        late = r[r.year >= LATE_START].groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        hres = {}
        for key in site_m.index:
            name = f"{key[0]}_{key[1]}"
            drift = (late.loc[key] - early.loc[key]).reindex(sites)
            hres[name] = {"median_nse": float(site_m.loc[key].median()), "drift_2020s_vs_2000_04": _boot(drift, rng, n_boot)}
        for m in [m for m in ("ridge", "gbm", "gbm_wx", "gbm_wx_oracle") if ("frozen", m) in site_m.index]:
            if ("retrained", m) in late.index:
                diff = (late.loc[("retrained", m)] - late.loc[("frozen", m)]).reindex(sites)
                hres[f"{m}_retrained_minus_frozen_2020s"] = _boot(diff, rng, n_boot)
            diff = (site_m.loc[("frozen", m)] - site_m.loc[("frozen", "persistence")]).reindex(sites)
            hres[f"{m}_minus_persistence"] = _boot(diff, rng, n_boot)
        for m in ("gbm_wx", "gbm_wx_oracle"):
            if ("frozen", m) in site_m.index:
                hres[f"{m}_minus_gbm"] = _boot((site_m.loc[("frozen", m)] - site_m.loc[("frozen", "gbm")]).reindex(sites), rng, n_boot)
        if ("frozen", "gbm_wx_oracle") in site_m.index:
            # the value of the rain alone: oracle over the past-weather model, on all test years and on the
            # same late years as the retraining gain
            o, w = ("frozen", "gbm_wx_oracle"), ("frozen", "gbm_wx")
            hres["gbm_wx_oracle_minus_gbm_wx"] = _boot((site_m.loc[o] - site_m.loc[w]).reindex(sites), rng, n_boot)
            hres["gbm_wx_oracle_minus_gbm_wx_late"] = _boot((late.loc[o] - late.loc[w]).reindex(sites), rng, n_boot)
        out["results"][str(h)] = hres
    lf = np.log1p(flow)
    shift = (lf[lf.index.year >= SHIFT_START].mean() - lf[lf.index.year <= BASE_END].mean())
    low = (lf[lf.index.year >= SHIFT_START].quantile(0.05) - lf[lf.index.year <= BASE_END].quantile(0.05))
    out["flow_shift_log"] = {"mean": _boot(shift, rng, n_boot), "q05": _boot(low, rng, n_boot)}
    return out


def _boot(x: pd.Series, rng, n_boot: int) -> dict:
    v = x.dropna().to_numpy()
    b = rng.choice(v, (n_boot, len(v))).mean(1) if len(v) else np.array([np.nan])
    return {"mean": float(v.mean()) if len(v) else np.nan, "lo": float(np.quantile(b, .025)),
            "hi": float(np.quantile(b, .975)), "n": int(len(v)), "share_positive": float((v > 0).mean()) if len(v) else np.nan}


def main(argv=None):
    global WINDOW, HORIZONS
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=list(REGIONS), required=True)
    ap.add_argument("--per-state", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weather", action="store_true", help="add NASA POWER rain and temperature")
    ap.add_argument("--window", type=int, default=WINDOW, help="years in each retraining window")
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    a = ap.parse_args(argv)
    WINDOW, HORIZONS = a.window, tuple(a.horizons)
    out = Path(a.out) / (a.region + ("_weather" if a.weather else ""))
    out.mkdir(parents=True, exist_ok=True)
    picked, skipped = [], []
    for st in REGIONS[a.region]:
        try:
            picked.append(pick_sites(st, a.per_state, a.seed))
        except requests.RequestException as e:      # the site catalogue for a large state can time out
            print(f"  skipping {st}: {e}", flush=True)
            skipped.append(st)
    sites = pd.concat(picked)
    print(f"{len(sites)} gauges", flush=True)
    sites.to_csv(out / "sites.csv", index=False)
    flow = download(sites, Path("cache"))
    flow = flow.loc[:, flow.notna().mean() >= 0.95]
    sites[sites.site_no.isin(flow.columns)].to_csv(out / "sites_used.csv", index=False)
    print(f"{flow.shape[1]} gauges kept", flush=True)
    weather = None
    if a.weather:
        weather = download_weather(sites[sites.site_no.isin(flow.columns)], Path("cache"))
    res = run(flow, a.seed, weather)
    res.to_csv(out / "site_year_scores.csv", index=False)
    s = summarise(res, flow, seed=a.seed)
    s["region"], s["states"], s["states_skipped"] = a.region, REGIONS[a.region], skipped
    s["window"], s["horizons"] = WINDOW, list(HORIZONS)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
