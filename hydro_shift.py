"""Does a river-flow forecaster trained on the past keep working as rivers change?

Daily discharge from USGS gauges, 1985-2024. A model frozen on 1985-1999 is compared,
year by year from 2000 to 2024, with the same model retrained each year on the
fifteen years just before it. Baselines: persistence and day-of-year climatology.
"""
from __future__ import annotations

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
MODELS = ("persistence", "climatology", "ridge", "gbm")
REGIONS = {
    "east": ["VA", "NC", "PA", "NY", "GA", "ME"],
    "central": ["OH", "WI", "MN", "IA", "MO", "TX"],
    "west": ["CO", "OR", "WA", "ID", "MT", "CA"],
}


def _get(url: str, params: dict, tries: int = 5) -> requests.Response:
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
            time.sleep(20 * (k + 1))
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


def features(flow: pd.DataFrame, h: int) -> pd.DataFrame:
    """One row per site-day: lags of log flow known at day t, target log flow at t+h."""
    rows = []
    for s in flow.columns:
        y = np.log1p(flow[s])
        d = pd.DataFrame({f"lag{k}": y.shift(k) for k in range(LAGS)})
        d["mean30"] = y.rolling(30, min_periods=20).mean()
        doy = (y.index.dayofyear + h) / 365.25 * 2 * np.pi
        d["sin"], d["cos"] = np.sin(doy), np.cos(doy)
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
    tr, te = standardise(train, test)
    sd = test.site.map(train.groupby("site").lag0.std()).clip(lower=1e-6).to_numpy()
    mu = test.site.map(train.groupby("site").lag0.mean()).to_numpy()
    clim = train.groupby(["site", "doy"]).target.mean()
    pred = {"persistence": test.lag0.to_numpy(),
            "climatology": clim.reindex(pd.MultiIndex.from_arrays([test.site, test.doy])).to_numpy()}
    X, y = tr[XCOLS].to_numpy(), tr.target.to_numpy()
    pred["ridge"] = Ridge(alpha=1.0).fit(X, y).predict(te[XCOLS].to_numpy()) * sd + mu
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                        random_state=seed, early_stopping=False)
    pred["gbm"] = gbm.fit(X, y).predict(te[XCOLS].to_numpy()) * sd + mu
    return pred


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    ok = np.isfinite(sim)
    obs, sim = obs[ok], sim[ok]
    den = np.sum((obs - obs.mean()) ** 2)
    return float(1 - np.sum((obs - sim) ** 2) / den) if den > 0 and len(obs) > 200 else np.nan


def score(test: pd.DataFrame, pred: dict, scheme: str, h: int) -> list[dict]:
    rows = []
    for (s, yr), idx in test.groupby(["site", "year"]).indices.items():
        obs = test.target.to_numpy()[idx]
        for m in MODELS:
            sim = pred[m][idx]
            rows.append({"site": s, "year": int(yr), "horizon": h, "scheme": scheme, "model": m,
                         "nse": nse(obs, sim), "mae": float(np.nanmean(np.abs(obs - sim)))})
    return rows


def run(flow: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        f = features(flow, h)
        frozen_tr = f[f.year.between(*FROZEN_TRAIN)]
        test_all = f[f.year.isin(TEST_YEARS)]
        print(f"h={h}: frozen model on {len(frozen_tr):,} rows", flush=True)
        rows += score(test_all, fit_predict(frozen_tr, test_all, seed), "frozen", h)
        for yr in TEST_YEARS:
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
        early = r[r.year <= 2004].groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        late = r[r.year >= 2020].groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        hres = {}
        for key in site_m.index:
            name = f"{key[0]}_{key[1]}"
            drift = (late.loc[key] - early.loc[key]).reindex(sites)
            hres[name] = {"median_nse": float(site_m.loc[key].median()), "drift_2020s_vs_2000_04": _boot(drift, rng, n_boot)}
        for m in ("ridge", "gbm"):
            diff = (late.loc[("retrained", m)] - late.loc[("frozen", m)]).reindex(sites)
            hres[f"{m}_retrained_minus_frozen_2020s"] = _boot(diff, rng, n_boot)
            diff = (site_m.loc[("frozen", m)] - site_m.loc[("frozen", "persistence")]).reindex(sites)
            hres[f"{m}_minus_persistence"] = _boot(diff, rng, n_boot)
        out["results"][str(h)] = hres
    lf = np.log1p(flow)
    shift = (lf[lf.index.year >= 2010].mean() - lf[lf.index.year <= 1999].mean())
    low = (lf[lf.index.year >= 2010].quantile(0.05) - lf[lf.index.year <= 1999].quantile(0.05))
    out["flow_shift_log"] = {"mean": _boot(shift, rng, n_boot), "q05": _boot(low, rng, n_boot)}
    return out


def _boot(x: pd.Series, rng, n_boot: int) -> dict:
    v = x.dropna().to_numpy()
    b = rng.choice(v, (n_boot, len(v))).mean(1) if len(v) else np.array([np.nan])
    return {"mean": float(v.mean()) if len(v) else np.nan, "lo": float(np.quantile(b, .025)),
            "hi": float(np.quantile(b, .975)), "n": int(len(v)), "share_positive": float((v > 0).mean()) if len(v) else np.nan}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=list(REGIONS), required=True)
    ap.add_argument("--per-state", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out) / a.region
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.concat([pick_sites(s, a.per_state, a.seed) for s in REGIONS[a.region]])
    print(f"{len(sites)} gauges", flush=True)
    sites.to_csv(out / "sites.csv", index=False)
    flow = download(sites, Path("cache"))
    flow = flow.loc[:, flow.notna().mean() >= 0.95]
    sites[sites.site_no.isin(flow.columns)].to_csv(out / "sites_used.csv", index=False)
    print(f"{flow.shape[1]} gauges kept", flush=True)
    res = run(flow, a.seed)
    res.to_csv(out / "site_year_scores.csv", index=False)
    s = summarise(res, flow, seed=a.seed)
    s["region"], s["states"] = a.region, REGIONS[a.region]
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
