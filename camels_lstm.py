"""A multi-basin LSTM on the CAMELS frozen-vs-retrained question.

The boosting models in camels_study.py see a fixed set of lag and weather features. Recurrent networks trained on
many basins at once are the usual deep-learning baseline for CAMELS (Kratzert et al., 2019), so this script asks
whether the paper's two findings also hold for one: (1) retraining on recent years adds little, and (2) knowing the
rain in the forecast window adds much more.

Design, matched to camels_study.py:
- inputs per day: log flow, rain and mean temperature (per-basin standardised on the training years), a missing-flow
  flag and the day of year (sin, cos); the last SEQ days up to day t;
- target: log flow at t+h, scored with the same NSE/KGE code on exactly the same site-days as the boosting models
  (the rows of hydro_shift.features);
- lstm_wx: past flow and weather only; lstm_wx_oracle: also the observed rain over t+1..t+h (upper bound of a
  perfect rain forecast), joined to the last hidden state;
- frozen: one model per horizon trained on 1981-1995 and tested on 1996-2014;
- retrained: for each of the late test years 2010-2014 (the years of the paper's rain-against-retraining
  comparison), a model trained on the 15 years before it.

Run: python camels_lstm.py --horizons 7 --seed 0 --out results_camels_lstm_h7
"""
from __future__ import annotations

import argparse, json, time, zlib
from pathlib import Path

import numpy as np
import pandas as pd

import camels_study as cs
import hydro_shift as hs

SEQ = 90
LATE_YEARS = list(range(2010, 2015))


def build_arrays(flow: pd.DataFrame, weather: dict):
    """Raw daily arrays [site, day]: log flow (NaN where missing), rain, mean temperature."""
    dates = flow.index
    q = np.log1p(flow.to_numpy(float).T)                                     # [S, T]
    p = np.stack([weather[s].precip.reindex(dates).to_numpy(float) for s in flow.columns])
    t = np.stack([weather[s].tmean.reindex(dates).to_numpy(float) for s in flow.columns])
    p, t = np.nan_to_num(p, nan=0.0), pd.DataFrame(t.T).ffill().bfill().to_numpy().T
    return dates, q, np.log1p(np.clip(p, 0, None)), t


def standardised_inputs(dates, q, lp, t, train_years):
    """Per-site standardisation from the training years; returns inputs [S, T, 6] and the flow mean/sd."""
    m = (dates.year >= train_years[0]) & (dates.year <= train_years[1])
    qm, qs = np.nanmean(q[:, m], 1), np.nanstd(q[:, m], 1).clip(1e-6)
    pm, ps = lp[:, m].mean(1), lp[:, m].std(1).clip(1e-6)
    tm, ts = t[:, m].mean(1), t[:, m].std(1).clip(1e-6)
    qz = (q - qm[:, None]) / qs[:, None]
    miss = np.isnan(qz)
    doy = dates.dayofyear.to_numpy() / 365.25 * 2 * np.pi
    S, T = q.shape
    X = np.empty((S, T, 6), np.float32)
    X[..., 0] = np.where(miss, 0.0, qz)
    X[..., 1] = miss
    X[..., 2] = (lp - pm[:, None]) / ps[:, None]
    X[..., 3] = (t - tm[:, None]) / ts[:, None]
    X[..., 4], X[..., 5] = np.sin(doy)[None], np.cos(doy)[None]
    return X, qz.astype(np.float32), qm, qs


def future_rain(lp_raw_rain: np.ndarray, h: int, sites=None, noise: float = 0.0) -> np.ndarray:
    """Observed rain summed over t+1..t+h, log1p; [S, T] (NaN at the end of the record).

    noise > 0 imitates an imperfect rain forecast exactly as hydro_shift does: a mean-preserving
    log-normal error with this standard deviation, seeded by site and horizon."""
    r = np.expm1(lp_raw_rain)
    c = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, 1)], 1)
    out = np.full(r.shape, np.nan)
    T = r.shape[1]
    out[:, : T - h] = c[:, 1 + h: T + 1] - c[:, 1: T - h + 1]
    if noise > 0:
        for i, s in enumerate(sites):
            rng = np.random.default_rng(zlib.crc32(f"{s}|{h}".encode()))
            out[i] *= np.exp(rng.normal(-noise ** 2 / 2, noise, T))
    return np.log1p(out)


def rows_for(feat: pd.DataFrame, flow_cols, dates):
    """(site index, day index of t) for every feature row of hydro_shift.features (index = day t)."""
    si = pd.Index(flow_cols).get_indexer(feat.site)
    ti = dates.get_indexer(feat.index)
    return si, ti


def make_model(torch, oracle: bool, hidden: int = 64):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(6, hidden, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.head = nn.Sequential(nn.Linear(hidden + (1 if oracle else 0), 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x, extra=None):
            h = self.drop(self.lstm(x)[0][:, -1])
            if extra is not None:
                h = torch.cat([h, extra[:, None]], 1)
            return self.head(h)[:, 0]

    return Net()


def fit_predict(torch, X, qz, frain_z, tr_rows, te_rows, h, oracle, seed, epochs, per_epoch, batch=512,
                hidden=64, device="cpu"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    off = np.arange(-SEQ + 1, 1)

    def batch_xy(si, ti):
        x = torch.from_numpy(X[si[:, None], ti[:, None] + off]).to(device)
        e = torch.from_numpy(frain_z[si, ti].astype(np.float32)).to(device) if oracle else None
        return x, e

    si, ti = tr_rows
    ytr = qz[si, ti + h]
    ok = np.isfinite(ytr) & (ti >= SEQ - 1) & (np.isfinite(frain_z[si, ti]) if oracle else True)
    si, ti, ytr = si[ok], ti[ok], ytr[ok]
    net = make_model(torch, oracle, hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        net.train(); pick = rng.choice(len(si), min(per_epoch, len(si)), replace=False); tot = 0.0
        for k in range(0, len(pick), batch):
            b = pick[k: k + batch]
            x, e = batch_xy(si[b], ti[b])
            loss = torch.nn.functional.mse_loss(net(x, e), torch.from_numpy(ytr[b]).to(device))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot += float(loss) * len(b)
        sched.step()
        print(f"    epoch {ep + 1}/{epochs} loss {tot / len(pick):.4f}", flush=True)
    net.eval(); si, ti = te_rows; out = np.full(len(si), np.nan, np.float32)
    good = ti >= SEQ - 1
    if oracle:
        good &= np.isfinite(frain_z[si, ti])
    gi = np.where(good)[0]
    with torch.no_grad():
        for k in range(0, len(gi), 4096):
            b = gi[k: k + 4096]
            x, e = batch_xy(si[b], ti[b])
            out[b] = net(x, e).cpu().numpy()
    return out


def run(flow, weather, horizons, seed, epochs, per_epoch, schemes, models, out=None, hidden=64, rain_noise=0.0,
        batch=512):
    import torch
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    dates, q, lp, t = build_arrays(flow, weather)
    rows = []
    for h in horizons:
        feat = hs.features(flow, h, weather)
        fr = future_rain(lp, h, list(flow.columns), rain_noise)
        fits = []
        if "frozen" in schemes:
            fits.append(("frozen", hs.FROZEN_TRAIN, feat[feat.year.isin(hs.TEST_YEARS)]))
        if "retrained" in schemes:
            fits += [("retrained", (yr - hs.WINDOW, yr - 1), feat[feat.year == yr]) for yr in LATE_YEARS]
        for scheme, years, test in fits:
            X, qz, qm, qs = standardised_inputs(dates, q, lp, t, years)
            m = (dates.year >= years[0]) & (dates.year <= years[1])
            fm, fsd = np.nanmean(fr[:, m], 1), np.nanstd(fr[:, m], 1).clip(1e-6)
            frz = ((fr - fm[:, None]) / fsd[:, None]).astype(np.float32)
            train = feat[feat.year.between(*years)]
            tr_rows, te_rows = rows_for(train, flow.columns, dates), rows_for(test, flow.columns, dates)
            pred = {}
            for name in models:
                t0 = time.time()
                print(f"h={h} {scheme} {years} {name}: {len(train):,} training rows", flush=True)
                z = fit_predict(torch, X, qz, frz, tr_rows, te_rows, h, name.endswith("oracle"), seed, epochs, per_epoch,
                                batch=batch, hidden=hidden, device=device)
                pred[name] = z * qs[te_rows[0]] + qm[te_rows[0]]
                print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)
            rows += hs.score(test, pred, scheme, h)
            if out is not None:   # save after every fit, so a time limit loses at most one fit
                pd.DataFrame(rows).to_csv(out / "site_year_scores.csv.gz", index=False)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_camels_lstm"); ap.add_argument("--cache", default="camels_cache")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 7, 14])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--per-epoch", type=int, default=150_000, help="training sequences drawn per epoch")
    ap.add_argument("--schemes", nargs="+", default=["frozen", "retrained"], choices=["frozen", "retrained"])
    ap.add_argument("--models", nargs="+", default=["lstm_wx", "lstm_wx_oracle"], choices=["lstm_wx", "lstm_wx_oracle"])
    ap.add_argument("--max-sites", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seq", type=int, default=90, help="days of history the LSTM reads")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--rain-noise", type=float, default=0.0, help="log-normal error on the future rain (oracle model)")
    a = ap.parse_args(argv); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    global SEQ
    SEQ = a.seq
    cs.configure(); hs.HORIZONS = tuple(a.horizons)
    flow, weather = cs.load(cs.download(Path(a.cache)), a.max_sites)
    res = run(flow, weather, a.horizons, a.seed, a.epochs, a.per_epoch, a.schemes, a.models, out, a.hidden,
              a.rain_noise, a.batch)
    res.to_csv(out / "site_year_scores.csv.gz", index=False)
    med = res.groupby(["horizon", "scheme", "model"]).nse.median().round(3)
    (out / "run.json").write_text(json.dumps({"horizons": a.horizons, "seed": a.seed, "epochs": a.epochs,
                                              "per_epoch": a.per_epoch, "seq": SEQ, "hidden": a.hidden, "rain_noise": a.rain_noise, "schemes": a.schemes,
                                              "models": a.models, "n_sites": int(res.site.nunique()),
                                              "median_nse": {" ".join(map(str, k)): v for k, v in med.items()}}, indent=1))
    print(med.to_string())


if __name__ == "__main__":
    main()
