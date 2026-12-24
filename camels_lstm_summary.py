"""Summarise the multi-basin LSTM runs with the same statistics as camels_rain_gain.py, next to boosting.

    python camels_lstm_summary.py     # writes results_camels_lstm/summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from camels_rain_gain import boot, LATE

OUT = Path("results_camels_lstm")


def site_med(r, late=False):
    if late:
        r = r[r.year >= LATE]
    return r.groupby(["horizon", "scheme", "model", "site"]).nse.median()


def main():
    rng = np.random.default_rng(0)
    L = pd.read_csv(OUT / "site_year_scores.csv.gz")
    G = site_med(pd.read_csv("results_camels/site_year_scores.csv.gz"))
    base = L[(L.variant == "base") & (L.rain_noise == 0)]
    out = {"late_years": [LATE, 2014], "horizons": {}}
    for h in (1, 7, 14):
        r = {}
        seeds = [int(s) for s in sorted(base[(base.horizon == h) & (base.scheme == "frozen")].seed.unique())]
        for m in ("lstm_wx", "lstm_wx_oracle"):
            meds = [float(site_med(base[base.seed == s]).loc[(h, "frozen", m)].median()) for s in seeds]
            r[f"median_nse_{m}"] = {"seeds": seeds, "values": meds, "mean": float(np.mean(meds))}
        s0 = site_med(base[base.seed == 0])
        r["lstm_minus_gbm_wx"] = boot((s0[h, "frozen", "lstm_wx"] - G[h, "frozen", "gbm_wx"]).dropna(), rng)
        r["median_nse_gbm_wx"] = float(G[h, "frozen", "gbm_wx"].median())
        r["median_nse_gbm_wx_oracle"] = float(G[h, "frozen", "gbm_wx_oracle"].median())
        large = L[L.variant == "large"]
        if (large.horizon == h).any():
            lg = site_med(large)
            r["large_median_nse_lstm_wx"] = float(lg[h, "frozen", "lstm_wx"].median())
            r["large_median_nse_lstm_wx_oracle"] = float(lg[h, "frozen", "lstm_wx_oracle"].median())
        retr = {}
        for s in sorted(base[(base.horizon == h) & (base.scheme == "retrained")].seed.unique()):
            sl = site_med(base[base.seed == s], late=True)
            retr[int(s)] = (sl[h, "retrained", "lstm_wx"] - sl[h, "frozen", "lstm_wx"]).dropna()
            r[f"retraining_gain_late_seed{s}"] = boot(retr[int(s)], rng)
        s0l = site_med(base[base.seed == 0], late=True)
        rain = {0.0: s0l[h, "frozen", "lstm_wx_oracle"] - s0l[h, "frozen", "lstm_wx"]}
        for nz in (0.5, 1.0, 2.0):
            sub = L[(L.rain_noise == nz) & (L.horizon == h)]
            if len(sub):
                rain[nz] = site_med(sub, late=True)[h, "frozen", "lstm_wx_oracle"] - s0l[h, "frozen", "lstm_wx"]
        r["rain"] = {}
        for nz, g in rain.items():
            g = g.dropna()
            r["rain"][str(nz)] = {"typical_factor": float(np.exp(nz)), "rain_gain_late": boot(g, rng),
                                  "rain_minus_retraining_late": boot((g - retr[0]).dropna(), rng) if 0 in retr else None}
        out["horizons"][str(h)] = r
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for h, r in out["horizons"].items():
        print(f"h={h}: LSTM {r['median_nse_lstm_wx']['values']} GBM {r['median_nse_gbm_wx']:.3f} large {r.get('large_median_nse_lstm_wx')}")
        print(f"     oracle {r['median_nse_lstm_wx_oracle']['values']} GBM {r['median_nse_gbm_wx_oracle']:.3f} large {r.get('large_median_nse_lstm_wx_oracle')}")
        for k in [k for k in r if k.startswith("retraining_gain")]:
            b = r[k]; print(f"     {k}: mean {b['mean']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}] median {b['median']:+.4f} improved {b['share_positive']:.0%}")
        for nz, v in r["rain"].items():
            g, p = v["rain_gain_late"], v["rain_minus_retraining_late"]
            print(f"     rain sd {nz} (x{v['typical_factor']:.1f}): mean {g['mean']:+.3f} [{g['lo']:+.3f},{g['hi']:+.3f}]"
                  + (f" | paired median {p['median']:+.3f} rain better {p['share_positive']:.0%}, mean diff {p['mean']:+.3f} [{p['lo']:+.3f},{p['hi']:+.3f}]" if p else ""))


if __name__ == "__main__":
    main()
