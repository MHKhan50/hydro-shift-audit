"""Summarise the multi-basin LSTM runs against the boosting models, with the same statistics as camels_rain_gain.py.

    python camels_lstm_summary.py     # writes results_camels_lstm/summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from camels_rain_gain import boot, LATE

OUT = Path("results_camels_lstm")


def site_med(r, late):
    if late:
        r = r[r.year >= LATE]
    return r.groupby(["horizon", "scheme", "model", "site"]).nse.median()


def main():
    rng = np.random.default_rng(0)
    lstm = pd.read_csv(OUT / "site_year_scores.csv.gz")
    gbm = pd.read_csv("results_camels/site_year_scores.csv.gz")
    s0 = lstm[lstm.seed == 0]
    L_all, L_late = site_med(s0, False), site_med(s0, True)
    G_all = site_med(gbm, False)
    out = {"late_years": [LATE, 2014], "horizons": {}}
    for h in (1, 7, 14):
        rain = L_late[h, "frozen", "lstm_wx_oracle"] - L_late[h, "frozen", "lstm_wx"]
        retr = L_late[h, "retrained", "lstm_wx"] - L_late[h, "frozen", "lstm_wx"]
        vs_gbm = (L_all[h, "frozen", "lstm_wx"] - G_all[h, "frozen", "gbm_wx"]).dropna()
        vs_gbm_or = (L_all[h, "frozen", "lstm_wx_oracle"] - G_all[h, "frozen", "gbm_wx_oracle"]).dropna()
        out["horizons"][str(h)] = {
            "median_nse_lstm_wx": float(L_all[h, "frozen", "lstm_wx"].median()),
            "median_nse_lstm_wx_oracle": float(L_all[h, "frozen", "lstm_wx_oracle"].median()),
            "median_nse_gbm_wx": float(G_all[h, "frozen", "gbm_wx"].median()),
            "median_nse_gbm_wx_oracle": float(G_all[h, "frozen", "gbm_wx_oracle"].median()),
            "lstm_minus_gbm_wx": boot(vs_gbm, rng),
            "lstm_minus_gbm_wx_oracle": boot(vs_gbm_or, rng),
            "rain_gain_late": boot(rain, rng),
            "retraining_gain_late": boot(retr, rng),
            "rain_minus_retraining_late": boot((rain - retr).dropna(), rng),
        }
    s1 = lstm[lstm.seed == 1]
    if len(s1):
        a, b = site_med(s0[s0.scheme == "frozen"], False), site_med(s1, False)
        keys = sorted({(h, m) for h, _, m, _ in b.index})
        out["seed_difference_median_nse"] = {f"{h} {m}": float(abs(a[h, "frozen", m].median() - b[h, "frozen", m].median()))
                                             for h, m in keys}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for h, r in out["horizons"].items():
        print(f"h={h:>2}: LSTM {r['median_nse_lstm_wx']:.3f} vs GBM {r['median_nse_gbm_wx']:.3f} "
              f"(LSTM-GBM median {r['lstm_minus_gbm_wx']['median']:+.3f}, LSTM better at {r['lstm_minus_gbm_wx']['share_positive']:.0%}) | "
              f"oracle {r['median_nse_lstm_wx_oracle']:.3f} vs {r['median_nse_gbm_wx_oracle']:.3f} | "
              f"rain gain {r['rain_gain_late']['median']:+.3f} ({r['rain_gain_late']['share_positive']:.0%}) | "
              f"retrain gain {r['retraining_gain_late']['median']:+.3f} ({r['retraining_gain_late']['share_positive']:.0%}) | "
              f"rain-retrain {r['rain_minus_retraining_late']['median']:+.3f} ({r['rain_minus_retraining_late']['share_positive']:.0%})")
    print(out.get("seed_difference_median_nse"))


if __name__ == "__main__":
    main()
