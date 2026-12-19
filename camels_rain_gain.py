"""Value of the rain in the forecast window against yearly retraining, on the same basins and the same years.

The rain gain is the oracle (past weather + rain in the forecast window) minus the past-weather model, so it counts
the rain alone. It is compared with the retraining gain of flow-only boosting and of the past-weather model over the
late test years (2010-2014), where retraining is measured. Rain error only changes the oracle, so the retraining gain
comes from the main run and the noisy-rain runs fit only the frozen models.

    python camels_rain_gain.py            # writes results_camels/rain_vs_retraining.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = {0.0: "results_camels", 0.5: "results_camels_rain05", 1.0: "results_camels_rain10", 2.0: "results_camels_rain20"}
LATE = 2010
N_BOOT, SEED = 2000, 0


def boot(v: pd.Series, rng) -> dict:
    v = v.dropna().to_numpy()
    idx = rng.integers(0, len(v), (N_BOOT, len(v)))
    b, bm = v[idx].mean(1), np.median(v[idx], 1)
    return {"mean": float(v.mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975)),
            "median": float(np.median(v)), "median_lo": float(np.quantile(bm, .025)),
            "median_hi": float(np.quantile(bm, .975)), "n": int(len(v)), "share_positive": float((v > 0).mean())}


def site_medians(path: Path, late: bool) -> pd.DataFrame:
    r = pd.read_csv(path)
    if late:
        r = r[r.year >= LATE]
    return r.groupby(["horizon", "scheme", "model", "site"]).nse.median()


def main():
    rng = np.random.default_rng(SEED)
    main_all = site_medians(Path(RUNS[0.0]) / "site_year_scores.csv.gz", late=False)
    main_late = site_medians(Path(RUNS[0.0]) / "site_year_scores.csv.gz", late=True)
    out = {"late_years": [LATE, 2014], "levels": {}}
    for sd, d in RUNS.items():
        f = Path(d) / "site_year_scores.csv.gz"
        if not f.exists():
            print("missing", f, "- run it first"); continue
        a, l = (main_all, main_late) if sd == 0 else (site_medians(f, False), site_medians(f, True))
        lev = {"typical_factor": float(np.exp(sd)), "horizons": {}}
        for h in sorted(a.index.get_level_values(0).unique()):
            rain_all = a[h, "frozen", "gbm_wx_oracle"] - a[h, "frozen", "gbm_wx"]
            rain_late = l[h, "frozen", "gbm_wx_oracle"] - l[h, "frozen", "gbm_wx"]
            retr = main_late[h, "retrained", "gbm"] - main_late[h, "frozen", "gbm"]
            retr_wx = main_late[h, "retrained", "gbm_wx"] - main_late[h, "frozen", "gbm_wx"]
            lev["horizons"][str(h)] = {
                "rain_gain_all_years": boot(rain_all, rng),
                "rain_gain_late": boot(rain_late, rng),
                "retraining_gain_gbm_late": boot(retr, rng),
                "retraining_gain_gbm_wx_late": boot(retr_wx, rng),
                "rain_minus_retraining_late": boot((rain_late - retr).reindex(retr.index), rng),
                "median_nse_oracle": float(a[h, "frozen", "gbm_wx_oracle"].median()),
            }
        out["levels"][str(sd)] = lev
    Path(RUNS[0.0], "rain_vs_retraining.json").write_text(json.dumps(out, indent=1))
    for sd, lev in out["levels"].items():
        for h, r in lev["horizons"].items():
            g, t, p = r["rain_gain_late"], r["retraining_gain_gbm_late"], r["rain_minus_retraining_late"]
            print(f"sd {sd} h={h:>2}: rain mean {g['mean']:+.3f} median {g['median']:+.3f} ({g['share_positive']:.0%})"
                  f" | retrain mean {t['mean']:+.3f} median {t['median']:+.3f}"
                  f" | rain-retrain median {p['median']:+.3f} [{p['median_lo']:+.3f},{p['median_hi']:+.3f}],"
                  f" rain better at {p['share_positive']:.0%} | all-years rain mean {r['rain_gain_all_years']['mean']:+.3f}")


if __name__ == "__main__":
    main()
