"""Pool the eight-gauges-per-state weather runs (four regions): paired differences by gauge."""
import json
from pathlib import Path
import numpy as np
from pooled import REG, boot, load

REGIONS = ("east_weather", "central_weather", "west_weather", "south_weather")
STATE_NAMES = {"AL": "AL", "CA": "CA"}


def outside(sites):
    """Gauges the catalogue listed under a state they are not in (e.g. Alberta under AL)."""
    bad = sites.station_nm.str.contains(r"Alberta|International Boundary|, AZ", case=False)
    return set(sites.site_no[bad])


def compare(res, keep, rng):
    out = {}
    r = res[res.site.isin(keep)]
    for h in (1, 7):
        x = r[r.horizon == h]
        med = lambda q: x[q].groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        a, e, l = med(x.year > 0), med(x.year <= 2004), med(x.year >= 2020)
        d = {}
        for m in ("persistence", "ridge", "gbm", "gbm_wx", "gbm_wx_oracle"):
            d[m] = {"median_nse": round(float(a.loc[("frozen", m)].median()), 3),
                    "frozen_drift_2020s_minus_2000_04": boot(l.loc[("frozen", m)] - e.loc[("frozen", m)], rng)}
            if m != "persistence":
                d[m]["retrained_minus_frozen_2020s"] = boot(l.loc[("retrained", m)] - l.loc[("frozen", m)], rng)
                d[m]["minus_persistence"] = boot(a.loc[("frozen", m)] - a.loc[("frozen", "persistence")], rng)
        d["gbm_wx_minus_gbm"] = boot(a.loc[("frozen", "gbm_wx")] - a.loc[("frozen", "gbm")], rng)
        d["oracle_minus_gbm_wx"] = boot(a.loc[("frozen", "gbm_wx_oracle")] - a.loc[("frozen", "gbm_wx")], rng)
        out[str(h)] = d
    return out


def main():
    rng = np.random.default_rng(0)
    res, sites = load(Path("results_x8"), REGIONS)
    res = res[res.site.isin(sites.site_no)]
    bad = outside(sites)
    managed = set(sites.site_no[sites.managed])
    keep_all = set(sites.site_no) - bad
    s = {"n_gauges": len(keep_all), "excluded_outside_state": sorted(bad),
         "n_without_managed": len(keep_all - managed), "managed_rule": REG.pattern,
         "all": compare(res, keep_all, rng), "without_managed": compare(res, keep_all - managed, rng),
         "by_region": {g: compare(res, keep_all & set(sites.site_no[sites.region == g]), rng) for g in REGIONS}}
    Path("results_x8/pooled_summary.json").write_text(json.dumps(s, indent=1))
    print(s["n_gauges"], s["n_without_managed"], s["excluded_outside_state"])
    for k in ("all", "without_managed"):
        for h in ("1", "7"):
            d = s[k][h]
            print(k, h, {m: d[m]["median_nse"] for m in ("persistence", "gbm", "gbm_wx", "gbm_wx_oracle")})
            for m in ("gbm", "gbm_wx", "gbm_wx_oracle"):
                print("   ", m, "drift", d[m]["frozen_drift_2020s_minus_2000_04"], "\n      retr-froz", d[m]["retrained_minus_frozen_2020s"])
            print("   wx-gbm", d["gbm_wx_minus_gbm"], "\n   oracle-wx", d["oracle_minus_gbm_wx"])


if __name__ == "__main__":
    main()
