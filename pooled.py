"""Pool the three regional runs: paired differences by gauge with bootstrap intervals."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

REG = re.compile(r"CANAL|\bPH\b|POWERHOUSE|REGULATING|\bDAM\b|RESERVOIR|TOTAL FLOW", re.I)


def load(root=Path("results"), regions=("east", "central", "west")):
    res, sites = [], []
    for reg in regions:
        r = pd.read_csv(root / reg / "site_year_scores.csv", dtype={"site": str}); r["region"] = reg
        s = pd.read_csv(root / reg / "sites_used.csv", dtype={"site_no": str}); s["region"] = reg
        res.append(r); sites.append(s)
    sites = pd.concat(sites); sites["managed"] = sites.station_nm.str.contains(REG)
    return pd.concat(res), sites


def boot(v, rng, n=4000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = rng.choice(v, (n, len(v))).mean(1)
    return {"mean": round(float(v.mean()), 4), "lo": round(float(np.quantile(b, .025)), 4),
            "hi": round(float(np.quantile(b, .975)), 4), "n": int(len(v)), "share_positive": round(float((v > 0).mean()), 2)}


def compare(res, keep, rng):
    out = {}
    r = res[res.site.isin(keep)]
    for h in (1, 7):
        x = r[r.horizon == h]
        med = lambda q: x[q].groupby(["scheme", "model", "site"]).nse.median().unstack("site")
        allm, early, late = med(x.year > 0), med(x.year <= 2004), med(x.year >= 2020)
        d = {}
        for m in ("persistence", "ridge", "gbm"):
            d[f"{m}_median_nse"] = round(float(allm.loc[("frozen", m)].median()), 3)
            d[f"{m}_frozen_drift_2020s_minus_2000_04"] = boot(late.loc[("frozen", m)] - early.loc[("frozen", m)], rng)
        for m in ("ridge", "gbm"):
            d[f"{m}_retrained_minus_frozen_2020s"] = boot(late.loc[("retrained", m)] - late.loc[("frozen", m)], rng)
            d[f"{m}_frozen_minus_persistence"] = boot(allm.loc[("frozen", m)] - allm.loc[("frozen", "persistence")], rng)
        out[str(h)] = d
    return out


def main():
    rng = np.random.default_rng(0)
    res, sites = load()
    all_sites, natural = sites.site_no, sites.site_no[~sites.managed]
    s = {"n_gauges": int(len(all_sites)), "n_unmanaged": int(len(natural)),
         "managed_rule": REG.pattern, "managed_gauges": sites.loc[sites.managed, "station_nm"].tolist(),
         "all": compare(res, set(all_sites), rng), "unmanaged_only": compare(res, set(natural), rng),
         "by_region": {g: compare(res, set(sites.site_no[sites.region == g]), rng) for g in ("east", "central", "west")}}
    Path("results/pooled_summary.json").write_text(json.dumps(s, indent=1))
    for k in ("all", "unmanaged_only"):
        for h in ("1", "7"):
            d = s[k][h]
            print(k, h, d["gbm_median_nse"], "drift", d["gbm_frozen_drift_2020s_minus_2000_04"], "\n   retr-froz", d["gbm_retrained_minus_frozen_2020s"], "\n   ridge r-f", d["ridge_retrained_minus_frozen_2020s"], "\n   gbm-pers", d["gbm_frozen_minus_persistence"])
    print(s["n_unmanaged"], s["managed_gauges"])


if __name__ == "__main__":
    main()
