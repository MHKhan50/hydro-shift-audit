"""Figures for the paper, from the result files in this repository (run from the repository root)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

B, Y, R, G = "#1f5fbf", "#f2c12e", "#d62728", "#7cc47c"
OUT = Path("paper")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
CAM = pd.read_csv("results_camels/site_year_scores.csv.gz")
S = json.load(open("results_camels/summary.json"))["results"]


def per_year():
    m = CAM.groupby(["horizon", "scheme", "model", "year"]).nse.median()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    for ax, h in zip(axes, (1, 7)):
        for (sch, mod, lab, col, ls) in [("frozen", "gbm", "boosting, frozen on 1981-95", B, "-"),
                                         ("retrained", "gbm", "boosting, retrained yearly", Y, "--"),
                                         ("frozen", "persistence", "persistence", R, ":"),
                                         ("frozen", "gbm_wx_oracle", "boosting + observed rain ahead", G, "-")]:
            s = m.loc[(h, sch, mod)]
            ax.plot(s.index, s.values, ls, color=col, lw=1.8, label=lab)
        ax.set_title(f"{h} day{'s' if h > 1 else ''} ahead"); ax.set_xlabel("test year"); ax.grid(alpha=.3)
        ax.set_xticks(range(1996, 2015, 3))
    axes[0].set_ylabel("median NSE over 602 basins")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=8, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "fig_skill_by_year.pdf")


def inputs():
    x8 = json.load(open("results_x8/pooled_summary.json"))["all"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    def bars(ax, H, rows, title):
        w = 0.26; x = np.arange(len(H))
        for i, (lab, col, get) in enumerate(rows):
            v = np.array([get(h)[0] for h in H]); lo = np.array([get(h)[1] for h in H]); hi = np.array([get(h)[2] for h in H])
            ax.bar(x + (i - 1) * w, v, w - .02, color=col, label=lab, yerr=[v - lo, hi - v], capsize=2.5, ecolor="#333")
        ax.set_xticks(x, [f"{h} day{'s' if h != '1' else ''}" for h in H]); ax.set_title(title); ax.axhline(0, color="#333", lw=.6)
        ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
    t = lambda d: (d["mean"], d["lo"], d["hi"])
    bars(axes[0], ["1", "7"], [("past rain and temperature", B, lambda h: t(x8[h]["gbm_wx_minus_gbm"])),
                                ("observed rain ahead (upper bound)", G, lambda h: t(x8[h]["oracle_minus_gbm_wx"])),
                                ("yearly retraining, 2020-24", Y, lambda h: t(x8[h]["gbm_wx"]["retrained_minus_frozen_2020s"]))],
         "187 USGS gauges, 2000-2024")
    bars(axes[1], ["1", "7", "14"], [("past rain and temperature", B, lambda h: t(S[h]["gbm_wx_minus_gbm"])),
                                     ("observed rain ahead (upper bound)", G, lambda h: t(S[h]["gbm_wx_oracle_minus_gbm"])),
                                     ("yearly retraining, 2010-14", Y, lambda h: t(S[h]["gbm_retrained_minus_frozen_2020s"]))],
         "602 CAMELS basins, 1996-2014")
    axes[0].set_ylabel("mean NSE gain over sites (95% CI)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, ["past rain and temperature", "observed rain ahead (upper bound)", "yearly retraining (last five test years)"],
               frameon=False, fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "fig_inputs.pdf")


def basin_gains():
    r = CAM[(CAM.model == "gbm") & (CAM.year >= 2010)]
    late = r.groupby(["horizon", "scheme", "site"]).nse.median().unstack("scheme")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for h, col in ((7, B), (14, Y)):
        g = (late.loc[h].retrained - late.loc[h].frozen).sort_values().to_numpy()
        ax.plot(np.linspace(0, 100, len(g)), g, color=col, lw=1.8, label=f"{h} days: mean {g.mean():+.3f}, improved {np.mean(g > 0):.0%}")
    ax.axhline(0, color="#333", lw=.6); ax.set_ylim(-0.3, 1.0)
    ax.set_xlabel("basins, ranked by gain (%)"); ax.set_ylabel("retrained minus frozen NSE, 2010-14")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_basin_gains.pdf")
    return {h: float((late.loc[h].retrained - late.loc[h].frozen).clip(upper=1.0).gt(0.3).mean()) for h in (7, 14)}


def sensitivity():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s", "camels_sensitivity_figure.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.main(out=str(OUT / "fig_sensitivity.pdf"))


def floods():
    raw = json.load(open("results_camels_raw/summary.json"))["results"]
    H = ["1", "7", "14"]; x = np.arange(3); w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, src, title in ((axes[0], S, "NSE on log flow (weights low flows)"), (axes[1], raw, "NSE on flow (weights floods)")):
        for i, (mod, lab, col) in enumerate([("frozen_persistence", "persistence", R), ("retrained_gbm", "boosting", B),
                                             ("retrained_gbm_wx", "+ past weather", Y), ("retrained_gbm_wx_oracle", "+ observed rain ahead", G)]):
            ax.bar(x + (i - 1.5) * w, [src[h][mod]["median_nse"] for h in H], w - .02, color=col, label=lab)
        ax.set_xticks(x, ["1 day", "7 days", "14 days"]); ax.set_title(title); ax.axhline(0, color="#333", lw=.6)
        ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True); ax.set_ylim(-0.7, 1.0)
    axes[0].set_ylabel("median NSE over 602 basins")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=8, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / "fig_floods.pdf")


def rain_noise(out=OUT / "fig_rain_noise.pdf"):
    runs = [(0.0, "results_camels"), (0.5, "results_camels_rain05"), (1.0, "results_camels_rain10"), (2.0, "results_camels_rain20")]
    R = [(sd, json.load(open(f"{d}/summary.json"))["results"]) for sd, d in runs]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for h, col in (("1", G), ("7", B), ("14", Y)):
        x = [sd for sd, _ in R]
        v = np.array([r[h]["gbm_wx_oracle_minus_gbm"]["mean"] for _, r in R])
        lo = np.array([r[h]["gbm_wx_oracle_minus_gbm"]["lo"] for _, r in R]); hi = np.array([r[h]["gbm_wx_oracle_minus_gbm"]["hi"] for _, r in R])
        lab = f"{h} day{'s' if h != '1' else ''}"
        ax.plot(x, v, "o-", color=col, lw=1.8, label=f"rain forecast, {lab}")
        ax.fill_between(x, lo, hi, color=col, alpha=.25, lw=0)
        ax.axhline(S[h]["gbm_retrained_minus_frozen_2020s"]["mean"], color=col, ls="--", lw=1.2, label=f"yearly retraining, {lab}")
    ax.set_xticks([0, .5, 1, 2], ["perfect\n(0)", "0.5\n(x1.6)", "1.0\n(x2.7)", "2.0\n(x7.4)"])
    ax.set_xlabel("error of the rain forecast (log-normal sd; typical multiplicative error)")
    ax.set_ylabel("mean NSE gain over flow-only boosting")
    ax.grid(alpha=.3); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    fig.tight_layout(); fig.savefig(out)
    if str(out).endswith(".pdf"):
        fig.savefig(Path("results_camels") / "rain_noise.png", dpi=150)


if __name__ == "__main__":
    per_year(); inputs(); print(basin_gains()); sensitivity(); floods(); rain_noise()
