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
RV = json.load(open("results_camels/rain_vs_retraining.json"))["levels"]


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
                                     ("observed rain ahead (upper bound)", G, lambda h: t(RV["0.0"]["horizons"][h]["rain_gain_all_years"])),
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
    sds = [0.0, 0.5, 1.0, 2.0]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, h in zip(axes, ("7", "14")):
        r = [RV[str(sd)]["horizons"][h] for sd in sds]
        get = lambda k, f: np.array([x[k][f] for x in r])
        rt = r[0]["retraining_gain_gbm_late"]
        ax.axhspan(rt["lo"], rt["hi"], color=Y, alpha=.25, lw=0)
        ax.axhline(rt["mean"], color=Y, ls="--", lw=1.6, label="yearly retraining, mean over basins")
        ax.fill_between(sds, get("rain_gain_late", "lo"), get("rain_gain_late", "hi"), color=B, alpha=.2, lw=0)
        ax.plot(sds, get("rain_gain_late", "mean"), "o-", color=B, lw=1.8, label="rain forecast, mean over basins")
        ax.fill_between(sds, get("rain_minus_retraining_late", "median_lo"), get("rain_minus_retraining_late", "median_hi"),
                        color=G, alpha=.3, lw=0)
        ax.plot(sds, get("rain_minus_retraining_late", "median"), "s-", color=G, lw=1.8,
                label="rain forecast minus retraining, median basin")
        ax.axhline(0, color="#333", lw=.6)
        ax.set_xticks(sds, ["perfect", "\u00d71.6", "\u00d72.7", "\u00d77.4"])
        ax.set_title(f"{h} days ahead"); ax.grid(alpha=.3); ax.set_axisbelow(True)
        ax.set_xlabel("typical error of the rain forecast")
    axes[0].set_ylabel("NSE gain, 2010-14 (95% CI)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out)
    if str(out).endswith(".pdf"):
        fig.savefig(Path("results_camels") / "rain_noise.png", dpi=150)


def lstm(out=OUT / "fig_lstm.pdf"):
    """The rain-against-retraining comparison of Figure 5, repeated with the multi-basin LSTM."""
    LS = json.load(open("results_camels_lstm/summary.json"))["horizons"]
    sds = [0.0, 0.5, 1.0, 2.0]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, h in zip(axes, ("7", "14")):
        r = [LS[h]["rain"][str(sd)] for sd in sds]
        get = lambda k, f: np.array([x[k][f] for x in r])
        rt = LS[h]["retraining_gain_late_seed0"]
        ax.axhspan(rt["lo"], rt["hi"], color=Y, alpha=.25, lw=0)
        ax.axhline(rt["mean"], color=Y, ls="--", lw=1.6, label="yearly retraining, mean over basins")
        ax.fill_between(sds, get("rain_gain_late", "lo"), get("rain_gain_late", "hi"), color=B, alpha=.2, lw=0)
        ax.plot(sds, get("rain_gain_late", "mean"), "o-", color=B, lw=1.8, label="rain forecast, mean over basins")
        ax.fill_between(sds, get("rain_minus_retraining_late", "median_lo"), get("rain_minus_retraining_late", "median_hi"),
                        color=G, alpha=.3, lw=0)
        ax.plot(sds, get("rain_minus_retraining_late", "median"), "s-", color=G, lw=1.8,
                label="rain forecast minus retraining, median basin")
        ax.axhline(0, color="#333", lw=.6)
        ax.set_xticks(sds, ["perfect", "\u00d71.6", "\u00d72.7", "\u00d77.4"])
        ax.set_title(f"LSTM, {h} days ahead"); ax.grid(alpha=.3); ax.set_axisbelow(True)
        ax.set_xlabel("typical error of the rain forecast")
    axes[0].set_ylabel("NSE gain, 2010-14 (95% CI)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=8, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out)
    fig.savefig(Path("results_camels_lstm") / "rain_vs_retraining_lstm.png", dpi=150)


if __name__ == "__main__":
    per_year(); inputs(); print(basin_gains()); sensitivity(); floods(); rain_noise(); lstm()
