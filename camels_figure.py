"""Figure from results_camels/summary.json: median NSE by horizon, and the gains of rain and of retraining."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results_camels"
s = json.load(open(f"{d}/summary.json")); H = list(s["results"])
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3)); x = np.arange(len(H)); w = .2
for i, (k, lab, c) in enumerate([("retrained_persistence", "persistence", "#e8b400"), ("retrained_gbm", "boosting, flow only", "#1f5fb4"),
                                 ("retrained_gbm_wx", "+ past rain and temperature", "#7cc96f"),
                                 ("retrained_gbm_wx_oracle", "+ observed rain in the forecast window", "#c62828")]):
    ax[0].bar(x + (i - 1.5) * w, [s["results"][h][k]["median_nse"] for h in H], w - .02, color=c, label=lab)
ax[0].set_title("Median NSE over basins (retrained models, 1996-2014)"); ax[0].set_ylabel("NSE on log flow")
for i, (k, lab, c) in enumerate([("gbm_retrained_minus_frozen_2020s", "retraining (2010-14)", "#1f5fb4"),
                                 ("gbm_wx_minus_gbm", "past weather", "#7cc96f"),
                                 ("gbm_wx_oracle_minus_gbm", "observed rain ahead", "#c62828")]):
    v = np.array([s["results"][h][k]["mean"] for h in H])
    err = [v - [s["results"][h][k]["lo"] for h in H], np.array([s["results"][h][k]["hi"] for h in H]) - v]
    ax[1].bar(x + (i - 1) * .27, v, .25, color=c, yerr=err, capsize=3, ecolor="#555", label=lab)
ax[1].set_title("Mean NSE gain over basins (95% CI)")
for a in ax:
    a.set_xticks(x, [f"{h} day" + ("s" if h != "1" else "") for h in H]); a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", alpha=.3); a.set_axisbelow(True); a.legend(frameon=False, fontsize=8, loc="upper left")
ax[0].set_ylim(0, 1.35)
fig.tight_layout(); fig.savefig(f"{d}/camels.png", dpi=150)
