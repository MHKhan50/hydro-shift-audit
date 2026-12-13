"""Retraining gain of boosting (flow only) on CAMELS under each sensitivity setting, with 95% bootstrap intervals."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [
    ("Retraining window (NSE on log flow)", [("results_camels_w5", "5 years", "#f2c12e"),
                                             ("results_camels_w10", "10 years", "#7cc47c"),
                                             ("results_camels", "15 years (main)", "#1f5fbf")]),
    ("Boosting size and score (15-year window)", [("results_camels_gbm_small", "small boosting", "#f2c12e"),
                                                  ("results_camels", "default (main)", "#1f5fbf"),
                                                  ("results_camels_gbm_large", "large boosting", "#7cc47c"),
                                                  ("results_camels_raw", "NSE on flow (peaks)", "#d62728")]),
]
KEY = "gbm_retrained_minus_frozen_2020s"


def main(out="results_camels/camels_sensitivity.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)
    for ax, (title, runs) in zip(axes, PANELS):
        n = len(runs); w = 0.8 / n
        for i, (d, lab, col) in enumerate(runs):
            r = json.load(open(f"{d}/summary.json"))["results"]; H = list(r)
            v = np.array([r[h][KEY]["mean"] for h in H])
            lo = np.array([r[h][KEY]["lo"] for h in H]); hi = np.array([r[h][KEY]["hi"] for h in H])
            x = np.arange(len(H)) + (i - (n - 1) / 2) * w
            ax.bar(x, v, w - 0.02, color=col, label=lab)
            ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333", capsize=3, lw=0.8)
        ax.set_xticks(np.arange(len(H)), [f"{h} day" + ("s" if h != "1" else "") for h in H])
        ax.set_title(title, fontsize=10); ax.axhline(0, color="#333", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Retrained minus frozen, 2010-14\n(mean NSE gain over 602 basins, 95% CI)")
    fig.tight_layout(); fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main()
