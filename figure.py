"""Median skill across gauges by year: frozen and retrained gradient boosting against persistence."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pooled import load

res, _ = load()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
for ax, h in zip(axes, (1, 7)):
    x = res[res.horizon == h]
    for (scheme, model), c, ls, lab in [(("frozen", "persistence"), "#E8B500", "-", "Persistence"),
                                         (("frozen", "gbm"), "#1F5FAD", "-", "Boosting, frozen on 1985-99"),
                                         (("retrained", "gbm"), "#C8312B", "--", "Boosting, retrained yearly")]:
        y = x[(x.scheme == scheme) & (x.model == model)].groupby("year").nse.median()
        ax.plot(y.index, y.values, color=c, ls=ls, lw=2, label=lab)
    ax.set_title(f"{h}-day-ahead forecast", fontsize=11)
    ax.set_xlabel("Year"); ax.grid(alpha=.3)
axes[0].set_ylabel("Median NSE across 72 gauges (log flow)")
axes[1].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig("results/skill_by_year.png", dpi=150)
