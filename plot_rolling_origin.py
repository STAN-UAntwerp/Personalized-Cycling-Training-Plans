"""
Figures for the rolling-origin evaluation.

  per_athlete_mae.png   : per-athlete MAE of three methods (dot plot)
  forecasts_<athlete>.png: observed target, forecast origins and test-block forecasts
  mae_by_horizon.png    : MAE vs days after the forecast origin (needs a run with gap=0)

Usage: uv run python plot_rolling_origin.py --tag main
"""

from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_rolling_origin import PAPER_ID

# reference categorical slots 1-3 (validated all-pairs) + neutral ink for observed data
C = {"s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "ink": "#52514e", "grid": "#e4e3df"}
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": C["ink"],
        "axes.labelcolor": "#0b0b0b",
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    }
)
LABEL = {
    "persistence": "Persistence (last value)",
    "fitness_only:level": "Fitness-only (CTL₄₂)",
    "lasso:level": "Lasso (12 features)",
}


def per_athlete_plot(d: Path, keys=("persistence", "fitness_only:level", "lasso:level")):
    pa = pd.read_csv(d / "per_athlete.csv")
    mae = pa.pivot(index="athlete", columns="key", values="MAE")[list(keys)]
    mae = mae.sort_values(keys[0])
    fig, ax = plt.subplots(figsize=(3.4, 4.2), dpi=300)
    y = np.arange(len(mae))
    for i, (k, col, mk) in enumerate(zip(keys, [C["s1"], C["s2"], C["s3"]], ["o", "s", "D"])):
        ax.scatter(mae[k], y + (i - 1) * 0.22, s=18, color=col, marker=mk, label=LABEL.get(k, k), zorder=3,
                   edgecolor="white", linewidth=0.6)
    ax.set_yticks(y, [f"{a}" for a in mae.index])
    ax.set_ylabel("Athlete")
    ax.set_xlabel("Test MAE (W), days 29–56 after origin")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "per_athlete_mae.png")
    plt.close(fig)


def forecast_plot(d: Path, athlete_id: str, key="lasso:level", ref="persistence"):
    fc = pd.read_pickle(d / "forecasts.pkl")
    fc["key"] = np.where(fc["mode"] == "-", fc["method"], fc["method"] + ":" + fc["mode"])
    fa = fc[fc["athlete_id"] == athlete_id]
    obs = fa.drop_duplicates("date").set_index("date")["y"].sort_index()
    obs = obs.reindex(pd.date_range(obs.index.min(), obs.index.max()))  # gaps -> breaks
    fig, ax = plt.subplots(figsize=(6.8, 2.4), dpi=300)
    ax.plot(obs.index, obs.values, color=C["ink"], lw=1.0, label="Observed PO@HR$_{target}$")
    for i, (k, col, lab) in enumerate([(key, C["s1"], LABEL.get(key, key)),
                                       (ref, C["s2"], LABEL.get(ref, ref))]):
        for j, (_, blk) in enumerate(fa[fa["key"] == k].groupby("origin_id")):
            blk = blk.sort_values("date")
            ax.plot(blk["date"], blk["pred"], color=col, lw=2 if i == 0 else 1.2,
                    ls="-" if i == 0 else "--", label=lab if j == 0 else None)
    origins = fa["origin"].drop_duplicates()
    ax.plot(origins, np.full(len(origins), np.nanmin(obs.values) - 4), "|", color=C["ink"],
            ms=6, label="Forecast origin")
    ax.set_ylabel("Power (W)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.tight_layout()
    fig.savefig(d / f"forecasts_athlete{PAPER_ID.get(athlete_id, athlete_id[:8])}.png")
    plt.close(fig)


def horizon_plot(d: Path, keys=("persistence", "fitness_only:level", "lasso:level")):
    h = pd.read_csv(d / "mae_by_horizon.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    for k, col in zip(keys, [C["s1"], C["s2"], C["s3"]]):
        ax.plot(h.index, h[k], color=col, lw=2, label=LABEL.get(k, k))
    ax.axvspan(29, 56, color=C["grid"], alpha=0.5, lw=0, label="Primary test window")
    ax.set_xlabel("Days after forecast origin")
    ax.set_ylabel("MAE (W)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(d / "mae_by_horizon.png")
    plt.close(fig)


@click.command()
@click.option("--tag", default="main")
@click.option("--horizon_tag", default=None)
def main(tag, horizon_tag):
    d = Path("results_revision/rolling_origin") / tag
    per_athlete_plot(d)
    for a in ["00b8b415-0abd-42d6-ac3e-0d122ba63fc3", "internal_1"]:
        forecast_plot(d, a)
    if horizon_tag:
        horizon_plot(Path("results_revision/rolling_origin") / horizon_tag)


if __name__ == "__main__":
    main()
