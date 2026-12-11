"""Compare observed and replayed car speed and all-class longitudinal spacing."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

source = Path(sys.argv[1]) / "corridors"
corridors = ["pneuma_1", "pneuma_2", "pneuma_3", "songdo_A", "songdo_B", "songdo_C"]
values = {}
for corridor in corridors:
    with (source / corridor / "metrics.csv").open() as file:
        rows = {(r["name"], r["group"]): r for r in csv.DictReader(file)}
    for key in [("speed", "car/seed42"), ("gap", "all/seed42")]:
        row = rows[key]
        values[corridor, key] = float(row["mean_ref"]), float(row["mean_sim"])

navy, teal, muted = "#17354A", "#00796F", "#4D6470"
positions = [5.4, 4.4, 3.4, 1.8, 0.8, -0.2]
labels = ["Athens 1", "Athens 2", "Athens 3", "Songdo A", "Songdo B", "Songdo C"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
fig.subplots_adjust(left=0.14, right=0.98, top=0.76, bottom=0.19, wspace=0.16)
fig.text(
    0.14,
    0.95,
    "IAM reproduced two differences across the six replay windows",
    fontsize=17,
    fontweight="bold",
    color=navy,
    va="top",
)
legend = [
    Line2D(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=7,
        markerfacecolor="white",
        markeredgecolor=navy,
        markeredgewidth=1.6,
        label="Observed",
    ),
    Line2D(
        [],
        [],
        linestyle="none",
        marker="D",
        markersize=6,
        color=teal,
        label="IAM replay",
    ),
]
fig.legend(
    handles=legend,
    loc="upper left",
    bbox_to_anchor=(0.131, 0.886),
    frameon=False,
    ncol=2,
    labelcolor=navy,
    fontsize=10,
)
for ax, key, title, x_label, limits in zip(
    axes,
    [("speed", "car/seed42"), ("gap", "all/seed42")],
    ["Mean car speed", "Mean longitudinal spacing"],
    ["Speed (m/s)", "Center-to-center distance (m)"],
    [(7, 14.6), (6.6, 14)],
):
    ax.axhspan(2.6, 6.05, color="#F3F6F8", zorder=0)
    ax.axhspan(-0.8, 2.6, color="#ECF5F2", zorder=0)
    ax.axhline(2.6, color="white", lw=2)
    ax.grid(axis="x", color="#DDE5E7")
    for corridor, y in zip(corridors, positions):
        obs, sim = values[corridor, key]
        ax.plot([obs, sim], [y, y], color="#8CA0AB", lw=2, zorder=2)
        ax.scatter(
            obs,
            y,
            marker="o",
            s=52,
            facecolor="white",
            edgecolor=navy,
            linewidth=1.6,
            zorder=3,
        )
        ax.scatter(sim, y, marker="D", s=42, color=teal, zorder=3)
    ax.set_title(title, loc="left", color=navy, fontsize=13, fontweight="bold", pad=9)
    ax.set(xlim=limits, ylim=(-0.8, 6.05))
    ax.set_yticks(positions, labels)
    ax.tick_params(length=0, colors=navy, labelsize=10, pad=5)
    ax.set_xlabel(x_label, color=navy, labelpad=7, fontsize=11)
    ax.spines[:].set_visible(False)
fig.text(
    0.14,
    0.053,
    "Each row is one observed window and its calibrated replay. Spacing uses all vehicle classes across lanes.",
    fontsize=9,
    color=muted,
)
fig.savefig(
    Path("results/figures/athens_songdo_replay_contrast.png"),
    dpi=210,
    facecolor="white",
)
