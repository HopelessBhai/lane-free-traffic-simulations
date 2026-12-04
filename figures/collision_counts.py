from pathlib import Path
import csv
import matplotlib.pyplot as plt
from collections import defaultdict
import sys

source = Path(sys.argv[1])
out = Path("results/figures")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.05), sharey=True)
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.79, wspace=0.17)
ink = "#17354A"
for ax, p, label, accent, base in zip(
    axes,
    "ab",
    ["Acceleration", "Comfortable deceleration"],
    ["#00796F", "#AF481D"],
    [2.5, 2.0],
):
    groups = defaultdict(dict)
    with open(source / "sensitivity" / f"{p}.csv") as f:
        for r in csv.DictReader(f):
            if (
                r["varied"] in ("baseline", "bike")
                and r["population"] == "all"
                and float(r["demand"]) == 1.2
            ):
                x = round((float(r["factor"]) - 1) * 100)
                assert abs(base * (1 + x / 100) - float(r[p + "_bike"])) < 1e-8
                seed = int(r["seed"])
                assert seed not in groups[x]
                groups[x][seed] = int(r["overlap_events"])
    levels = list(range(-20, 21, 5))
    assert sorted(groups) == levels and all(
        sorted(g) == [1, 2, 3] for g in groups.values()
    )
    totals = [sum(groups[i].values()) for i in levels]
    assert (
        totals
        == ({"a": [1, 2, 0, 2, 3, 1, 5, 3, 5], "b": [2, 3, 3, 2, 3, 4, 1, 0, 2]}[p])
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE4E7")
    ax.bar(
        levels,
        totals,
        width=3.2,
        color=[ink if x == 0 else accent for x in levels],
        zorder=2,
    )
    for x, y in zip(levels, totals):
        ax.text(
            x,
            y + 0.13,
            str(y),
            ha="center",
            va="bottom",
            fontsize=12,
            color=ink,
            fontweight="bold",
        )
    ax.set_title(
        label + "   $" + p + "_{\\mathrm{bike}}$",
        fontsize=17,
        color=ink,
        fontweight="bold",
        pad=8,
    )
    ax.set_xticks(levels, [f"{i:+d}" if i else "0" for i in levels])
    ax.set_xlabel(
        f"Change from baseline (%)   ·   Baseline {base:.1f} m/s²",
        fontsize=12,
        color=ink,
        labelpad=7,
    )
    ax.tick_params(length=0, labelsize=11, colors=ink, pad=4)
    ax.set_ylim(0, 5.85)
    ax.set_yticks(range(6))
    ax.set_xlim(-23, 23)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A8B8BD")
axes[0].set_ylabel("Collision count", fontsize=14, color=ink)
fig.savefig(out / "bike_collision_counts.png", dpi=205, facecolor="white")
