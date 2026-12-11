from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

source = Path(sys.argv[1])
root = Path("results/figures")
navy = "#17354A"
teal = "#00796F"
orange = "#B24E21"
muted = "#4D6470"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#ADBAC1",
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(root / name, dpi=205)
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color="#DCE4E7", lw=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)


def couple():
    return plt.subplots(
        1,
        2,
        figsize=(10.7, 3.12),
        gridspec_kw={
            "left": 0.075,
            "right": 0.987,
            "bottom": 0.22,
            "top": 0.83,
            "wspace": 0.31,
        },
    )


with np.load(source / "corridors/athens_tracks.npz") as tracks:
    fig, ax = plt.subplots(figsize=(5.1, 5.55))
    fig.subplots_adjust(0, 0, 1, 1)
    for key in tracks.files:
        xy = tracks[key]
        bike = key.endswith("_bike")
        ax.plot(
            *xy.T, color=teal if bike else navy, alpha=0.22 if bike else 0.16, lw=0.8
        )
ax.set_aspect("equal")
ax.axis("off")
ax.margins(0.01)
save(fig, "athens_tracks.png")
# Road geometry drawn in presentation coordinates, traffic up the page.
fig, ax = plt.subplots(figsize=(4.55, 4))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(-2.15, 2.15), ylim=(-0.3, 3.6))
ax.axis("off")
ax.axvspan(-1.75, 1.75, color="#EEF3F4")
for x in (-1.75, 1.75):
    ax.axvline(x, color=muted, lw=2)
for x, y, w, h, c, label in [
    (-0.32, 0.15, 0.73, 1.04, teal, "Ego"),
    (-0.42, 2.19, 0.73, 1.04, navy, "Leader"),
    (0.9, 1.55, 0.32, 0.63, orange, "Bike"),
]:
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.09", color=c
        )
    )
    if label == "Bike":
        ax.text(x, y - 0.11, label, ha="center", va="top", color=orange, weight="bold")
    else:
        ax.text(
            x,
            y + h / 2,
            label,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=11,
        )
ax.annotate(
    "",
    xy=(-0.32, 2.18),
    xytext=(-0.32, 1.2),
    arrowprops={"arrowstyle": "<->", "color": muted, "lw": 1.3},
)
ax.text(-0.50, 1.66, "gap", va="center", ha="right")
for end, label in [((-1.45, 0.32), "X"), ((-1.05, 0.77), "Y")]:
    ax.annotate(
        "", xy=end, xytext=(-1.05, 0.32), arrowprops={"arrowstyle": "->", "color": navy}
    )
    ax.text(end[0] - 0.03, end[1] + 0.04, label, ha="right", fontsize=10)
save(fig, "following_geometry.png")

fig, axes = couple()
with np.load(source / "corridors/songdo_cdf.npz") as data:
    for ax, metric, title, xlabel, limit in zip(
        axes,
        ["speed", "gap"],
        ["Vehicle speed", "Longitudinal centre gap"],
        ["Speed (m/s)", "Centre-to-centre distance (m)"],
        [(5, 24), (0, 55)],
    ):
        for label, color, name, ls in [
            ("observed", navy, "Observed", "-"),
            ("iam", orange, "IAM replay", "--"),
        ]:
            ax.step(
                *data[label + "_" + metric].T,
                where="post",
                color=color,
                lw=2.2,
                label=name,
                ls=ls,
            )
        ax.set(xlim=limit, ylim=(-0.02, 1.04), xlabel=xlabel, yticks=[0, 0.5, 1])
        ax.set_title(
            title + "  ·  KS " + format(data["ks_" + metric], ".2f"), loc="left"
        )
        style(ax)
axes[0].set_ylabel("Cumulative fraction")
axes[0].legend(loc="lower right", fontsize=10)
save(fig, "songdo_comparison.png")
df = pd.read_csv(source / "corridors/params_compare.csv")
fig, axes = couple()
for ax, k, title, xlim in zip(
    axes,
    ["v0_car", "s0_car"],
    ["Desired speed (m/s)", "Minimum bumper gap (m)"],
    [(7.5, 15), (0.56, 3.68)],
):
    for i, (group, col) in enumerate([("pNEUMA", navy), ("Songdo", teal)]):
        mask = df.dataset == group
        vals = df.loc[mask, k].to_numpy()
        ax.hlines(i, min(vals), max(vals), color=col, lw=2)
        rows = np.full(3, i, dtype=float)
        if k == "s0_car" and group == "pNEUMA":
            rows += [0, 0.045, -0.045]
        ax.scatter(vals, rows, s=48, c=col, zorder=3)
        for j, (_, row) in enumerate(df[mask].iterrows()):
            text = row.label if group == "pNEUMA" else row.site
            if k == "v0_car" and group == "pNEUMA":
                shifts = [(-3, 10), (7, 10), (0, -19)]
                off = shifts[j]
            elif k == "s0_car" and group == "pNEUMA":
                off = [(0, 10), (-1, 10), (-1, -18)][j]
            else:
                off = (0, 10)
            ax.annotate(
                text,
                (row[k], rows[j]),
                xytext=off,
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=col,
            )
    ax.set(
        xlim=xlim, ylim=(-0.45, 1.49), yticks=[0, 1], yticklabels=["Athens", "Songdo"]
    )
    ax.set_title(title, loc="left")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#DCE4E7", lw=0.65)
save(fig, "car_desired_speed_minimum_gap.png")
tr = np.load(source / "platoon/trajectories.npz")
fig, axes = couple()
for i, title, ylab in [
    (0, "Bumper gap", "Gap change (cm)"),
    (1, "Speed", "Speed change (cm/s)"),
]:
    ax = axes[i]
    ax.axvline(10, ls=":", lw=1, color=muted)
    for k, col, ls, lab in [
        ("pair", navy, "-", "Original lateral position"),
        ("combined", orange, "--", "2 cm nearer the edge"),
    ]:
        t = tr[k + "_t"]
        state = tr[k + "_state"][:, 0, i]
        ax.plot(t, 100 * (state - state[0]), color=col, lw=2.3, ls=ls, label=lab)
    ax.set(xlim=(7, 30), xlabel="Time (s)", ylabel=ylab)
    ax.set_title(title, loc="left")
    style(ax)
axes[0].legend(fontsize=10, loc="upper right")
save(fig, "pair_recovery.png")
