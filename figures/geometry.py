from pathlib import Path
import sys, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse
from iam.core.config import SimulationConfig

source = Path(sys.argv[1])
out = Path("results/figures")
navy = "#17354A"
teal = "#00796F"
orange = "#B24E21"
muted = "#556B77"
road = "#EDF2F2"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": navy})


def rounded(ax, x, y, ww, hh, c, r=0.15, ec=None, lw=0.8):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            ww,
            hh,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=c,
            edgecolor=ec or c,
            linewidth=lw,
        )
    )


def vehicle(ax, x, y, ww, ll, kind, c):
    # Top view, front of the vehicle at the top.
    x0 = x - ww / 2
    if kind == "Motorcycle":
        for hpos in [0.03, 0.69]:
            rounded(ax, x - 0.13 * ww, y + ll * hpos, 0.26 * ww, 0.28 * ll, navy, 0.07)
        rounded(ax, x - 0.30 * ww, y + 0.19 * ll, 0.60 * ww, 0.61 * ll, c, 0.12)
        ax.add_patch(Ellipse((x, y + 0.52 * ll), ww * 0.53, ll * 0.33, color="#E9CABC"))
        ax.plot(
            [x0 + 0.04 * ww, x0 + 0.96 * ww],
            [y + 0.73 * ll, y + 0.73 * ll],
            lw=2.2,
            color=navy,
        )
    else:
        rounded(ax, x0, y, ww, ll, c, min(0.36, ww * 0.14))
        if kind == "Truck":
            rounded(ax, x0 + 0.07, y + 0.07, ww - 0.14, ll * 0.69, "#CDD8DA", 0.12)
            for yy in np.linspace(y + 0.55, y + ll * 0.65, 9):
                ax.plot([x0 + 0.19, x0 + ww - 0.19], [yy, yy], color="#B0BFC3", lw=0.7)
            rounded(
                ax, x0 + 0.12, y + ll * 0.83, ww - 0.24, ll * 0.076, "#C0DEE1", 0.08
            )
        else:
            rounded(
                ax, x0 + 0.15 * ww, y + ll * 0.49, 0.7 * ww, 0.34 * ll, "#BEDADF", 0.22
            )
            rounded(
                ax, x0 + 0.14 * ww, y + 0.16 * ll, 0.72 * ww, 0.19 * ll, "#B1CCD3", 0.18
            )


def output(fig, name):
    fig.savefig(out / name, dpi=205, facecolor="white")
    plt.close(fig)


cfg = SimulationConfig.lanes_iam()
fig, axs = plt.subplots(1, 3, figsize=(11.7, 3.6))
fig.subplots_adjust(0, 0.025, 1, 0.975, wspace=0.045)
for ax, kind, p, c in zip(
    axs,
    ["Motorcycle", "Car", "Truck"],
    [cfg.bike, cfg.car, cfg.truck],
    [orange, teal, navy],
):
    ax.set(xlim=(-5.75, 5.75), ylim=(-0.5, 9.7), aspect="equal")
    ax.axis("off")
    vehicle(ax, -3, 4.6 - p.length / 2, p.width, p.length, kind, c)
    ax.text(-0.75, 7.3, kind, fontsize=17, fontweight="bold", va="center")
    ax.text(-0.75, 5.65, f"{p.length:g} m × {p.width:g} m", fontsize=14, va="center")
    ax.text(-0.75, 4.65, "length × width", color=muted, fontsize=10)
    ax.text(-0.75, 2.65, f"{p.T:g} s", fontsize=16, fontweight="bold", color=teal)
    ax.text(-0.75, 1.65, "desired headway", color=muted, fontsize=10)
output(fig, "class_footprints.png")
c = json.loads((source / "corridors/songdo_geometry.json").read_text())
paths = np.load(source / "corridors/songdo_paths.npz")
fig = plt.figure(figsize=(6.6, 4.38))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
ax.axis("off")
ax.set_aspect("equal")
for k in paths.files:
    x, y = paths[k].T
    ax.plot(x, y, color="#8395A1", alpha=0.46, lw=0.67)
    xx = x.copy()
    yy = y.copy()
    keep = (x >= c["x_min"]) & (x <= c["x_max"]) & (abs(y) <= c["y_half_width"])
    xx[~keep] = np.nan
    yy[~keep] = np.nan
    ax.plot(xx, yy, color=teal, lw=1, alpha=0.85)
ax.add_patch(
    Rectangle(
        (c["x_min"], -c["y_half_width"]),
        c["road_len"],
        2 * c["y_half_width"],
        facecolor="none",
        edgecolor=teal,
        linewidth=1.5,
    )
)
ax.annotate(
    "90 m exit corridor",
    xy=(17, -6),
    xytext=(0, -42),
    ha="center",
    color=teal,
    weight="bold",
    fontsize=13,
    arrowprops=dict(arrowstyle="->", color=teal, lw=1.4),
)
ax.set_xlim(-180, 72)
ax.set_ylim(-77, 77)
output(fig, "songdo_exit_paths.png")
# The sensitivity snapshot uses the saved front-bumper coordinates and model dimensions.
z = np.load(source / "sensitivity/v0/runs/baseline_1.00_q1.20_seed1.npz")
idx = np.isclose(z["t"], 90.0)
print("Snapshot classes", np.unique(z["type"][idx], return_counts=True))
from iam.core.fleet import TYPE_CAR, TYPE_TRUCK, TYPE_BIKE

params = {
    TYPE_CAR: (cfg.car, teal),
    TYPE_TRUCK: (cfg.truck, navy),
    TYPE_BIKE: (cfg.bike, orange),
}
fig, axes = plt.subplots(2, 1, figsize=(11.1, 3.62))
fig.subplots_adjust(left=0.035, right=0.97, bottom=0.075, top=0.88, hspace=0.89)
for ax in axes:
    ax.set(xlim=(-1, 104), ylim=(-5.8, 5.8), aspect="equal")
    ax.axis("off")
    ax.axhspan(-4.65, 4.65, color=road)
    ax.hlines([-4.65, 4.65], -1, 104, color="#94A7AB", lw=1.0)
for front, y, typ in zip(z["u"][idx], z["v"][idx], z["type"][idx]):
    p, col = params[int(typ)]
    if 0 < front < 105:
        rounded(
            axes[0], front - p.length, y - p.width / 2, p.length, p.width, col, 0.21
        )
axes[0].set_title("Mixed stream at 90 s", loc="left", fontsize=14, weight="bold", pad=3)
# Second view is a schematic at the equilibrium gap with an identified kick (not drawn to magnitude).
for i in range(6):
    x = 3 + i * (4.5 + 13.794209)
    rounded(
        axes[1],
        x,
        1.8 - 0.9,
        4.5,
        1.8,
        orange if i == 4 else navy if i == 5 else teal,
        0.24,
    )
axes[1].set_title(
    "Controlled platoon at the start of the disturbance",
    loc="left",
    fontsize=14,
    weight="bold",
    pad=3,
)
axes[1].annotate(
    "First follower",
    xy=(3 + 4 * (4.5 + 13.794209) + 2.25, 1.8),
    xytext=(68, -3.4),
    fontsize=9,
    va="center",
    ha="right",
    color=orange,
    arrowprops=dict(arrowstyle="-", lw=1, color=orange),
)
axes[1].text(96, -2.3, "Leader", color=navy, fontsize=9, ha="center", va="center")
output(fig, "fleet_to_platoon.png")
# Magnified lateral displacement at a road edge. No metric scale is implied.
fig = plt.figure(figsize=(5, 2))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
ax.axis("off")
ax.set_aspect("equal")
ax.fill_between([0.85, 10], 0, 4, color=road)
ax.plot([0.85, 0.85], [0, 4], color=muted, lw=2)
ax.text(0.48, 2, "Edge", rotation=90, ha="center", va="center", fontsize=12)
ax.add_patch(
    FancyBboxPatch(
        (4.2, 0.66),
        1.33,
        2.65,
        boxstyle="round,pad=0.02,rounding_size=.20",
        fill=False,
        edgecolor=navy,
        ls="--",
        lw=1.8,
    )
)
vehicle(ax, 2.88, 0.66, 1.33, 2.65, "Car", teal)
ax.annotate(
    "",
    xy=(3.24, 3.56),
    xytext=(4.78, 3.56),
    arrowprops=dict(arrowstyle="-|>", color=orange, lw=2),
)
ax.text(6.08, 2.7, "Before", color=navy, fontsize=12)
ax.text(6.08, 1.8, "2 cm nearer", color=teal, fontsize=12, fontweight="bold")
ax.text(6.08, 0.9, "Shift magnified", color=muted, fontsize=9)
output(fig, "lateral_shift.png")
