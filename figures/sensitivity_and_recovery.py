from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import sys

source = Path(sys.argv[1])
out = Path("results/figures")
navy = "#17354A"
teal = "#00796F"
orange = "#AF481D"
muted = "#536976"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#A9B7BE",
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.frameon": False,
    }
)


def pair():
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.17))
    fig.subplots_adjust(left=0.075, right=0.983, top=0.85, bottom=0.23, wspace=0.32)
    for ax in axes:
        ax.grid(axis="y", color="#DCE4E7", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    return fig, axes


def series(ax, x, y, e, color, legend=None, marker="o"):
    ax.errorbar(
        x,
        y,
        yerr=e,
        fmt=marker + "-",
        color=color,
        lw=1.8,
        ms=4,
        capsize=2.5,
        elinewidth=1.15,
        label=legend,
    )


def sel(fig, param, cls, metric):
    records = pd.read_csv(source / "sensitivity" / f"{param}.csv")
    population = cls if fig == "v0_own_speed" else "all"
    rows = records[
        (records.demand == 1.2)
        & (records.population == population)
        & records.varied.isin([cls, "baseline"])
    ].copy()
    if fig == "speed_and_outflow":
        baseline = rows[rows.varied == "baseline"].set_index("seed")[metric]
        rows[metric] = 100 * (rows[metric] / rows.seed.map(baseline) - 1)
    grouped = (
        rows.groupby("factor")[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"std": "seed_sd"})
    )
    assert len(grouped) == 9 and (grouped["count"] == 3).all()
    return grouped


def axis(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left")
    ax.set(xlabel=xlabel, ylabel=ylabel, xticks=[-20, -10, 0, 10, 20])
    ax.axvline(0, color=muted, ls=":", lw=1)


fig, axes = pair()
a = sel("v0_own_speed", "v0", "car", "mean_speed")
x = np.rint(100 * (a.factor - 1))
series(axes[0], x, a["mean"], a.seed_sd, teal)
assert (np.diff(a["mean"]) > 0).all()
axis(
    axes[0],
    "Higher desired speed",
    "Car desired-speed change (%)",
    "Car mean speed (m/s)",
)
raw = pd.read_csv(source / "sensitivity/s0.csv")
raw = raw[
    (raw.demand == 1.2)
    & (raw.population == "all")
    & raw.varied.isin(["car", "baseline"])
]
g = raw.groupby("factor").qout.agg(["mean", "std", "count"])
assert (g["count"] == 3).all() and len(g) == 9
series(axes[1], np.rint(100 * (g.index - 1)), g["mean"], g["std"], navy)
assert (np.diff(g.loc[1:, "mean"]) < 0).all()
axis(
    axes[1], "Larger minimum gap", "Car minimum-gap change (%)", "Outflow (vehicles/s)"
)
fig.savefig(out / "sensitivity.png", dpi=210)
plt.close(fig)
fig, axes = pair()
# Keep the same y scale in both panels so the stream-level changes are comparable.
for ax, param, cls, title in zip(
    axes,
    ["a", "v0"],
    ["car", "bike"],
    ["Change car acceleration", "Change bike desired speed"],
):
    for m, col, mark, leg in [
        ("mean_speed", teal, "o", "Mean speed"),
        ("qout", orange, "s", "Outflow"),
    ]:
        df = sel("speed_and_outflow", param, cls, m)
        series(
            ax, np.rint(100 * (df.factor - 1)), df["mean"], df.seed_sd, col, leg, mark
        )
    axis(ax, title, "Parameter change (%)", "Stream change (%)")
    ax.axhline(0, color=muted, lw=0.7)
    ax.set_ylim(-15, 15)
for ax, param, cls, x, dx in [
    (axes[0], "a", "car", 5, -52),
    (axes[1], "v0", "bike", 20, -57),
]:
    observed = sel("speed_and_outflow", param, cls, "qout")
    y = observed.loc[np.isclose(observed.factor, 1 + x / 100), "mean"].item()
    tag = f"{y:.1f}%".replace("-", "−")
    ax.annotate(
        tag,
        (x, round(y, 2)),
        xytext=(dx, -14),
        textcoords="offset points",
        color=orange,
        fontsize=11,
        weight="bold",
        arrowprops=dict(arrowstyle="-", lw=0.8, color=orange),
        bbox=dict(fc="white", ec="none", pad=0.6),
    )
handles, labels = axes[0].get_legend_handles_labels()
fig.subplots_adjust(top=0.77, bottom=0.21)
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    bbox_to_anchor=(0.52, 1.02),
    fontsize=10,
)
fig.savefig(out / "sensitivity_unresolved.png", dpi=210)
plt.close(fig)
tr = np.load(source / "platoon/trajectories.npz")
t = tr["platoon_t"]
vs = 100 * (tr["platoon_state"][:, :, 1] - 5)
assert np.allclose(t[[0, -1]], [0, 90]) and vs.shape == (2251, 5)
fig, axes = pair()
fig.subplots_adjust(left=0.072, right=0.983, bottom=0.22, top=0.76, wspace=0.14)
for ax, limits, title in zip(
    axes, [(0, 90), (8, 34)], ["Full run", "Disturbance in detail"]
):
    for i, color in enumerate([orange, teal, navy, "#627EAA", "#926B8A"]):
        ax.plot(t, vs[:, i], color=color, lw=1.7, label=f"Follower {i + 1}")
    ax.axvline(10, color=muted, ls=":", lw=1.2)
    ax.set(xlim=limits, xlabel="Time (s)", ylim=(-0.35, 5.35))
    ax.set_title(title, loc="left")
axes[0].set(xticks=[0, 10, 30, 60, 90], ylabel="Speed change (cm/s)")
axes[1].tick_params(labelleft=False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.55, 1.025),
    ncol=5,
    fontsize=10,
    title_fontsize=10,
    columnspacing=1.4,
)
fig.savefig(out / "five_followers.png", dpi=210)
plt.close(fig)
print("Maximum absolute final speed error (cm/s):", abs(vs[-1]).max())
