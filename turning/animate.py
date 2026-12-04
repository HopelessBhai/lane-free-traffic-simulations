"""Render single-vehicle experiment runs to mp4 (one panel per run)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon

TYPE_COLORS = ("tab:blue", "tab:orange", "tab:green")


def car_corners(x: float, y: float, h: float, length: float, width: float) -> np.ndarray:
    f = np.array([np.cos(h), np.sin(h)])
    n = np.array([-np.sin(h), np.cos(h)])
    c = np.array([x, y])
    hl, hw = 0.5 * length, 0.5 * width
    return np.array([c + hl * f + hw * n, c + hl * f - hw * n,
                     c - hl * f - hw * n, c - hl * f + hw * n])


def animate_traffic(
    runs: list[dict],
    labels: list[str],
    out: str,
    edges: list[np.ndarray] | None = None,
    bands: list[np.ndarray] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    fps: int = 20,
    title: str = "",
    size: tuple[int, int] = (1920, 1080),
    dpi: int = 100,
    crf: int = 18,
) -> None:
    """Multi-car panels (2 columns). Each run: t (T,), X, Y, H, S, HIT (T, N) arrays, length, width (N,),
    turner (index of the tracked turning car); optional types (N,) 0 car / 1 truck / 2 bike and turners (N,) bool
    (all turning vehicles, drawn red); inactive cars have NaN X.
    Output: size pixels (default 1080p), H.264 at constant quality crf (lower = better)."""
    nr = len(runs)
    ncol = min(nr, 2)
    nrow = int(np.ceil(nr / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(size[0] / dpi, size[1] / dpi), squeeze=False)
    axes = axes.ravel()
    n = min(len(r["t"]) for r in runs)
    dt = runs[0]["t"][1] - runs[0]["t"][0]
    stride = max(1, int(round(1.0 / (fps * dt))))
    state = []
    for i, (r, lbl) in enumerate(zip(runs, labels)):
        ax = axes[i]
        for e in edges or []:
            ax.plot(e[:, 0], e[:, 1], "k-", lw=2)
        for bl in bands or []:
            ax.plot(bl[:, 0], bl[:, 1], "g-", lw=0.8, alpha=0.6)
        N = r["X"].shape[1]
        patches = []
        types, turners = r.get("types"), r.get("turners")
        for k in range(N):
            is_turn = k == r["turner"] or (turners is not None and turners[k])
            fc = "tab:red" if is_turn else TYPE_COLORS[int(types[k])] if types is not None else "tab:blue"
            pg = Polygon(np.zeros((4, 2)), closed=True, fc=fc, ec="k", lw=0.6, alpha=0.9)
            ax.add_patch(pg)
            patches.append(pg)
        trail, = ax.plot([], [], c="tab:red", lw=1.2, alpha=0.7)
        txt = ax.text(0.01, 0.98, "", transform=ax.transAxes, va="top", family="monospace",
                      fontsize=11, bbox=dict(fc="white", alpha=0.8, ec="none"))
        ax.set(title=lbl, xlabel="x [m]", ylabel="y [m]")
        if xlim:
            ax.set_xlim(*xlim)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        state.append((r, patches, trail, txt))
    for ax in axes[nr:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, out, dpi=dpi):
        for f in range(0, n, stride):
            for r, patches, trail, txt in state:
                X, Y, H, HIT = r["X"][f], r["Y"][f], r["H"][f], r["HIT"][f]
                for k, pg in enumerate(patches):
                    if np.isnan(X[k]):
                        pg.set_visible(False)
                        continue
                    pg.set_visible(True)
                    pg.set_xy(car_corners(X[k], Y[k], H[k], r["length"][k], r["width"][k]))
                    pg.set_edgecolor("yellow" if HIT[k] else "k")
                    pg.set_linewidth(2.5 if HIT[k] else 0.6)
                tk = r["turner"]
                trail.set_data(r["X"][: f + 1, tk], r["Y"][: f + 1, tk])
                ncoll = int(r["coll_cum"][f])
                txt.set_text(f"t = {r['t'][f]:5.2f} s\nturner speed = {r['S'][f, tk]:5.2f} m/s\n"
                             f"collision events = {ncoll}")
            writer.grab_frame()
    plt.close(fig)
    print(f"saved {out}")


def animate_runs(
    runs: list[dict[str, np.ndarray]],
    labels: list[str],
    out: str,
    path_xy: np.ndarray | list[np.ndarray] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    length: float = 4.5,
    width: float = 2.0,
    fps: int = 20,
    title: str = "",
    edges: list[np.ndarray] | None = None,
    obstacles: list[list[np.ndarray]] | None = None,
    bands: list[list[np.ndarray]] | None = None,
) -> None:
    """Each run needs keys t, x, y, h, s; optional alat, delta, tx, ty (target point).
    path_xy: one reference path for all panels, or a list with one per run.
    edges: road edge polylines (Nx2) drawn as solid black lines.
    obstacles: per run, list of static obstacle polygons (4x2) drawn grey.
    bands: per run, list of polylines (Nx2) drawn as thin green lines (allowed turning band)."""
    nr = len(runs)
    ncol = min(nr, 2)
    nrow = int(np.ceil(nr / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7 * ncol, 6 * nrow), squeeze=False)
    axes = axes.ravel()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n = min(len(r["t"]) for r in runs)
    dt = runs[0]["t"][1] - runs[0]["t"][0]
    stride = max(1, int(round(1.0 / (fps * dt))))

    artists = []
    for i, (r, lbl) in enumerate(zip(runs, labels)):
        ax = axes[i]
        c = colors[i % len(colors)]
        for e in edges or []:
            ax.plot(e[:, 0], e[:, 1], "k-", lw=2)
        for bl in (bands[i] if bands else []):
            ax.plot(bl[:, 0], bl[:, 1], "g-", lw=0.8, alpha=0.7)
        for ob in (obstacles[i] if obstacles else []):
            ax.add_patch(Polygon(ob, closed=True, fc="0.5", ec="k", alpha=0.9))
        pxy = path_xy[i] if isinstance(path_xy, list) else path_xy
        if pxy is not None:
            ax.plot(pxy[:, 0], pxy[:, 1], "k--", lw=1, alpha=0.6)
        ax.plot(r["x"], r["y"], c=c, lw=0.8, alpha=0.25)
        trail, = ax.plot([], [], c=c, lw=2)
        body = Polygon(car_corners(r["x"][0], r["y"][0], r["h"][0], length, width),
                       closed=True, fc=c, ec="k", alpha=0.9)
        ax.add_patch(body)
        target, = ax.plot([], [], "x", c="r", ms=8)
        sight, = ax.plot([], [], ":", c="r", lw=1)
        txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace",
                      fontsize=9, bbox=dict(fc="white", alpha=0.8, ec="none"))
        ax.set(aspect="equal", title=lbl, xlabel="x [m]", ylabel="y [m]")
        if xlim:
            ax.set_xlim(*xlim)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
        artists.append((r, trail, body, target, sight, txt))
    for ax in axes[nr:]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()

    writer = FFMpegWriter(fps=fps)
    with writer.saving(fig, out, dpi=90):
        for k in range(0, n, stride):
            for r, trail, body, target, sight, txt in artists:
                trail.set_data(r["x"][: k + 1], r["y"][: k + 1])
                body.set_xy(car_corners(r["x"][k], r["y"][k], r["h"][k], length, width))
                if "tx" in r:
                    target.set_data([r["tx"][k]], [r["ty"][k]])
                    sight.set_data([r["x"][k], r["tx"][k]], [r["y"][k], r["ty"][k]])
                lines = [f"t     = {r['t'][k]:5.2f} s",
                         f"speed = {r['s'][k]:5.2f} m/s",
                         f"head  = {np.degrees(r['h'][k]):5.1f} deg"]
                if "alat" in r:
                    lines.append(f"alat  = {r['alat'][k]:5.2f} m/s2")
                if "delta" in r:
                    lines.append(f"steer = {np.degrees(r['delta'][k]):5.1f} deg")
                txt.set_text("\n".join(lines))
            writer.grab_frame()
    plt.close(fig)
    print(f"saved {out}")
