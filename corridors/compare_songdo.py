"""Run IAM vs Songdo exit-leg validation: corridor, calibration, record, plots, metrics."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from corridors.compare_pneuma import (
    _plot_pdf,
    _plot_xt,
    estimate_entry_schedule,
    run_platoon_recording,
)
from corridors.metrics import compare_distributions, edie_fd, iam_to_long, leader_gaps_with_speed
from corridors.songdo import (
    SongdoCorridor,
    _project,
    extract_points,
    load_session,
    pick_exit_section,
    pick_window,
    section_geometry,
    site_sessions,
)
from iam.core.config import SimulationConfig
from iam.scenario import SimParams

REF = "Songdo"


def lane_of(y: np.ndarray, road_width: float, n_lanes: int) -> np.ndarray:
    """Geometric lane index from the lateral offset to the road centre (same rule for data and IAM)."""
    w = road_width / n_lanes
    return np.clip(np.floor((y + 0.5 * road_width) / w), 0, n_lanes - 1).astype(np.int64)


def calibrate(pref: dict[str, np.ndarray], road_width: float, n_lanes: int) -> dict[str, float]:
    """In-sample spacing heuristics using same-lane positive bumper clearances."""
    gap = leader_gaps_with_speed(pref["x"], pref["t"], pref["speed"], pref["track_id"], pref["kind"],
                                 lane=lane_of(pref["y"], road_width, n_lanes))
    cm = (gap["kind"] == "car") & (gap["bumper_gap"] > 0)
    if not cm.any():
        raise RuntimeError("no usable same-lane car gaps for calibration")
    mean_gap = float(np.mean(gap["bumper_gap"][cm]))
    mean_hw = float(np.mean(gap["headway"][cm]))
    v_car = float(np.mean(pref["speed"][pref["kind"] == "car"]))
    T_car = float(np.clip(0.7 * mean_hw, 0.3, 2.0))
    s0_car = float(np.clip(mean_gap - v_car * T_car, 0.8, 6.0))
    out = dict(
        v0_car=float(np.clip(1.02 * v_car, 3.0, 30.0)),
        s0_car=s0_car,
        T_car=T_car,
        mean_gap_ref=mean_gap,
        mean_headway_ref=mean_hw,
    )

    truck_cfg = SimulationConfig.lanes_iam().truck
    tm = (gap["kind"] == "truck") & (gap["bumper_gap"] > 0)
    is_truck = pref["kind"] == "truck"
    v_truck = float(np.mean(pref["speed"][is_truck])) if is_truck.any() else truck_cfg.v0
    out["v0_truck"] = float(np.clip(1.02 * v_truck, 3.0, 30.0))
    out["n_truck_gaps"] = int(tm.sum())
    if tm.sum() >= 30:
        g_tr = float(np.nanmean(gap["bumper_gap"][tm]))
        hw_tr = float(np.nanmean(gap["headway"][tm]))
        out["T_truck"] = float(np.clip(0.7 * hw_tr, 0.5, 3.0))
        out["s0_truck"] = float(np.clip(g_tr - v_truck * out["T_truck"], 1.0, 10.0))
        out["truck_source"] = "data"
    else:
        out["T_truck"] = truck_cfg.T
        out["s0_truck"] = truck_cfg.s0
        out["truck_source"] = "config default (too few truck gaps)"
    return out


def plot_region(sess, geom: dict, section: str, out: Path) -> None:
    d = sess.iloc[::10]
    x, y = _project(d["X"].to_numpy(), d["Y"].to_numpy(), geom["x0"], geom["y0"], geom["heading_rad"])
    y = y - geom["y_center"]
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(x, y, s=0.3, c=np.clip(d["speed"].to_numpy(), 0, 15), cmap="viridis", rasterized=True)
    m = (d["section"] == section).fillna(False).to_numpy(dtype=bool)
    ax.scatter(x[m], y[m], s=0.3, c="r", rasterized=True, label=f"section {section}")
    ax.add_patch(
        plt.Rectangle(
            (geom["x_min"], -geom["y_half_width"]),
            geom["x_max"] - geom["x_min"],
            2 * geom["y_half_width"],
            fill=False,
            ec="k",
            lw=1.5,
            label="corridor",
        )
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x along travel [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", markerscale=10)
    fig.colorbar(sc, label="speed [m/s]")
    fig.tight_layout()
    fig.savefig(out / "region_overview.png", dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None, window: dict | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="IAM vs Songdo exit-leg comparison")
    parser.add_argument("--site", default="A")
    parser.add_argument("--data", type=Path, default=root / "datasets" / "Songdo")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args(argv)
    out = args.out or Path(__file__).resolve().parent / "results" / f"songdo_{args.site}"
    out.mkdir(parents=True, exist_ok=True)

    paths = site_sessions(args.data, args.site)
    if window is None:
        print(f"Loading Songdo site {args.site}: {len(paths)} sessions")
        sessions = [load_session(p) for p in paths]

        section, agg = pick_exit_section(sessions)
        print(f"  exit section {section}\n{agg.round(2).head(6).to_string()}")
        geom = section_geometry(sessions, section)
        i_sess, t0, t1 = pick_window(sessions, geom, window=args.duration)
        sess = sessions[i_sess]
    else:
        i_sess = next(i for i, path in enumerate(paths) if path.stem == window["session"])
        sess = load_session(paths[i_sess])
        section, t0, t1 = window["section"], window["t_min"], window["t_max"]
        geom = window.copy()
    pref = extract_points(sess, geom, t0, t1)

    # trim to the occupied length, as in the pNEUMA run
    x99 = float(np.percentile(pref["x"], 99))
    road_len = float(np.clip(np.ceil(x99 / 5.0) * 5.0, 25.0, geom["x_max"] - geom["x_min"]))
    if road_len < geom["x_max"] - geom["x_min"] - 1.0:
        print(f"  trimming road_len {geom['x_max'] - geom['x_min']:.0f} -> {road_len:.0f} m")
        geom["x_max"] = geom["x_min"] + road_len
        pref = extract_points(sess, geom, t0, t1)

    duration = float(t1 - t0)
    uids = np.unique(pref["track_id"])
    kind_of = {int(u): str(pref["kind"][pref["track_id"] == u][0]) for u in uids}
    n_truck = sum(1 for k in kind_of.values() if k == "truck")
    corridor = SongdoCorridor(
        site=args.site,
        session=paths[i_sess].stem,
        section=section,
        t_min=t0,
        t_max=t1,
        road_len=road_len,
        n_tracks=len(uids),
        frac_truck=n_truck / max(1, len(uids)),
        mean_speed=float(np.mean(pref["speed"])),
        crawl_frac=float(np.mean(pref["speed"] < 1.0)),
        **{k: geom[k] for k in ("x0", "y0", "heading_rad", "x_min", "x_max", "y_center", "y_half_width", "n_lanes", "road_width")},
    )
    road_width, n_lanes = geom["road_width"], geom["n_lanes"]
    print(
        f"  session={corridor.session} window=[{t0:.0f},{t1:.0f}] road {road_len:.0f} x {road_width:.1f} m, "
        f"{n_lanes} lanes, tracks={len(uids)} trucks={n_truck} v={corridor.mean_speed:.2f}"
    )
    plot_region(sess, geom, section, out)

    schedule = estimate_entry_schedule(pref)
    spacing = calibrate(pref, road_width, n_lanes)
    spacing["n_entries"] = len(schedule)
    fd_ref = edie_fd(pref["x"], pref["t"], pref["speed"], pref["track_id"], road_len)
    # same definition as the pNEUMA corridor: vehicles present at 30 instants / road length
    density = float(
        np.mean(
            [
                len(np.unique(pref["track_id"][np.abs(pref["t"] - ts) <= 0.12])) / road_len
                for ts in np.linspace(0.0, duration, 30)
            ]
        )
    )
    meta = {"corridor": corridor.to_dict(), "mean_density": density, "spacing": spacing,
            "pipeline_revision": "integrity-2026-10-09",
            "calibration_method": "in-sample heuristic; same-geometric-lane positive bumper gaps; IAM class length proxies"}
    meta["schedule_preview"] = [{"t": e.t, "kind": e.kind} for e in schedule[:40]]
    (out / "corridor.json").write_text(json.dumps(meta, indent=2))
    print(f"  entries={len(schedule)} spacing={ {k: (round(v, 3) if isinstance(v, float) else v) for k, v in spacing.items()} }")

    bike_cfg = SimulationConfig.lanes_iam().bike
    params_base = dict(
        road_len=road_len,
        road_width=road_width,
        n_lanes=n_lanes,
        w_lane=road_width / n_lanes,
        q_in=0.0,
        frac_truck=corridor.frac_truck,
        frac_bike=0.0,
        dens_init=0.0,
        speed_init=float(np.clip(0.95 * corridor.mean_speed, 2.0, 30.0)),
        fps=args.fps,
        dt=1.0 / args.fps,
        use_traffic_light=False,
    )

    ref_lane = lane_of(pref["y"], road_width, n_lanes)
    gap_r = leader_gaps_with_speed(pref["x"], pref["t"], pref["speed"], pref["track_id"], pref["kind"])
    gapl_r = leader_gaps_with_speed(
        pref["x"], pref["t"], pref["speed"], pref["track_id"], pref["kind"], lane=ref_lane
    )

    rows, primary = [], None
    for seed in args.seeds:
        print(f"Recording IAM seed={seed} duration={duration:.0f}s")
        rng = np.random.default_rng(seed)
        sched = sorted(
            (replace(e, t=max(0.0, e.t + float(rng.normal(0.0, 0.15)))) for e in schedule),
            key=lambda e: e.t,
        )
        rec = run_platoon_recording(
            SimParams(**params_base, seed=seed),
            duration,
            sched,
            v0_car=spacing["v0_car"],
            v0_bike=bike_cfg.v0,
            s0_car=spacing["s0_car"],
            s0_bike=bike_cfg.s0,
            T_car=spacing["T_car"],
            T_bike=bike_cfg.T,
            speed_init=params_base["speed_init"],
            v0_truck=spacing["v0_truck"],
            s0_truck=spacing["s0_truck"],
            T_truck=spacing["T_truck"],
        )
        rec.save(out / f"iam_seed{seed}.npz")
        meta.setdefault("runs", {})[str(seed)] = rec.entry_diagnostics
        (out / "corridor.json").write_text(json.dumps(meta, indent=2))
        sim = iam_to_long(rec, warmup_s=0.0)
        primary = primary or sim

        for group in ("all", "car", "truck"):
            rm = np.ones(len(pref["speed"]), bool) if group == "all" else pref["kind"] == group
            sm = np.ones(len(sim["speed"]), bool) if group == "all" else sim["kind"] == group
            rows.append(compare_distributions(pref["speed"][rm], sim["speed"][sm], "speed", f"{group}/seed{seed}"))
            rows.append(compare_distributions(pref["lon_acc"][rm], sim["lon_acc"][sm], "lon_acc", f"{group}/seed{seed}"))
        gap_s = leader_gaps_with_speed(sim["x"], sim["t"], sim["speed"], sim["track_id"], sim["kind"])
        gapl_s = leader_gaps_with_speed(
            sim["x"], sim["t"], sim["speed"], sim["track_id"], sim["kind"],
            lane=lane_of(sim["y"], road_width, n_lanes),
        )
        rows.append(compare_distributions(gap_r["gap"], gap_s["gap"], "gap", f"all/seed{seed}"))
        rows.append(compare_distributions(gap_r["headway"], gap_s["headway"], "headway", f"all/seed{seed}"))
        rows.append(compare_distributions(gapl_r["gap"], gapl_s["gap"], "gap_lane", f"all/seed{seed}"))
        rows.append(compare_distributions(gapl_r["headway"], gapl_s["headway"], "headway_lane", f"all/seed{seed}"))

    sim = primary
    rng_plot = np.random.default_rng(0)
    tmax = min(90.0, float(pref["t"].max()), float(sim["t"].max()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    ir = rng_plot.choice(len(pref["t"]), size=min(len(pref["t"]), 80_000), replace=False)
    _plot_xt(axes[0], pref["x"][ir], pref["t"][ir], pref["kind"][ir], f"Songdo {args.site} exit leg x-t", road_len, tmax)
    isim = rng_plot.choice(len(sim["t"]), size=min(len(sim["t"]), 80_000), replace=False)
    _plot_xt(axes[1], sim["x"][isim], sim["t"][isim], sim["kind"][isim], "IAM x-t (platoon schedule)", road_len, tmax)
    fig.tight_layout()
    fig.savefig(out / "xt_compare.png", dpi=150)
    plt.close(fig)

    gap_s = leader_gaps_with_speed(sim["x"], sim["t"], sim["speed"], sim["track_id"], sim["kind"])
    gapl_s = leader_gaps_with_speed(
        sim["x"], sim["t"], sim["speed"], sim["track_id"], sim["kind"],
        lane=lane_of(sim["y"], road_width, n_lanes),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    _plot_pdf(axes[0, 0], pref["speed"], sim["speed"], "speed [m/s]", ref_label=REF)
    _plot_pdf(axes[0, 1], pref["lon_acc"], sim["lon_acc"], "lon_acc [m/s^2]", ref_label=REF)
    _plot_pdf(axes[1, 0], gap_r["gap"], gap_s["gap"], "gap [m]", ref_label=REF)
    _plot_pdf(axes[1, 1], gap_r["headway"], gap_s["headway"], "headway [s]", ref_label=REF)
    fig.suptitle(f"Distributions (Songdo {args.site} vs IAM, platoon+spacing)")
    fig.tight_layout()
    fig.savefig(out / "dist_compare.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    _plot_pdf(axes[0], gapl_r["gap"], gapl_s["gap"], "same-lane gap [m]", ref_label=REF)
    _plot_pdf(axes[1], gapl_r["headway"], gapl_s["headway"], "same-lane headway [s]", ref_label=REF)
    fig.tight_layout()
    fig.savefig(out / "gap_lane_compare.png", dpi=150)
    plt.close(fig)

    fd_s = edie_fd(sim["x"], sim["t"], sim["speed"], sim["track_id"], road_len)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, ylab, title in ((axes[0], "flow", "q [veh/s]", "FD q-k"), (axes[1], "speed", "v [m/s]", "FD v-k")):
        ax.scatter(fd_ref["density"], fd_ref[key], s=12, alpha=0.5, label=REF)
        ax.scatter(fd_s["density"], fd_s[key], s=12, alpha=0.5, label="IAM")
        ax.set_xlabel("k [veh/m]")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fd_compare.png", dpi=150)
    plt.close(fig)

    lines = ["name,group,n_ref,n_sim,mean_ref,mean_sim,ks,w1"]
    lines += [
        f"{r.name},{r.group},{r.n_ref},{r.n_sim},{r.mean_ref:.4f},{r.mean_sim:.4f},{r.ks:.4f},{r.w1:.4f}"
        for r in rows
    ]
    (out / "metrics.csv").write_text("\n".join(lines) + "\n")

    print("\n=== Metrics (all / seeds) ===")
    for r in rows:
        if r.group.startswith("all/"):
            print(f"  {r.name:12s} {r.group:12s} mean {r.mean_ref:.2f}->{r.mean_sim:.2f}  KS={r.ks:.3f}  W1={r.w1:.3f}")
    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
