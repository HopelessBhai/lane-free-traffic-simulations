"""Run IAM vs pNeuma midblock validation: corridor, record, plots, metrics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from corridors.metrics import (
    compare_distributions,
    edie_fd,
    iam_to_long,
    leader_gaps_with_speed,
)
from corridors.pneuma import (
    Corridor, Track, _latlon_to_xy, _project,
    extract_corridor_points, load_pneuma, select_midblock_corridor,
)
from iam.collisions import count_collision_events
from iam.core.config import SimulationConfig
from iam.core.fleet import TYPE_BIKE, TYPE_CAR, TYPE_TRUCK, VehicleFleet
from iam.core.road import Road
from iam.recording import Recording, _snapshot_frame, _stack_frames
from iam.scenario import SimParams


@dataclass
class EntryEvent:
    t: float
    kind: str  # car | bike | truck
    y: float | None = None
    speed: float | None = None
    x: float = 0.0


def estimate_entry_schedule(
    pts: dict[str, np.ndarray],
    x_entry_max: float = 15.0,
) -> list[EntryEvent]:
    """Observed initial population plus estimated upstream crossing events."""
    entries: list[EntryEvent] = []
    for tid in np.unique(pts["track_id"]):
        m = pts["track_id"] == tid
        order = np.argsort(pts["t"][m])
        x = pts["x"][m][order]
        t = pts["t"][m][order]
        kind = str(pts["kind"][m][order][0])
        i = 0
        if x[i] <= x_entry_max or t[i] <= 0.1:
            v = float(pts["speed"][m][order][i])
            crossing = float(t[i] - x[i] / max(v, 0.3))
            initial = t[i] <= 0.1 or crossing < 0.0
            entries.append(EntryEvent(
                t=float(t[i]) if initial else crossing, kind=kind,
                y=float(pts["y"][m][order][i]), speed=v,
                x=float(x[i]) if initial else 0.0,
            ))
    entries.sort(key=lambda e: e.t)
    return entries


def _try_inject(road: Road, veh_type: int, n_lanes: int, speed_init: float,
                event: EntryEvent | None = None) -> bool:
    """Insert at the observed lateral position, respecting body and edge clearance."""
    parts = VehicleFleet.build_vehicle_arrays(veh_type, road.config)
    width, length = float(parts["width"][0]), float(parts["length"][0])
    # Dataset positions are centres; IAM stores front bumpers.
    u_new = (event.x if event is not None else 0.0) + 0.5 * length
    lane_y = road.road_width * (-0.5 + (0.5 + road.in_veh_count % n_lanes) / n_lanes)
    v_new = event.y if event is not None and event.y is not None else lane_y
    limit = max(0.0, 0.5 * (road.road_width - width) - 0.3)
    v_new = float(np.clip(v_new, -limit, limit))
    f = road.fleet
    overlap = np.abs(f.v - v_new) < 0.5 * (f.width + width) + 0.3
    # IAM positions are front bumpers. Test both ahead and behind for initial vehicles.
    unsafe = (f.u - f.length < u_new + 2.0) & (f.u > u_new - length - 2.0)
    if np.any(overlap & unsafe):
        return False
    speed_new = (event.speed if event is not None and event.speed is not None
                 else min(float(parts["v0"][0]), speed_init))
    road.fleet.append(u_new, v_new, max(0.0, float(speed_new)), 0.0, veh_type, road.config)
    road.in_veh_count += 1
    road.sort_vehicles()
    return True


def run_platoon_recording(
    params: SimParams,
    duration: float,
    schedule: list[EntryEvent],
    *,
    v0_car: float,
    v0_bike: float,
    s0_car: float,
    s0_bike: float,
    T_car: float,
    T_bike: float,
    speed_init: float,
    v0_truck: float | None = None,
    s0_truck: float | None = None,
    T_truck: float | None = None,
) -> Recording:
    """Observed initial/arrival events; class spacing and speed heuristics."""
    cfg = SimulationConfig.lanes_iam()
    cfg.road_width_ref = params.road_width
    cfg.floor_field = params.floor_field
    cfg.acc_floor_max = params.acc_floor_max
    cfg.w_lane = params.w_lane
    cfg.bikes_no_left_space = params.bikes_no_left_space
    cfg.push_long = params.push_long
    cfg.push_lat = params.push_lat
    cfg.tau_lat_ovm = params.tau_lat_ovm
    cfg.car.v0 = float(v0_car)
    cfg.bike.v0 = float(v0_bike)
    cfg.car.s0 = float(s0_car)
    cfg.bike.s0 = float(s0_bike)
    cfg.car.T = float(T_car)
    cfg.bike.T = float(T_bike)
    if v0_truck is not None:
        cfg.truck.v0 = float(v0_truck)
    if s0_truck is not None:
        cfg.truck.s0 = float(s0_truck)
    if T_truck is not None:
        cfg.truck.T = float(T_truck)

    road = Road(
        road_len=params.road_len,
        road_width=params.road_width,
        config=cfg,
        use_traffic_light=False,
    )
    # empty start — arrivals come from the schedule
    road.fleet = VehicleFleet.empty(rng=np.random.default_rng(params.seed))
    road.time = 0.0
    road.itime = 0

    pending = sorted(schedule, key=lambda e: e.t)
    delays: list[float] = []
    n_steps = max(1, int(round(duration * params.fps)))
    times: list[float] = []
    frames: list[dict] = []

    for _ in range(n_steps):
        # inject all due events (retry later if blocked by gap)
        remaining = []
        for ev in pending:
            if ev.t > road.time + 1e-9:
                remaining.append(ev)
                continue
            typ = {"bike": TYPE_BIKE, "truck": TYPE_TRUCK}.get(ev.kind, TYPE_CAR)
            if _try_inject(road, typ, params.n_lanes, speed_init, ev):
                delays.append(max(0.0, road.time - ev.t))
            else:
                remaining.append(ev)
        pending = remaining

        frames.append(_snapshot_frame(road))
        times.append(road.time)
        road.step(
            params.dt,
            q_in=0.0,
            frac_truck=0.0,
            frac_bike=0.0,
            n_lanes=params.n_lanes,
        )

    rec = _stack_frames(times, frames)
    rec.road_len = params.road_len
    rec.road_width = params.road_width
    rec.w_lane = params.w_lane
    rec.fps = float(params.fps)
    rec.use_traffic_light = False
    rec.entry_diagnostics = {"scheduled": len(schedule), "inserted": len(delays),
                             "pending": len(pending),
                             "mean_delay_s": float(np.mean(delays)) if delays else None,
                             "max_delay_s": max(delays) if delays else None}
    collisions = count_collision_events(rec)
    rec.entry_diagnostics.update(body_overlap_events=collisions.n_events,
                                 frames_with_body_overlap=collisions.n_frames_with_collision,
                                 unique_recorded_vehicle_ids=len(np.unique(rec.ids[rec.mask])))
    if collisions.n_events:
        print(f"IAM body-overlap events: {collisions.n_events}; inspect model dynamics before safety claims.")
    return rec


def plot_region(tracks: list[Track], corridor: Corridor, out: Path) -> None:
    """Observed network context and accepted points in the selected time window."""
    xs, ys, speeds = [], [], []
    for track in tracks:
        mask = (track.t >= corridor.t_min) & (track.t <= corridor.t_max)
        indices = np.flatnonzero(mask)[::10]
        if not len(indices):
            continue
        east, north = _latlon_to_xy(track.lat[indices], track.lon[indices],
                                    corridor.origin_lat, corridor.origin_lon)
        x, y = _project(east, north, corridor.heading_rad)
        xs.append(x - corridor.x_min)
        ys.append(y - corridor.y_center)
        speeds.append(track.speed[indices])
    points = extract_corridor_points(tracks, corridor)
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(np.concatenate(xs), np.concatenate(ys), s=0.3,
                    c=np.concatenate(speeds), vmin=0, vmax=15,
                    cmap="viridis", rasterized=True)
    ax.scatter(points["x"][::10], points["y"][::10], s=0.6, color="r",
               rasterized=True, label="accepted corridor samples")
    ax.add_patch(plt.Rectangle((0, -corridor.y_half_width), corridor.road_len,
                              2 * corridor.y_half_width, fill=False, ec="k",
                              lw=1.5, label="corridor"))
    ax.set_aspect("equal")
    ax.set_xlabel("x along travel [m]")
    ax.set_ylabel("y lateral [m]")
    ax.set_title(f"pNEUMA selected window: {corridor.t_min:.2f}–{corridor.t_max:.2f} s")
    ax.legend(markerscale=8)
    fig.colorbar(sc, label="speed [m/s]")
    fig.tight_layout()
    fig.savefig(out / "region_compare.png", dpi=130)
    plt.close(fig)


def _plot_xt(ax, x, t, kind, title: str, xmax: float, tmax: float) -> None:
    for name, color in (("car", "C0"), ("bike", "C1"), ("truck", "C2")):
        m = kind == name
        if m.any():
            ax.scatter(t[m], x[m], s=1, c=color, alpha=0.35, label=name, rasterized=True)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("x [m]")
    ax.set_xlim(0, tmax)
    ax.set_ylim(0, xmax)
    ax.set_title(title)
    ax.legend(markerscale=4, loc="upper right")


def _plot_pdf(ax, ref, sim, label: str, bins: int = 40, ref_label: str = "pNeuma") -> None:
    ref = ref[np.isfinite(ref)]
    sim = sim[np.isfinite(sim)]
    if len(ref) == 0 or len(sim) == 0:
        return
    lo = np.percentile(np.concatenate([ref, sim]), 1)
    hi = np.percentile(np.concatenate([ref, sim]), 99)
    edges = np.linspace(lo, hi, bins)
    ax.hist(ref, bins=edges, density=True, alpha=0.45, label=ref_label)
    ax.hist(sim, bins=edges, density=True, alpha=0.45, label="IAM")
    ax.set_xlabel(label)
    ax.set_ylabel("pdf")
    ax.legend()


def _class_mean_speed(pts: dict[str, np.ndarray], kind: str) -> float:
    m = pts["kind"] == kind
    if not np.any(m):
        return float(np.mean(pts["speed"]))
    return float(np.mean(pts["speed"][m]))


def main(argv: list[str] | None = None, window: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description="IAM vs pNeuma midblock comparison")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--pneuma",
        type=Path,
        default=root / "datasets" / "pNeuma_1.csv",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument(
        "--warmup",
        type=float,
        default=0.0,
        help="Discard initial seconds for metrics (0 for platoon-matched runs)",
    )
    args = parser.parse_args(argv)

    case = args.pneuma.stem.removeprefix("pNeuma_")
    out = args.out or Path(__file__).resolve().parent / "results" / f"pneuma_{case}"
    out.mkdir(parents=True, exist_ok=True)

    print("Loading pNeuma (Car + Motorcycle)...")
    tracks = load_pneuma(args.pneuma)
    print(f"  tracks={len(tracks)}")

    print("Selecting midblock corridor...")
    if window is None:
        corridor, debug = select_midblock_corridor(tracks, window_duration=args.duration)
    else:
        from corridors.pneuma import Corridor
        corridor, debug = Corridor(**window), {"selection": "published window"}
    print(
        f"  road_len={corridor.road_len:.1f}m  n_tracks={corridor.n_tracks}  "
        f"frac_bike={corridor.frac_bike:.2f}  mean_v={corridor.mean_speed:.2f}  "
        f"dens={corridor.mean_density:.4f} veh/m"
    )
    print(f"  reject_notes={corridor.reject_notes}")
    print(f"  debug={debug}")

    meta = {
        "corridor": {
            "origin_lat": corridor.origin_lat,
            "origin_lon": corridor.origin_lon,
            "heading_rad": corridor.heading_rad,
            "x_min": corridor.x_min,
            "x_max": corridor.x_max,
            "y_center": corridor.y_center,
            "y_half_width": corridor.y_half_width,
            "t_min": corridor.t_min,
            "t_max": corridor.t_max,
            "road_len": corridor.road_len,
            "n_tracks": corridor.n_tracks,
            "frac_bike": corridor.frac_bike,
            "mean_speed": corridor.mean_speed,
            "mean_density": corridor.mean_density,
            "reject_notes": corridor.reject_notes,
        },
        "debug": debug,
    }

    pref = extract_corridor_points(tracks, corridor)
    # Trim declared road_len to actual occupied along-x coverage (avoids empty
    # upper half when paths leave the lateral band / diverge).
    x99 = float(np.percentile(pref["x"], 99))
    x_occ = float(np.clip(np.ceil(x99 / 5.0) * 5.0, 25.0, corridor.road_len))
    if x_occ < corridor.road_len - 1.0:
        print(
            f"  trimming road_len {corridor.road_len:.0f}m -> {x_occ:.0f}m "
            f"(p99 occupied x={x99:.1f}m; paths leave lateral band)"
        )
        corridor.x_max = corridor.x_min + x_occ
        corridor.road_len = x_occ
        pref = extract_corridor_points(tracks, corridor)
    # Refresh sample summaries after extraction and occupied-length trimming.
    ids = np.unique(pref["track_id"])
    corridor.n_tracks = len(ids)
    corridor.frac_bike = float(np.mean([pref["kind"][pref["track_id"] == i][0] == "bike" for i in ids]))
    corridor.mean_speed = float(np.mean(pref["speed"]))
    corridor.mean_density = float(np.mean([len(np.unique(pref["track_id"][np.abs(pref["t"] - t) <= .12])) / corridor.road_len
                                          for t in np.linspace(0, corridor.t_max-corridor.t_min, 30)]))
    plot_region(tracks, corridor, out)
    schedule = estimate_entry_schedule(pref)
    print(f"  entry schedule: {len(schedule)} vehicles")

    ref_lane = np.clip(np.floor((pref["y"] + corridor.y_half_width) /
                       (2.0 * corridor.y_half_width / 3)), 0, 2).astype(int)
    gap_ref = leader_gaps_with_speed(
        pref["x"], pref["t"], pref["speed"], pref["track_id"], pref["kind"], lane=ref_lane
    )
    v_car = _class_mean_speed(pref, "car")
    v_bike = _class_mean_speed(pref, "bike")
    cm = (gap_ref["kind"] == "car") & (gap_ref["bumper_gap"] > 0)
    bm = (gap_ref["kind"] == "bike") & (gap_ref["bumper_gap"] > 0)
    if not cm.any():
        raise RuntimeError("no usable same-lane car gaps for calibration")
    mean_gap = float(np.mean(gap_ref["bumper_gap"][cm]))
    mean_hw = float(np.mean(gap_ref["headway"][cm]))
    T_car = float(np.clip(0.7 * mean_hw, 0.3, 2.0))
    s0_car = float(np.clip(mean_gap - v_car * T_car, 0.8, 6.0))
    if bm.sum() >= 30:
        T_bike = float(np.clip(0.7 * np.mean(gap_ref["headway"][bm]), 0.2, 1.5))
        s0_bike = float(np.clip(np.mean(gap_ref["bumper_gap"][bm]) - v_bike * T_bike, 0.4, 3.0))
    else:
        bike_cfg = SimulationConfig.lanes_iam().bike
        T_bike, s0_bike = bike_cfg.T, bike_cfg.s0

    v0_car = float(np.clip(v_car * 1.02, 3.0, 30.0))
    v0_bike = float(np.clip(v_bike * 1.02, 3.0, 30.0))
    speed_init = float(np.clip(0.95 * np.mean(pref["speed"]), 2.0, 30.0))
    road_len = float(np.clip(corridor.road_len, 25.0, 200.0))
    duration = float(min(args.duration, corridor.t_max - corridor.t_min))

    params_base = dict(
        road_len=road_len,
        road_width=2.0 * corridor.y_half_width,
        w_lane=2.0 * corridor.y_half_width / 3,
        n_lanes=3,
        q_in=0.0,
        frac_truck=0.0,
        frac_bike=float(np.clip(corridor.frac_bike, 0.05, 0.8)),
        dens_init=0.0,
        speed_init=speed_init,
        fps=args.fps,
        dt=1.0 / args.fps,
        use_traffic_light=False,
    )
    spacing = {
        "v0_car": v0_car,
        "v0_bike": v0_bike,
        "s0_car": s0_car,
        "s0_bike": s0_bike,
        "T_car": T_car,
        "T_bike": T_bike,
        "mean_gap_ref": mean_gap,
        "mean_headway_ref": mean_hw,
        "n_entries": len(schedule),
    }
    meta["corridor"].update(vars(corridor))
    meta["pipeline_revision"] = "integrity-2026-10-09"
    meta["calibration_method"] = "in-sample heuristic; same-geometric-lane positive bumper gaps; IAM class length proxies"
    meta["spacing"] = spacing
    meta["schedule_preview"] = [{"t": e.t, "kind": e.kind} for e in schedule[:40]]
    (out / "corridor.json").write_text(json.dumps(meta, indent=2))

    print(f"IAM params: {params_base}")
    print(f"  spacing={spacing}")
    print(f"  duration={duration:.1f}s  platoon entries={len(schedule)}")

    if args.warmup > 0:
        pref = {k: v[pref["t"] >= args.warmup] for k, v in pref.items()}
    n_plot = min(len(pref["t"]), 80_000)
    rng_plot = np.random.default_rng(0)
    plot_idx = rng_plot.choice(len(pref["t"]), size=n_plot, replace=False)

    rows = []
    primary_sim = None

    for seed in args.seeds:
        print(f"Recording IAM seed={seed} duration={duration}s (platoon schedule)...")
        params = SimParams(**params_base, seed=seed)
        # light time jitter per seed so micro-dynamics differ, platoon structure kept
        rng = np.random.default_rng(seed)
        sched = [
            replace(e, t=max(0.0, e.t + float(rng.normal(0.0, 0.15))))
            for e in schedule
        ]
        sched.sort(key=lambda e: e.t)

        rec = run_platoon_recording(
            params,
            duration,
            sched,
            v0_car=v0_car,
            v0_bike=v0_bike,
            s0_car=s0_car,
            s0_bike=s0_bike,
            T_car=T_car,
            T_bike=T_bike,
            speed_init=speed_init,
        )
        npz_path = out / f"iam_seed{seed}.npz"
        rec.save(npz_path)
        meta.setdefault("runs", {})[str(seed)] = rec.entry_diagnostics
        (out / "corridor.json").write_text(json.dumps(meta, indent=2))
        print(f"  saved {npz_path} frames={rec.n_frames}")

        sim = iam_to_long(rec, warmup_s=0.0)
        if args.warmup > 0:
            sim = {k: v[sim["t"] >= args.warmup] for k, v in sim.items()}
        if primary_sim is None:
            primary_sim = sim

        for group in ("all", "car", "bike"):
            if group == "all":
                rmask = np.ones(len(pref["speed"]), dtype=bool)
                smask = np.ones(len(sim["speed"]), dtype=bool)
            else:
                rmask = pref["kind"] == group
                smask = sim["kind"] == group
            rows.append(
                compare_distributions(
                    pref["speed"][rmask], sim["speed"][smask], "speed", f"{group}/seed{seed}"
                )
            )
            rows.append(
                compare_distributions(
                    pref["lon_acc"][rmask],
                    sim["lon_acc"][smask],
                    "lon_acc",
                    f"{group}/seed{seed}",
                )
            )

        gap_r = leader_gaps_with_speed(
            pref["x"], pref["t"], pref["speed"], pref["track_id"], pref["kind"]
        )
        gap_s = leader_gaps_with_speed(
            sim["x"], sim["t"], sim["speed"], sim["track_id"], sim["kind"]
        )
        rows.append(
            compare_distributions(gap_r["gap"], gap_s["gap"], "gap", f"all/seed{seed}")
        )
        rows.append(
            compare_distributions(
                gap_r["headway"], gap_s["headway"], "headway", f"all/seed{seed}"
            )
        )

    assert primary_sim is not None

    fd_r = edie_fd(pref["x"], pref["t"], pref["speed"], pref["track_id"], corridor.road_len)
    fd_s = edie_fd(
        primary_sim["x"],
        primary_sim["t"],
        primary_sim["speed"],
        primary_sim["track_id"],
        road_len,
    )

    tmax_plot = min(90.0, float(pref["t"].max()), float(primary_sim["t"].max()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    _plot_xt(
        axes[0],
        pref["x"][plot_idx],
        pref["t"][plot_idx],
        pref["kind"][plot_idx],
        "pNeuma midblock x-t",
        corridor.road_len,
        tmax_plot,
    )
    n_s = min(len(primary_sim["t"]), 80_000)
    sidx = rng_plot.choice(len(primary_sim["t"]), size=n_s, replace=False)
    _plot_xt(
        axes[1],
        primary_sim["x"][sidx],
        primary_sim["t"][sidx],
        primary_sim["kind"][sidx],
        "IAM x-t (platoon schedule)",
        road_len,
        tmax_plot,
    )
    fig.tight_layout()
    fig.savefig(out / "xt_compare.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    _plot_pdf(axes[0, 0], pref["speed"], primary_sim["speed"], "speed [m/s]")
    _plot_pdf(axes[0, 1], pref["lon_acc"], primary_sim["lon_acc"], "lon_acc [m/s^2]")
    gap_r = leader_gaps_with_speed(
        pref["x"], pref["t"], pref["speed"], pref["track_id"], pref["kind"]
    )
    gap_s = leader_gaps_with_speed(
        primary_sim["x"],
        primary_sim["t"],
        primary_sim["speed"],
        primary_sim["track_id"],
        primary_sim["kind"],
    )
    _plot_pdf(axes[1, 0], gap_r["gap"], gap_s["gap"], "gap [m]")
    _plot_pdf(axes[1, 1], gap_r["headway"], gap_s["headway"], "headway [s]")
    fig.suptitle("Distributions (pNeuma vs IAM, platoon+spacing)")
    fig.tight_layout()
    fig.savefig(out / "dist_compare.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(fd_r["density"], fd_r["flow"], s=12, alpha=0.5, label="pNeuma")
    axes[0].scatter(fd_s["density"], fd_s["flow"], s=12, alpha=0.5, label="IAM")
    axes[0].set_xlabel("k [veh/m]")
    axes[0].set_ylabel("q [veh/s]")
    axes[0].set_title("FD q-k")
    axes[0].legend()
    axes[1].scatter(fd_r["density"], fd_r["speed"], s=12, alpha=0.5, label="pNeuma")
    axes[1].scatter(fd_s["density"], fd_s["speed"], s=12, alpha=0.5, label="IAM")
    axes[1].set_xlabel("k [veh/m]")
    axes[1].set_ylabel("v [m/s]")
    axes[1].set_title("FD v-k")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "fd_compare.png", dpi=150)
    plt.close(fig)

    lines = ["name,group,n_ref,n_sim,mean_ref,mean_sim,ks,w1"]
    for r in rows:
        lines.append(
            f"{r.name},{r.group},{r.n_ref},{r.n_sim},{r.mean_ref:.4f},{r.mean_sim:.4f},{r.ks:.4f},{r.w1:.4f}"
        )
    (out / "metrics.csv").write_text("\n".join(lines) + "\n")

    print("\n=== Metrics (all / seeds) ===")
    for r in rows:
        if r.group.startswith("all/seed") and r.name in ("speed", "gap", "lon_acc", "headway"):
            print(
                f"  {r.name:8s} {r.group:14s}  mean {r.mean_ref:.2f}->{r.mean_sim:.2f}  "
                f"KS={r.ks:.3f}  W1={r.w1:.3f}"
            )

    print(f"\nOutputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
