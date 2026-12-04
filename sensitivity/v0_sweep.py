"""Run with uv run --no-sync python -m analysis.sensitivity.v0_sweep."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

import iam.core.road as road_module
import iam.models.numpy_forces as force_module
from iam.core.config import SimulationConfig
from iam.core.fleet import VehicleFleet
from iam.core.road import Road

ROOT = Path(__file__).resolve().parent
CLASSES = ("car", "truck", "bike")
BASE = (11.0, 9.0, 13.0)
METRICS = (
    "mean_speed",
    "speed_std",
    "qout",
    "rms_long",
    "rms_lat",
    "stopped_pct",
    "overlap_events",
    "overlap_pair_seconds",
    "involved_pct",
)
PARAMETERS = {
    "v0": ("desired speed", "m/s"),
    "T": ("desired time gap", "s"),
    "s0": ("minimum desired gap", "m"),
    "a": ("acceleration strength", "m/s²"),
    "b": ("comfortable braking magnitude", "m/s²"),
    "s0y": ("longitudinal lateral-clearance range", "m"),
    "s0y_lat": ("lateral avoidance range", "m"),
    "sens_lat": ("lateral sensitivity", "s"),
    "tau_lat_ovm": ("lateral response time", "s"),
}
GLOBAL_PARAMETERS = ("s0y", "s0y_lat", "sens_lat", "tau_lat_ovm")


def overlap_pairs(f, lo, hi):
    """IAM bodies are axis-aligned boxes; u is the vehicle front."""
    keep = (f.u >= lo) & (f.u <= hi)
    ix = np.flatnonzero(keep)
    u, v, length, width = f.u[ix], f.v[ix], f.length[ix], f.width[ix]
    mask = (
        (u[:, None] - length[:, None] < u[None, :])
        & (u[None, :] - length[None, :] < u[:, None])
        & (np.abs(v[:, None] - v[None, :]) <= (width[:, None] + width[None, :]) / 2)
    )
    i, j = np.where(np.triu(mask, 1))
    return {tuple(sorted((int(f.ids[ix[a]]), int(f.ids[ix[b]])))) for a, b in zip(i, j)}


def interval_integrals(u0, u1, s0, s1, lo, hi, dt, stop):
    """Ballistic interval integrals, including stopping within a timestep."""
    du = u1 - u0
    acceleration = (s1 - s0) / dt
    stopped_inside = (s0 > 0) & (s1 == 0) & (du > 0)
    acceleration = np.where(
        stopped_inside, -s0 * s0 / np.maximum(2 * du, 1e-12), acceleration
    )
    tstop = np.where(
        acceleration < 0, np.minimum(dt, s0 / np.maximum(-acceleration, 1e-12)), dt
    )

    def crossing(boundary):
        distance = np.maximum(0.0, boundary - u0)
        final_speed = np.sqrt(np.maximum(0.0, s0 * s0 + 2 * acceleration * distance))
        root = 2 * distance / np.maximum(s0 + final_speed, 1e-12)
        return np.where(
            u0 >= boundary, 0.0, np.where(u1 <= boundary, dt, np.clip(root, 0.0, dt))
        )

    left, right = crossing(lo), crossing(hi)
    right = np.maximum(left, right)
    w = right - left
    moving_left, moving_right = np.minimum(left, tstop), np.minimum(right, tstop)
    va, vb = s0 + acceleration * moving_left, s0 + acceleration * moving_right
    second = (moving_right - moving_left) * (va * va + va * vb + vb * vb) / 3
    distance = np.maximum(0.0, np.minimum(u1, hi) - np.maximum(u0, lo))
    threshold_time = np.clip(
        (stop - s0) / np.where(np.abs(acceleration) > 1e-12, acceleration, 1.0), 0.0, dt
    )
    stopped = np.where(
        acceleration < -1e-12,
        np.maximum(0.0, right - np.maximum(left, threshold_time)),
        np.where(
            acceleration > 1e-12,
            np.maximum(0.0, np.minimum(right, threshold_time) - left),
            w * (s0 < stop),
        ),
    )
    return w, distance, second, stopped


def run_case(task):
    varied, factor, demand, seed, opts = task
    parameter = opts.get("parameter", "v0")
    if parameter not in PARAMETERS:
        raise ValueError(f"Unsupported sensitivity parameter: {parameter}")
    cfg = SimulationConfig.lanes_iam()
    cfg.road_width_ref = opts["width"]
    if varied != "baseline":
        if parameter in GLOBAL_PARAMETERS and varied != "global":
            raise ValueError("Global parameters require varied='global'")
        params = cfg if parameter in GLOBAL_PARAMETERS else getattr(cfg, varied)
        setattr(params, parameter, getattr(params, parameter) * factor)
    road = Road(opts["length"], opts["width"], cfg)
    road.fleet = VehicleFleet.empty(np.random.default_rng(seed))
    # Separate streams preserve admitted class/ID sequence across paired runs.
    inflow_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    tag = f"{varied}_{factor:.2f}_q{demand:.2f}_seed{seed}"
    out = ROOT / opts["out"] / "runs"
    out.mkdir(parents=True, exist_ok=True)
    dt, warm, duration = opts["dt"], opts["warmup"], opts["duration"]
    lo, hi = opts["section"]
    # Columns: vehicle time, distance, speed squared time, acceleration squared
    # time (long/lat), stopped time. Four rows: overall, car, truck, bike.
    sums = np.zeros((4, 6))
    crossings = np.zeros(4, dtype=int)
    events = np.zeros(4, dtype=int)
    pair_time = np.zeros(4)
    seen = [set() for _ in range(4)]
    involved = [set() for _ in range(4)]
    types = {}
    prev_pairs = set()
    initial_pairs = 0
    entries = 0
    trajectory = {
        key: []
        for key in (
            "t",
            "id",
            "type",
            "u",
            "v",
            "speed",
            "speed_lat",
            "acc_long",
            "acc_lat",
        )
    }
    series = []
    record_stride = max(1, round(0.5 / dt))
    start = time.monotonic()
    for step in range(round(duration / dt)):
        t = step * dt
        f = road.fleet
        old_ids = f.ids.copy()
        u0, s0, lat0 = f.u.copy(), f.speed.copy(), f.speed_lat.copy()
        tid = f.type_id.copy()
        road.calc_accelerations()
        commanded_long, commanded_lat = f.acc_long.copy(), f.acc_lat.copy()
        road.update_speed_positions(dt)
        f = road.fleet
        order = np.argsort(f.ids)
        match = order[np.searchsorted(f.ids[order], old_ids)]
        u1, s1, lat1 = f.u[match], f.speed[match], f.speed_lat[match]
        current_pairs = overlap_pairs(f, lo, hi)
        types.update(zip(map(int, f.ids), map(int, f.type_id)))
        if t >= warm - 1e-9:
            if abs(t - warm) < 1e-8:
                initial_pairs = len(prev_pairs)
            w, distance, second, stopped = interval_integrals(
                u0, u1, s0, s1, lo, hi, dt, opts["stop"]
            )
            # Executed accelerations include speed and lateral-rate clipping.
            along, alat = (s1 - s0) / dt, (lat1 - lat0) / dt
            values = np.column_stack(
                (w, distance, second, w * along**2, w * alat**2, stopped)
            )
            cross = (u0 < hi) & (u1 >= hi)
            for group in range(4):
                mask = np.ones(len(tid), dtype=bool) if group == 0 else tid == group - 1
                sums[group] += values[mask].sum(axis=0)
                crossings[group] += cross[mask].sum()
                seen[group].update(map(int, old_ids[mask & (w > 0)]))
                relevant = {
                    p
                    for p in current_pairs
                    if group == 0 or any(types[i] == group - 1 for i in p)
                }
                events[group] += len(relevant - prev_pairs)
                pair_time[group] += len(relevant) * dt
                involved[group].update(
                    i
                    for p in relevant
                    for i in p
                    if group == 0 or types[i] == group - 1
                )
            if (step + 1) % round(1 / dt) == 0:
                series.append(
                    [
                        t + dt,
                        *sums[0],
                        int(crossings[0]),
                        len(current_pairs),
                        road.in_veh_count,
                    ]
                )
        prev_pairs = current_pairs
        if step % record_stride == 0:
            for key, arr in (
                ("t", np.full(len(old_ids), t)),
                ("id", old_ids),
                ("type", tid),
                ("u", u0),
                ("v", f.v[match] - 0.5 * (lat0 + lat1) * dt),
                ("speed", s0),
                ("speed_lat", lat0),
                ("acc_long", commanded_long),
                ("acc_lat", commanded_lat),
            ):
                trajectory[key].extend(arr.tolist())
        while road.fleet.n and road.fleet.u[0] > road.road_len:
            road.fleet.pop_front()
        dynamics_rng = road.fleet.rng
        road.fleet.rng = inflow_rng
        before = road.in_veh_count
        road.update_bc_up(demand, 0.1, 0.4, dt, 3)
        road.fleet.rng = dynamics_rng
        if t >= warm - 1e-9:
            entries += road.in_veh_count - before
        # Native three-slot spawn centres; >=0.4 m body clearance for trucks.
        road.time = t + dt
        road.itime = step + 1
        if (
            not np.isfinite(road.fleet.u).all()
            or not np.isfinite(road.fleet.speed).all()
        ):
            raise RuntimeError(f"Nonfinite state in {tag}")
    np.savez_compressed(
        out / f"{tag}.npz",
        **{k: np.asarray(v) for k, v in trajectory.items()},
        cumulative_series=np.asarray(series),
    )
    source_paths = [
        Path(__file__),
        Path(road_module.__file__),
        Path(force_module.__file__),
    ]
    if opts.get("driver"):
        source_paths.append(Path(opts["driver"]))
    metadata = dict(
        parameter=parameter,
        varied=varied,
        factor=factor,
        demand=demand,
        seed=seed,
        config=asdict(cfg),
        options=opts,
        initial_overlap_pairs=initial_pairs,
        dumax_lead=road.dumax_lead,
        dumax_lag=road.dumax_lag,
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths
        },
    )
    (out / f"{tag}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    window = duration - warm
    for group, label in enumerate(("all", *CLASSES)):
        vt, dist, second, long2, lat2, stopped = sums[group]
        mean = dist / vt if vt else np.nan
        rows.append(
            dict(
                run=tag,
                parameter=parameter,
                varied=varied,
                factor=factor,
                demand=demand,
                seed=seed,
                population=label,
                v0_car=cfg.car.v0,
                v0_truck=cfg.truck.v0,
                v0_bike=cfg.bike.v0,
                T_car=cfg.car.T,
                T_truck=cfg.truck.T,
                T_bike=cfg.bike.T,
                **{
                    f"{p}_{c}": getattr(getattr(cfg, c), p)
                    for p in ("s0", "a", "b")
                    for c in CLASSES
                },
                **{p: getattr(cfg, p) for p in GLOBAL_PARAMETERS},
                mean_speed=mean,
                speed_std=np.sqrt(max(0, second / vt - mean**2)) if vt else np.nan,
                qout=crossings[group] / window,
                rms_long=np.sqrt(long2 / vt) if vt else np.nan,
                rms_lat=np.sqrt(lat2 / vt) if vt else np.nan,
                stopped_pct=100 * stopped / vt if vt else np.nan,
                overlap_events=int(events[group]),
                overlap_pair_seconds=pair_time[group],
                involved_pct=100 * len(involved[group]) / len(seen[group])
                if seen[group]
                else np.nan,
                vehicle_seconds=vt,
                observed_vehicles=len(seen[group]),
                crossings=int(crossings[group]),
                achieved_inflow=entries / window,
                mean_density=vt / ((hi - lo) * window),
            )
        )
    pd.DataFrame(rows).to_csv(out / f"{tag}.csv", index=False)
    return (
        rows,
        f"{tag}: {time.monotonic() - start:.1f}s, speed={rows[0]['mean_speed']:.3f}, qout={rows[0]['qout']:.3f}",
    )
