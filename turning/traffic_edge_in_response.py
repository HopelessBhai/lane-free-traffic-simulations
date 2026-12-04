"""Approved case: route the front-corner lateral edge signal through R.

Run: uv run python experiments/traffic_edge_in_response.py
Defaults match the reviewed 60 s / 30% additional-turner experiment.
Uses the permanent single-branch formulation in traffic_full.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import traffic_full
from animate import animate_traffic
from iam.core.config import SimulationConfig
from turning_audit import arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=float, default=0.1)
    parser.add_argument("--q", type=float, default=5.0)
    parser.add_argument("--tend", type=float, default=60.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--turn-veh-frac", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/traffic_edge_in_response_tf0.3_60s.png"))
    options = parser.parse_args()
    if options.out.suffix != ".png":
        parser.error("--out must end in .png")
    args = arguments(tend=options.tend, dt=options.dt, t_warm=10.0,
                     turn_veh_frac=options.turn_veh_frac)
    run = traffic_full.simulate(options.k, options.q, args, SimulationConfig(), options.seed)
    active = np.isfinite(run["X"])
    for key in ("Y", "H", "S", "A", "VD"):
        if not np.all(np.isfinite(run[key][active])):
            raise RuntimeError(f"Nonfinite active state in {key}")
    if np.any(run["S"][active] < 0):
        raise RuntimeError("Negative speed")
    simulator = Path(traffic_full.__file__)
    row = {key: value for key, value in run["m"].items() if key != "speed_by_type"}
    row.update({f"mean_speed_{name}": value for name, value in run["m"]["speed_by_type"].items()})
    row.update(q=options.q, seed=options.seed, dt=args.dt, tend=args.tend,
               frac_truck=args.frac_truck, frac_bike=args.frac_bike,
               turn_veh_frac=args.turn_veh_frac, planned_braking=False, approach_braking="required",
               tau_pref=args.tau_pref, side_guard=args.side_guard, bike_tweak=args.bike_tweak,
               simulator_sha256=hashlib.sha256(simulator.read_bytes()).hexdigest(),
               runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    options.out.parent.mkdir(parents=True, exist_ok=True)
    with options.out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row, indent=2), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for edge in run["road"].edge_polylines():
        axes[0].plot(edge[:, 0], edge[:, 1], "k-", lw=1)
    for i in np.flatnonzero(run["turners"]):
        axes[0].plot(run["X"][:, i], run["Y"][:, i], alpha=0.6)
    axes[0].set(xlabel="x [m], code frame: along approach", ylabel="y [m]",
                title="Turning trajectories", xlim=(110, 250), ylim=(-9, 65), aspect="equal")
    axes[1].plot(run["t"], run["S"][:, run["turner"]])
    axes[1].set(xlabel="t [s]", ylabel="speed [m/s]", title="Tracked turning car")
    axes[2].plot(run["t"], run["coll_cum"])
    axes[2].set(xlabel="t [s]", ylabel="body-overlap event count", title="Cumulative overlaps")
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.suptitle("Approved model: front-edge lateral response in R; pursuit-only steering")
    fig.tight_layout()
    fig.savefig(options.out, dpi=120)
    plt.close(fig)
    print(f"saved {options.out}; rendering video", flush=True)
    road, band = run["road"], run["band"]
    animate_traffic(
        [run],
        [f"Edge in R; k={options.k:g} veh/m, q={options.q:g} veh/s, "
         f"{options.turn_veh_frac:.0%} additional turners, seed {options.seed}"],
        str(options.out.with_suffix(".mp4")),
        edges=road.edge_polylines(), bands=band.limit_lines(),
        xlim=(road.xe - 90, road.xc + road.hw + 40), ylim=(-road.hw - 4, road.cc[1] + 30),
        title="Edge in R, pursuit-only steering | code frame: x along approach, y lateral/exit\n"
              "Car blue, truck orange, bike green, turners red; yellow outline = body overlap",
    )


if __name__ == "__main__":
    main()
