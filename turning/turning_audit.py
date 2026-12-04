"""Four controlled turning cases using only the corrected traffic implementation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

import traffic_full
from animate import animate_traffic
from iam.core.config import SimulationConfig


def arguments(**changes):
    values = dict(W=9.3, rc=5.0, xe=200.0, front_gap=10.0, turn_x=100.0,
                  turn_veh_frac=0.0, tend=25.0, dt=0.05, t_warm=0.0,
                  frac_truck=0.1, frac_bike=0.4, y_jit=0.2, dv0=0.1,
                  deltamax=35.0, tie_eps=0.05, bike_tweak=True,
                  side_guard=True, tau_pref=2.0, ldmin=3.0, tL=0.5, alatmax=3.0)
    values.update(changes)
    return SimpleNamespace(**values)


def quiet_config():
    cfg = SimulationConfig()
    cfg.acc_noise_ampl_lat = cfg.acc_noise_ampl_long = 0.0
    return cfg


def run_case(case):
    args = arguments(turn_veh_frac=1.0 if case in ('bike', 'truck') else 0.5)
    if case == 'alone':
        return traffic_full.simulate(0.0, 0.0, args, quiet_config(), 1)
    if case in ('bike', 'truck'):
        tid = traffic_full.BIKE if case == 'bike' else traffic_full.TRUCK
        y, speed = (-3.1, 13.0) if case == 'bike' else (0.0, 9.0)
        fleet = [(traffic_full.CAR, 100.0, 0.0, 11.0, True),
                 (tid, 140.0, y, speed, False)]
        with patch.object(traffic_full, 'initial_fleet', return_value=fleet):
            return traffic_full.simulate(0.1, 0.0, args, quiet_config(), 1)
    return traffic_full.simulate(0.05, 0.3, args, quiet_config(), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiments/turning_audit.png'))
    args = parser.parse_args()
    cases = [('alone', 'car alone'), ('bike', 'car + turning bike'),
             ('truck', 'car + turning truck'), ('mixed', 'sparse mixed traffic')]
    runs, labels, rows = [], [], []
    for case, label in cases:
        run = run_case(case)
        runs.append(run)
        labels.append(label)
        m = run['m']
        rows.append(dict(case=label, n_turners=m['n_turners'], n_turned=m['n_turned'],
                         events=m['events'], t_turn=m['t_turn']))
        print(rows[-1], flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, run, label in zip(axes.flat, runs, labels):
        for tid, color in enumerate(('tab:blue', 'tab:orange', 'tab:green')):
            for i in np.flatnonzero(run['types'] == tid):
                ax.plot(run['t'], run['S'][:, i], color=color, alpha=0.7)
        ax.set(title=label, xlabel='t [s]', ylabel='speed [m/s]')
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    plt.close(fig)
    with args.out.with_suffix('.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    road, band = runs[-1]['road'], runs[-1]['band']
    animate_traffic(runs, labels, str(args.out.with_suffix('.mp4')),
                    edges=road.edge_polylines(), bands=band.limit_lines(),
                    xlim=(road.xe - 90, road.xc + road.hw + 25),
                    ylim=(-road.hw - 4, road.cc[1] + 60),
                    title='Turning audit: code frame (x along approach, y lateral); all turners red')


if __name__ == '__main__':
    main()
