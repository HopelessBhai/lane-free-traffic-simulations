"""Run the presentation subset of the archived nine-level sensitivity study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from .v0_sweep import run_case

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "v0": ["car", "bike"],
    "T": ["car"],
    "s0": ["car"],
    "a": ["car", "bike"],
    "b": ["bike"],
}


def tasks(one, selected=None):
    for parameter, classes in STUDIES.items():
        if selected is not None and parameter != selected:
            continue
        options = dict(
            length=200.0,
            width=9.3,
            section=[30.0, 170.0],
            dt=0.05,
            warmup=60.0,
            duration=180.0,
            stop=0.5,
            parameter=parameter,
            out=str(ROOT / "results/sensitivity" / parameter),
        )
        if one:
            yield "baseline", 1.0, 1.2, 1, options
            return
        settings = [("baseline", 1.0)] + [
            (c, n / 100) for c in classes for n in range(80, 121, 5) if n != 100
        ]
        for demand in (0.3, 1.2):
            for seed in (1, 2, 3):
                for cls, factor in settings:
                    yield cls, factor, demand, seed, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--parameter", choices=STUDIES)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for metrics, message in pool.map(run_case, tasks(args.one, args.parameter)):
            rows.extend(metrics)
            print(message, flush=True)
    for parameter, table in pd.DataFrame(rows).groupby("parameter"):
        reference = pd.read_csv(ROOT / "reference/sensitivity" / f"{parameter}.csv")
        keys = ["run", "population"]
        generated = table.set_index(keys).sort_index()
        expected = reference.set_index(keys).loc[generated.index]
        numeric = generated.select_dtypes("number").columns
        np.testing.assert_allclose(
            generated[numeric], expected[numeric], rtol=1e-9, atol=1e-10
        )
        name = "baseline.csv" if args.one else f"{parameter}.csv"
        table.to_csv(ROOT / "results/sensitivity" / name, index=False)


if __name__ == "__main__":
    main()
