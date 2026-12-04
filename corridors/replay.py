"""Replay the six 180-second windows with their archived October IAM dynamics."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from corridors import compare_pneuma, compare_songdo
from corridors.plot_inputs import prepare

ROOT = Path(__file__).resolve().parents[1]
CASES = [f"pneuma_{n}" for n in (1, 2, 3)] + [f"songdo_{s}" for s in "ABC"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--reselect", action="store_true")
    args = parser.parse_args()
    windows = json.loads((ROOT / "corridors/windows.json").read_text())
    out = ROOT / "results/corridors"
    reference = pd.read_csv(ROOT / "reference/corridors/summary.csv").set_index("case")
    for case in [args.case] if args.case else CASES:
        window = None if args.reselect else windows[case]
        city, site = case.split("_")
        flags = ["--seeds", "42", "--out", str(out / case)]
        if city == "pneuma":
            compare_pneuma.main(
                ["--pneuma", str(args.data / f"pNeuma_{site}.csv"), *flags],
                window=window,
            )
        else:
            compare_songdo.main(
                ["--data", str(args.data / "Songdo"), "--site", site, *flags],
                window=window,
            )
        table = (
            pd.read_csv(out / case / "metrics.csv")
            .query("group == 'all/seed42'")
            .set_index("name")
        )
        for metric in ("speed", "gap"):
            expected = reference.loc[case, f"ks_{metric}"]
            actual = table.loc[metric, "ks"]
            if abs(expected - actual) > 0.00011:
                raise ValueError(
                    f"{case} {metric} KS {actual} differs from reference {expected}"
                )
    if args.case is None:
        prepare(args.data, out, out)
        subprocess.run(
            [
                sys.executable,
                "-P",
                "-m",
                "corridors.compare_datasets",
                "--runs-root",
                str(out),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
