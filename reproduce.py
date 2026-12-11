"""Reproduce the CE 299 presentation studies from any working directory."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def launch(*args, historical=False):
    paths = [ROOT / "historical", ROOT] if historical else [ROOT]
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), MPLBACKEND="Agg"
    )
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    figures = commands.add_parser(
        "figures", help="draw slide figures from packaged results"
    )
    figures.add_argument(
        "--from-runs", action="store_true", help="use regenerated study results"
    )
    studies = commands.add_parser("run").add_subparsers(dest="study", required=True)
    c = studies.add_parser("corridors")
    c.add_argument(
        "--reselect",
        action="store_true",
        help="repeat corridor/window selection from raw inputs",
    )
    c.add_argument("--data", type=Path, default=ROOT / "datasets")
    c.add_argument(
        "--case",
        choices=[
            "pneuma_1",
            "pneuma_2",
            "pneuma_3",
            "songdo_A",
            "songdo_B",
            "songdo_C",
        ],
    )
    s = studies.add_parser("sensitivity")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--parameter", choices=["v0", "T", "s0", "a", "b"])
    s.add_argument(
        "--one", action="store_true", help="one full baseline run at demand 1.2, seed 1"
    )
    p = studies.add_parser("platoon")
    p.add_argument("--smoke", action="store_true")
    studies.add_parser("turning")
    args = parser.parse_args()
    if args.command == "figures":
        launch("figures/render.py", *(["--from-runs"] if args.from_runs else []))
    elif args.study == "turning":
        launch(
            "turning/traffic_edge_in_response.py",
            "--out",
            RESULTS / "turning/traffic_edge_in_response_tf0.3_60s.png",
        )
    elif args.study == "platoon":
        launch("platoon/run.py", *(["--smoke"] if args.smoke else []))
    elif args.study == "sensitivity":
        launch(
            "-P",
            "-m",
            "sensitivity.run",
            "--workers",
            args.workers,
            *(["--parameter", args.parameter] if args.parameter else []),
            *(["--one"] if args.one else []),
            historical=True,
        )
    else:
        launch(
            "-P",
            "-m",
            "corridors.replay",
            "--data",
            args.data.resolve(),
            *(["--reselect"] if args.reselect else []),
            *(["--case", args.case] if args.case else []),
            historical=True,
        )


if __name__ == "__main__":
    main()
