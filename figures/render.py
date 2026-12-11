"""Redraw the illustrated model and result plots of the presentation."""

import argparse
from pathlib import Path
import subprocess
import sys
from io import BytesIO

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", action="store_true")
    args = parser.parse_args()
    source = ROOT / ("results" if args.from_runs else "reference")
    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    for plot in (
        "comparisons",
        "corridor_contrast",
        "sensitivity_and_recovery",
        "collision_counts",
        "geometry",
    ):
        subprocess.run(
            [sys.executable, ROOT / "figures" / f"{plot}.py", source], check=True
        )
    name = "traffic_edge_in_response_tf0.3_60s.mp4"
    video = source / "turning" / name if args.from_runs else ROOT / "experiments" / name
    frame = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-ss",
            "22",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-threads",
            "1",
            "-",
        ]
    )
    with Image.open(BytesIO(frame)) as image:
        image.crop((580, 145, 1640, 885)).save(out / "turning.png")
    print(f"Saved presentation figures in {out}")


if __name__ == "__main__":
    main()
