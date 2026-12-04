"""Generate compact plot inputs from Athens tracks and the Songdo C replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from corridors.metrics import iam_to_long, ks_distance, leader_gaps_with_speed
from corridors.pneuma import load_pneuma
from corridors.songdo import load_session, extract_points, _project
from iam.recording import Recording


def prepare(data, runs, out):
    out.mkdir(parents=True, exist_ok=True)
    tracks = sorted(load_pneuma(data / "pNeuma_1.csv"), key=lambda t: t.kind == "bike")
    np.savez_compressed(
        out / "athens_tracks.npz",
        **{
            f"{i}_{t.kind}": np.column_stack(
                ((t.lon[::8] - 23.737) * 88000, (t.lat[::8] - 37.977) * 111000)
            )
            for i, t in enumerate(tracks)
        },
    )
    case = runs / "songdo_C"
    c = json.loads((case / "corridor.json").read_text())["corridor"]
    frame = load_session(next((data / "Songdo").rglob(c["session"] + ".csv")))
    ref = extract_points(frame, c, c["t_min"], c["t_max"])
    sim = iam_to_long(Recording.load(case / "iam_seed42.npz"), 0)
    samples = {}
    for label, points in [("observed", ref), ("iam", sim)]:
        samples[label + "_speed"] = points["speed"]
        samples[label + "_gap"] = leader_gaps_with_speed(
            *(points[k] for k in ("x", "t", "speed", "track_id", "kind"))
        )["gap"]
    curves = {}
    for metric in ("speed", "gap"):
        curves["ks_" + metric] = ks_distance(
            samples["observed_" + metric], samples["iam_" + metric]
        )
        for label in ("observed", "iam"):
            sample = np.sort(samples[label + "_" + metric])
            i = np.unique(
                np.linspace(0, len(sample) - 1, min(len(sample), 1000)).astype(int)
            )
            curves[label + "_" + metric] = np.column_stack(
                (sample[i], (i + 1) / len(sample))
            )
    np.savez_compressed(out / "songdo_cdf.npz", **curves)
    paths = {}
    for vehicle, g in frame[frame.t.between(c["t_min"], c["t_max"])].groupby("id"):
        x, y = _project(
            g.X.to_numpy()[::3], g.Y.to_numpy()[::3], c["x0"], c["y0"], c["heading_rad"]
        )
        paths[str(vehicle)] = np.column_stack((x, y - c["y_center"]))
    np.savez_compressed(out / "songdo_paths.npz", **paths)
    (out / "songdo_geometry.json").write_text(json.dumps(c, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.runs, args.out)
