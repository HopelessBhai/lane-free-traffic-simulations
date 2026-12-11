"""Calibrated IAM parameters and KS metrics across pNEUMA sections and Songdo exit legs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from iam.recording import Recording

HERE = Path(__file__).resolve().parent
RUNS = [("pNEUMA", str(i)) for i in (1, 2, 3)] + [("Songdo", s) for s in "ABC"]

METRICS = ("speed", "lon_acc", "gap", "headway")
PARAMS = ("v0", "s0", "T")
CLASSES = ("car", "bike", "truck")


def mean_ks(path: Path) -> dict[str, float]:
    """Mean KS over seeds per metric (group all), plus the data mean speed."""
    ks: dict[str, list[float]] = {}
    out: dict[str, float] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["group"].startswith("all/"):
                ks.setdefault(f"ks_{r['name']}", []).append(float(r["ks"]))
                if r["name"] == "speed":
                    out["mean_speed"] = float(r["mean_ref"])
    out.update({k: float(np.mean(v)) for k, v in ks.items()})
    return out


def collect(runs_root: Path | None = None) -> list[dict]:
    rows = []
    runs_root = runs_root or HERE / "results"
    for ds, site in RUNS:
        d = runs_root / f"{'pneuma' if ds == 'pNEUMA' else 'songdo'}_{site}"
        meta = json.loads((d / "corridor.json").read_text())
        if "pipeline_revision" not in meta:
            print(f"WARNING: {d} contains historical pre-audit results.", file=sys.stderr)
        rec = Recording.load(d / "iam_seed42.npz")
        c, sp = meta["corridor"], meta["spacing"]
        row = dict(
            pipeline_revision=meta.get("pipeline_revision", "legacy-pre-audit"),
            dataset=ds,
            site=site,
            label=f"{'P' if ds == 'pNEUMA' else 'S'}{site}",
            road_len=rec.road_len,
            road_width=rec.road_width,
            n_tracks=c["n_tracks"],
            minority=c.get("frac_bike", c.get("frac_truck")),
            density=c.get("mean_density", meta.get("mean_density")),
        )
        for cl in CLASSES:
            for p in PARAMS:
                row[f"{p}_{cl}"] = sp.get(f"{p}_{cl}", np.nan)
        row.update(mean_ks(d / "metrics.csv"))
        rows.append(row)
    if len({r["pipeline_revision"] for r in rows}) != 1:
        raise ValueError("Cannot compare results from different pipeline revisions; rerun all cases.")
    return rows


def plot(rows: list[dict], out: Path) -> None:
    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    units = {"v0": "v0 [m/s]", "s0": "s0 [m]", "T": "T [s]"}
    for ax, p in zip(axes.flat[:3], PARAMS):
        for k, (cl, col) in enumerate(zip(CLASSES, ("C0", "C1", "C2"))):
            vals = np.array([r[f"{p}_{cl}"] for r in rows], dtype=float)
            ax.bar(x + (k - 1) * 0.27, np.nan_to_num(vals), 0.27, color=col, label=cl)
        ax.axvline(2.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(x, labels)
        ax.set_ylabel(units[p])
        ax.set_title(f"{p} (P = pNEUMA section, S = Songdo site)")
        ax.legend()
    ax = axes[1, 1]
    for k, m in enumerate(METRICS):
        ax.bar(x + (k - 1.5) * 0.2, [r.get(f"ks_{m}", np.nan) for r in rows], 0.2, label=m)
    ax.axvline(2.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, labels)
    ax.set_ylabel("KS (mean of 3 seeds, lower is better)")
    ax.set_title("IAM vs data fit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, help="Root with pneuma_1/2/3 and songdo_A/B/C subdirectories")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    args.out = args.out or args.runs_root or HERE / "results"
    args.out.mkdir(parents=True, exist_ok=True)
    rows = collect(args.runs_root)
    keys = list(rows[0].keys() | set().union(*(r.keys() for r in rows)))
    order = ["dataset", "site", "label"] + sorted(k for k in keys if k not in ("dataset", "site", "label"))
    with (args.out / "params_compare.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=order)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    plot(rows, args.out / "params_compare.png")

    print(f"{'run':4s} {'L':>5s} {'W':>5s} {'v':>6s} {'k':>7s} | " + " ".join(f"{p}_{c[:2]:>2s}" for c in CLASSES for p in PARAMS))
    for r in rows:
        vals = " ".join(f"{r[f'{p}_{c}']:6.2f}" for c in CLASSES for p in PARAMS)
        print(f"{r['label']:4s} {r['road_len']:5.0f} {r['road_width']:5.1f} {r['mean_speed']:6.2f} {r['density']:7.4f} | {vals}")
    print("\nKS: " + ", ".join(f"{r['label']} " + "/".join(f"{r.get(f'ks_{m}', np.nan):.2f}" for m in METRICS) for r in rows))
    print(f"\nWrote {args.out / 'params_compare.csv'} and {args.out / 'params_compare.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
