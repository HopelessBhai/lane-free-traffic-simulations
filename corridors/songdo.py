"""Load Songdo Traffic trajectories and pick a free-flowing exit-leg corridor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KMH_TO_MS = 1.0 / 3.6
# Vehicle_Class: 0 car/van, 1 bus, 2 truck, 3 motorcycle (dropped, ~1% of vehicles)
CLASS_TO_KIND = {0: "car", 1: "truck", 2: "truck"}
USECOLS = [
    "Vehicle_ID",
    "Local_Time",
    "Local_X",
    "Local_Y",
    "Vehicle_Class",
    "Vehicle_Speed",
    "Vehicle_Acceleration",
    "Road_Section",
    "Lane_Number",
]


@dataclass
class SongdoCorridor:
    site: str
    session: str
    section: str
    x0: float  # origin (Local_X) [m]
    y0: float  # origin (Local_Y) [m]
    heading_rad: float  # +x = direction of travel
    x_min: float
    x_max: float
    y_center: float
    y_half_width: float
    n_lanes: int
    road_width: float
    t_min: float
    t_max: float
    road_len: float
    n_tracks: int
    frac_truck: float
    mean_speed: float
    crawl_frac: float

    def to_dict(self) -> dict:
        return asdict(self)


def site_sessions(root: str | Path, site: str) -> list[Path]:
    return sorted(Path(root).glob(f"*_{site}/*_{site}_*.csv"))


def load_session(path: str | Path) -> pd.DataFrame:
    """One session CSV -> long frame with t [s], speed [m/s], acc [m/s^2], kind."""
    d = pd.read_csv(path, usecols=USECOLS, dtype={"Road_Section": "string"})
    d = d[d["Vehicle_Class"].isin(CLASS_TO_KIND)].copy()
    d["t"] = pd.to_timedelta(d["Local_Time"]).dt.total_seconds()
    d = d.drop(columns="Local_Time").rename(
        columns={
            "Vehicle_ID": "id",
            "Local_X": "X",
            "Local_Y": "Y",
            "Vehicle_Class": "cls",
            "Road_Section": "section",
            "Lane_Number": "lane",
        }
    )
    d["kind"] = d["cls"].map(CLASS_TO_KIND)
    d["speed"] = d["Vehicle_Speed"] * KMH_TO_MS
    d = d.sort_values(["id", "t"]).reset_index(drop=True)
    # Acceleration is missing at track ends: fill from the speed derivative.
    dv = d.groupby("id")["speed"].diff()
    dt = d.groupby("id")["t"].diff()
    d["acc"] = d["Vehicle_Acceleration"].fillna(dv / dt)
    d = d.drop(columns=["Vehicle_Speed", "Vehicle_Acceleration"])
    return d[np.isfinite(d["speed"]) & np.isfinite(d["acc"])].reset_index(drop=True)


def _axis(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    pts = np.column_stack([X - X.mean(), Y - Y.mean()])
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    return vt[0]


def _project(X, Y, x0, y0, heading):
    c, s = np.cos(heading), np.sin(heading)
    dx, dy = X - x0, Y - y0
    return dx * c + dy * s, -dx * s + dy * c


def section_stats(d: pd.DataFrame, crawl: float = 1.0) -> pd.DataFrame:
    """Per labelled section: points, vehicles, mean speed, crawl fraction, length along its axis."""
    rows = []
    for sec, g in d.dropna(subset=["section"]).groupby("section"):
        if len(g) < 200:
            continue
        ax = _axis(g["X"].to_numpy(), g["Y"].to_numpy())
        proj = (g["X"] - g["X"].mean()) * ax[0] + (g["Y"] - g["Y"].mean()) * ax[1]
        lo, hi = np.percentile(proj, [1, 99])
        rows.append(
            dict(
                section=sec,
                n=len(g),
                n_veh=g["id"].nunique(),
                v_mean=float(g["speed"].mean()),
                crawl=float((g["speed"] < crawl).mean()),
                length=float(hi - lo),
                n_lanes=int(np.nanmax(g["lane"])) if g["lane"].notna().any() else 0,
            )
        )
    return pd.DataFrame(rows)


def pick_exit_section(
    sessions: list[pd.DataFrame],
    max_crawl: float = 0.03,
    min_len: float = 20.0,
) -> tuple[str, pd.DataFrame]:
    """Exit leg = section with almost no stopped points; best = most vehicles x length over sessions."""
    stats = []
    for i, d in enumerate(sessions):
        s = section_stats(d)
        s["session"] = i
        stats.append(s)
    st = pd.concat(stats, ignore_index=True)
    agg = st.groupby("section").agg(
        n_veh=("n_veh", "sum"),
        v_mean=("v_mean", "mean"),
        crawl=("crawl", "median"),
        crawl_max=("crawl", "max"),
        length=("length", "median"),
        n_lanes=("n_lanes", "max"),
    )
    agg["score"] = agg["n_veh"] * agg["length"]
    ok = agg[(agg["crawl"] < max_crawl) & (agg["length"] >= min_len)]
    if ok.empty:
        raise RuntimeError(f"no exit-leg section (crawl<{max_crawl}, len>={min_len})\n{agg}")
    return str(ok["score"].idxmax()), agg.sort_values("score", ascending=False)


def section_geometry(sessions: list[pd.DataFrame], section: str, max_len: float = 120.0) -> dict:
    """
    Axis, along-x extent and lateral band of a section; +x points along travel.

    The labelled polygon is short, so x_max is extended downstream to the 99th percentile of
    straight-moving points in the same lateral band (capped at max_len).
    """
    g = pd.concat([d[d["section"] == section] for d in sessions], ignore_index=True)
    X, Y = g["X"].to_numpy(), g["Y"].to_numpy()
    x0, y0 = float(X.mean()), float(Y.mean())
    ax = _axis(X, Y)
    heading = float(np.arctan2(ax[1], ax[0]))
    x, _ = _project(X, Y, x0, y0, heading)
    # IDs are unique only within each session.
    displacements = []
    for d in sessions:
        for _, tr in d[d["section"] == section].groupby("id"):
            tr = tr.sort_values("t")
            px, _ = _project(tr["X"].to_numpy(), tr["Y"].to_numpy(), x0, y0, heading)
            if len(px) > 1:
                displacements.append(px[-1] - px[0])
    if np.median(displacements) < 0:
        heading += np.pi
    x, y = _project(X, Y, x0, y0, heading)
    x_lo, x_hi = np.percentile(x, [1, 99])
    y_lo, y_hi = np.percentile(y, [1, 99])
    n_lanes = int(np.nanmax(g["lane"]))
    # centres span (n_lanes - 1) lanes; add one lane width for the outer half-lanes
    w_lane = (y_hi - y_lo) / max(n_lanes - 1, 1)
    road_width = float(np.clip((y_hi - y_lo) + w_lane, 3.0 * n_lanes, 3.6 * n_lanes))
    geom = dict(
        x0=x0,
        y0=y0,
        heading_rad=heading,
        x_min=float(x_lo),
        x_max=float(x_lo + max_len),
        y_center=float(0.5 * (y_lo + y_hi)),
        y_half_width=0.5 * road_width,
        n_lanes=n_lanes,
        road_width=road_width,
    )
    xs = []
    for d in sessions[:3]:
        p = extract_points(d, geom, -np.inf, np.inf)
        xs.append(p["x"])
    x_ext = float(np.percentile(np.concatenate(xs), 99))
    geom["x_max"] = float(geom["x_min"] + min(max_len, max(x_hi - x_lo, np.floor(x_ext / 5.0) * 5.0)))
    return geom


def extract_points(
    d: pd.DataFrame,
    geom: dict,
    t0: float,
    t1: float,
    max_heading_deg: float = 25.0,
    max_dwell_s: float = 3.0,
    crawl: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Points inside the corridor box and window, x from the upstream end, y from the road centre.

    Tracks are clipped to the box first (they turn inside the intersection), then kept if their
    in-box displacement is within max_heading_deg of +x and they do not dwell.
    """
    x, y = _project(d["X"].to_numpy(), d["Y"].to_numpy(), geom["x0"], geom["y0"], geom["heading_rad"])
    y = y - geom["y_center"]
    t = d["t"].to_numpy()
    box = (
        (x >= geom["x_min"])
        & (x <= geom["x_max"])
        & (np.abs(y) <= geom["y_half_width"])
        & (t >= t0)
        & (t <= t1)
    )
    sub = d.loc[box, ["id", "kind", "speed", "acc"]].copy()
    sub["x"] = x[box] - geom["x_min"]
    sub["y"] = y[box]
    sub["t"] = t[box] - t0
    dt = float(np.median(np.diff(np.sort(d.loc[d["id"] == d["id"].iloc[0], "t"].to_numpy()))))

    keep = []
    tan_max = np.tan(np.deg2rad(max_heading_deg))
    for tid, g in sub.groupby("id"):
        if len(g) < 5:
            continue
        ddx = g["x"].iloc[-1] - g["x"].iloc[0]
        ddy = g["y"].iloc[-1] - g["y"].iloc[0]
        if ddx <= 1.0 or abs(ddy) > tan_max * ddx:
            continue
        if (g["speed"] < crawl).sum() * dt >= max_dwell_s:
            continue
        keep.append(tid)
    sub = sub[sub["id"].isin(keep)]
    return {
        "x": sub["x"].to_numpy(),
        "y": sub["y"].to_numpy(),
        "speed": sub["speed"].to_numpy(),
        "lon_acc": sub["acc"].to_numpy(),
        "t": sub["t"].to_numpy(),
        "kind": sub["kind"].to_numpy().astype(str),
        "track_id": sub["id"].to_numpy().astype(np.int64),
        "dt": dt,
    }


def pick_window(
    sessions: list[pd.DataFrame],
    geom: dict,
    window: float = 180.0,
    step: float = 10.0,
    max_crawl: float = 0.03,
    min_coverage: float = 0.85,
) -> tuple[int, float, float]:
    """
    (session index, t0, t1) with the most vehicles in the box and no stop cues.

    The drone view drifts between periods, so the window must also see vehicles over
    at least min_coverage of the corridor length.
    """
    best = None
    road_len = geom["x_max"] - geom["x_min"]
    for i, d in enumerate(sessions):
        x, y = _project(d["X"].to_numpy(), d["Y"].to_numpy(), geom["x0"], geom["y0"], geom["heading_rad"])
        y = y - geom["y_center"]
        inb = (x >= geom["x_min"]) & (x <= geom["x_max"]) & (np.abs(y) <= geom["y_half_width"])
        t, ids, sp = d["t"].to_numpy()[inb], d["id"].to_numpy()[inb], d["speed"].to_numpy()[inb]
        xb = x[inb] - geom["x_min"]
        if len(t) == 0:
            continue
        for t0 in np.arange(t.min(), t.max() - window, step):
            m = (t >= t0) & (t <= t0 + window)
            if m.sum() < 100:
                continue
            cr = float(np.mean(sp[m] < 1.0))
            if cr > max_crawl:
                continue
            lo, hi = np.percentile(xb[m], [1, 99])
            if hi - lo < min_coverage * road_len:
                continue
            n = len(np.unique(ids[m]))
            if best is None or n > best[0]:
                best = (n, i, float(t0), float(t0 + window))
    if best is None:
        raise RuntimeError("no clean window")
    return best[1], best[2], best[3]
