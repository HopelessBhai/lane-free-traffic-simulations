"""Numeric similarity metrics for IAM vs pNeuma (numpy-only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from iam.core.fleet import TYPE_BIKE, TYPE_CAR, TYPE_TRUCK
from iam.recording import Recording


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic (max CDF gap)."""
    a = np.sort(np.asarray(a, dtype=float).ravel())
    b = np.sort(np.asarray(b, dtype=float).ravel())
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    vals = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, vals, side="right") / len(a)
    cdf_b = np.searchsorted(b, vals, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def wasserstein_1d(a: np.ndarray, b: np.ndarray, n_q: int = 256) -> float:
    """1D Wasserstein-1 via quantile matching."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    q = np.linspace(0.0, 1.0, n_q)
    qa = np.quantile(a, q)
    qb = np.quantile(b, q)
    return float(np.mean(np.abs(qa - qb)))


def iam_to_long(rec: Recording, warmup_s: float = 30.0) -> dict[str, np.ndarray]:
    """Flatten recording frames after warmup to point arrays."""
    t = rec.times
    keep_t = t >= warmup_s
    xs, ys, ss, accs, ts, kinds, tids = [], [], [], [], [], [], []
    # accel from speed differences per vehicle across frames
    # build per-id series
    id_speed: dict[int, list[tuple[float, float, float, float]]] = {}  # id -> (t,u,speed,v)
    id_type: dict[int, int] = {}

    for i in np.where(keep_t)[0]:
        m = rec.mask[i]
        for j in np.where(m)[0]:
            tid = int(rec.ids[i, j])
            typ = int(rec.type_id[i, j])
            if typ not in (TYPE_CAR, TYPE_BIKE, TYPE_TRUCK):
                continue
            id_type[tid] = typ
            id_speed.setdefault(tid, []).append(
                (float(t[i]), float(rec.u[i, j] - 0.5 * rec.length[i, j]), float(rec.speed[i, j]), float(rec.v[i, j]))
            )

    for tid, series in id_speed.items():
        series.sort(key=lambda z: z[0])
        arr = np.asarray(series)
        tt, uu, vv, yy = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        if len(tt) < 3:
            continue
        # central accel
        dt = np.diff(tt)
        dv = np.diff(vv)
        acc = np.empty_like(vv)
        acc[0] = dv[0] / max(dt[0], 1e-6)
        acc[-1] = dv[-1] / max(dt[-1], 1e-6)
        acc[1:-1] = (vv[2:] - vv[:-2]) / np.maximum(tt[2:] - tt[:-2], 1e-6)
        kind = {TYPE_BIKE: "bike", TYPE_TRUCK: "truck"}.get(id_type[tid], "car")
        xs.append(uu)
        ys.append(yy)
        ss.append(vv)
        accs.append(acc)
        ts.append(tt - warmup_s)
        kinds.extend([kind] * len(tt))
        tids.append(np.full(len(tt), tid, dtype=np.int64))

    if not xs:
        raise RuntimeError("empty IAM long form")

    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "speed": np.concatenate(ss),
        "lon_acc": np.concatenate(accs),
        "t": np.concatenate(ts),
        "kind": np.asarray(kinds),
        "track_id": np.concatenate(tids),
    }


def leader_gaps_with_speed(
    x: np.ndarray,
    t: np.ndarray,
    speed: np.ndarray,
    track_id: np.ndarray,
    kind: np.ndarray,
    dt_snap: float = 0.2,
    lane: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """1D gaps to the next vehicle ahead; with lane given, only to the next vehicle in the same lane."""
    t0, t1 = float(t.min()), float(t.max())
    snaps = np.arange(t0, t1, dt_snap)
    gaps, heads, kinds, bumper = [], [], [], []
    lane_arr = np.zeros(len(x), dtype=np.int64) if lane is None else np.asarray(lane)

    for ts in snaps:
        near = np.abs(t - ts) <= dt_snap * 0.5
        if near.sum() < 2:
            continue
        order = np.argsort(np.abs(t[near] - ts))
        local = np.where(near)[0]
        seen: dict[int, int] = {}
        for o in order:
            tid = int(track_id[local[o]])
            if tid not in seen:
                seen[tid] = int(local[o])
        idxs = np.array(list(seen.values()))
        for ln in np.unique(lane_arr[idxs]):
            sel = idxs[lane_arr[idxs] == ln]
            at_snap = x[sel] + speed[sel] * (ts - t[sel])
            order_x = np.argsort(at_snap)
            xx, vv, kk = at_snap[order_x], speed[sel][order_x], kind[sel][order_x]
            for i in range(len(xx) - 1):
                g = float(xx[i + 1] - xx[i])
                if g <= 0 or g > 80:
                    continue
                gaps.append(g)
                lengths = {"car": 4.5, "truck": 9.0, "bike": 2.0}
                bumper.append(g - 0.5 * (lengths[kk[i]] + lengths[kk[i + 1]]))
                kinds.append(kk[i])
                v = max(float(vv[i]), 0.3)
                heads.append(g / v)

    return {
        "gap": np.asarray(gaps, dtype=float),
        "bumper_gap": np.asarray(bumper, dtype=float),
        "headway": np.asarray(heads, dtype=float),
        "kind": np.asarray(kinds),
    }


def edie_fd(
    x: np.ndarray,
    t: np.ndarray,
    speed: np.ndarray,
    track_id: np.ndarray,
    road_len: float,
    dx: float = 20.0,
    dt: float = 10.0,
) -> dict[str, np.ndarray]:
    """Edie density = vehicle-time/area; flow = travelled distance/area.

    Integrate linearly interpolated trajectory segments clipped to each cell.
    Partial spatial/time cells are retained; missing multi-frame spans are excluded.
    """
    if road_len <= 0 or dx <= 0 or dt <= 0:
        raise ValueError("road_len, dx and dt must be positive")
    x, t = np.asarray(x), np.asarray(t)
    t0, t1 = float(t.min()), float(t.max())
    xe = np.unique(np.r_[np.arange(0.0, road_len, dx), road_len])
    te = np.unique(np.r_[np.arange(t0, t1, dt), t1])
    shape = (len(xe) - 1, len(te) - 1)
    presence, distance = np.zeros(shape), np.zeros(shape)
    for tid in np.unique(track_id):
        idx = np.where(track_id == tid)[0]
        idx = idx[np.argsort(t[idx])]
        tx, xx = t[idx], x[idx]
        gaps = np.diff(tx)
        positive = gaps[gaps > 0]
        if not len(positive):
            continue
        max_gap = 3.0 * float(np.median(positive))
        for k, span in enumerate(gaps):
            if span <= 0 or span > max_gap:
                continue
            ta, tb, xa, xb = tx[k], tx[k+1], xx[k], xx[k+1]
            if not np.all(np.isfinite([ta, tb, xa, xb])):
                continue
            cuts = [0.0, 1.0]
            cuts.extend(((te[(te > ta) & (te < tb)] - ta) / span).tolist())
            if xb != xa:
                cuts.extend(((xe[(xe > min(xa, xb)) & (xe < max(xa, xb))] - xa) / (xb - xa)).tolist())
            cuts = np.unique(cuts)
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                mid = (lo + hi) / 2.0
                xm, tm = xa + mid * (xb - xa), ta + mid * span
                i, j = np.searchsorted(xe, xm, side="right")-1, np.searchsorted(te, tm, side="right")-1
                if 0 <= i < shape[0] and 0 <= j < shape[1]:
                    presence[i, j] += (hi-lo) * span
                    distance[i, j] += (hi-lo) * abs(xb-xa)
    area = np.diff(xe)[:, None] * np.diff(te)[None, :]
    occupied = presence > 0
    return {"density": (presence / area)[occupied],
            "flow": (distance / area)[occupied],
            "speed": (distance[occupied] / presence[occupied])}



@dataclass
class MetricRow:
    name: str
    group: str
    n_ref: int
    n_sim: int
    mean_ref: float
    mean_sim: float
    ks: float
    w1: float


def compare_distributions(
    ref: np.ndarray,
    sim: np.ndarray,
    name: str,
    group: str,
) -> MetricRow:
    ref = np.asarray(ref, dtype=float).ravel()
    sim = np.asarray(sim, dtype=float).ravel()
    ref = ref[np.isfinite(ref)]
    sim = sim[np.isfinite(sim)]
    return MetricRow(
        name=name,
        group=group,
        n_ref=len(ref),
        n_sim=len(sim),
        mean_ref=float(np.mean(ref)) if len(ref) else float("nan"),
        mean_sim=float(np.mean(sim)) if len(sim) else float("nan"),
        ks=ks_distance(ref, sim) if len(ref) and len(sim) else float("nan"),
        w1=wasserstein_1d(ref, sim) if len(ref) and len(sim) else float("nan"),
    )
