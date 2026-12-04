"""Load pNeuma trajectories and pick a midblock (no signal/intersection) corridor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

KEEP_TYPES = {"Car", "Motorcycle"}
TYPE_TO_CLASS = {"Car": "car", "Motorcycle": "bike"}
KMH_TO_MS = 1.0 / 3.6  # pNeuma speed column is km/h; everything downstream is m/s


@dataclass
class Track:
    track_id: int
    kind: str  # car | bike
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    speed: np.ndarray
    lon_acc: np.ndarray
    lat_acc: np.ndarray


@dataclass
class Corridor:
    """Selected midblock window in local road coordinates."""

    origin_lat: float
    origin_lon: float
    heading_rad: float  # along-corridor axis
    x_min: float
    x_max: float
    y_center: float
    y_half_width: float
    t_min: float
    t_max: float
    road_len: float
    n_tracks: int
    frac_bike: float
    mean_speed: float
    mean_density: float  # veh/m (along corridor, time-averaged)
    reject_notes: list[str]


def _latlon_to_xy(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular local meters (east, north)."""
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(np.deg2rad(lat0))
    east = (lon - lon0) * m_per_deg_lon
    north = (lat - lat0) * m_per_deg_lat
    return east, north


def load_pneuma(
    path: str | Path,
    keep_types: set[str] | None = None,
) -> list[Track]:
    """Parse wide semicolon pNeuma CSV into per-track arrays."""
    keep_types = keep_types or KEEP_TYPES
    path = Path(path)
    tracks: list[Track] = []

    with path.open() as f:
        _ = f.readline()
        for line in f:
            parts = [p.strip() for p in line.strip().rstrip(";").split(";")]
            if len(parts) < 10:
                continue
            typ = parts[1]
            if typ not in keep_types:
                continue
            track_id = int(float(parts[0]))
            traj = parts[4:]
            n = len(traj) // 6
            if n < 10:
                continue
            lat = np.empty(n)
            lon = np.empty(n)
            speed = np.empty(n)
            lon_acc = np.empty(n)
            lat_acc = np.empty(n)
            t = np.empty(n)
            for i in range(n):
                base = 6 * i
                lat[i] = float(traj[base])
                lon[i] = float(traj[base + 1])
                speed[i] = float(traj[base + 2]) * KMH_TO_MS
                lon_acc[i] = float(traj[base + 3])
                lat_acc[i] = float(traj[base + 4])
                t[i] = float(traj[base + 5])
            tracks.append(
                Track(
                    track_id=track_id,
                    kind=TYPE_TO_CLASS[typ],
                    t=t,
                    lat=lat,
                    lon=lon,
                    speed=speed,
                    lon_acc=lon_acc,
                    lat_acc=lat_acc,
                )
            )
    return tracks


def _track_heading(east: np.ndarray, north: np.ndarray) -> tuple[float, float]:
    """Principal-axis heading and R^2 of linear fit."""
    if len(east) < 5:
        return 0.0, 0.0
    pts = np.column_stack([east - east.mean(), north - north.mean()])
    # SVD principal direction
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    axis = vt[0]
    # PCA sign is arbitrary; use observed travel direction.
    if np.dot(axis, [east[-1] - east[0], north[-1] - north[0]]) < 0:
        axis = -axis
    heading = float(np.arctan2(axis[1], axis[0]))
    proj = pts @ axis
    # residual variance for R^2
    resid = pts - np.outer(proj, axis)
    ss_tot = float(np.sum(pts**2))
    ss_res = float(np.sum(resid**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return heading, r2


def _wrap_angle_diff(a: float, b: float) -> float:
    d = (a - b + np.pi) % (2 * np.pi) - np.pi
    return abs(float(d))


@dataclass
class _Candidate:
    heading: float
    x_min: float
    x_max: float
    y_center: float
    y_half: float
    t_min: float
    t_max: float
    score: float
    n_tracks: int
    frac_bike: float
    mean_speed: float
    mean_density: float
    reject: list[str]


def _project(east: np.ndarray, north: np.ndarray, heading: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = np.cos(heading), np.sin(heading)
    x = east * c + north * s
    y = -east * s + north * c
    return x, y


def _window_rejects(
    x: np.ndarray,
    y: np.ndarray,
    speed: np.ndarray,
    kinds: list[str],
    track_ids: np.ndarray,
    x_min: float,
    x_max: float,
    crawl: float = 1.0,
) -> list[str]:
    """Heuristic intersection / signal detectors for points in a spatial box."""
    notes: list[str] = []
    in_box = (x >= x_min) & (x <= x_max)
    if in_box.sum() < 50:
        notes.append("too_few_points")
        return notes

    xb = x[in_box]
    sb = speed[in_box]
    tidb = track_ids[in_box]
    crawl_frac = float(np.mean(sb < crawl))
    if crawl_frac > 0.12:
        notes.append(f"high_crawl_frac={crawl_frac:.2f}")

    # Stop-bar: crawl points concentrated in a narrow x band
    crawl_mask = sb < crawl
    if crawl_mask.sum() > 20:
        xc = xb[crawl_mask]
        bins = np.arange(x_min, x_max + 1e-6, 6.0)
        if len(bins) >= 2:
            hist, edges = np.histogram(xc, bins=bins)
            peak = float(hist.max()) / max(1.0, float(hist.sum()))
            if peak > 0.28 and hist.max() > 25:
                notes.append(f"stop_bar_peak={peak:.2f}")
            # multiple local stop piles (several junctions)
            tall = int(np.sum(hist >= max(20, 0.15 * hist.sum())))
            if tall >= 2:
                notes.append(f"multi_stop_piles={tall}")

    # Per-track long dwell: vehicle spends >=8s crawling inside segment
    dwell_tracks = 0
    for tid in np.unique(tidb):
        m = tidb == tid
        # assume ~0.04s sample; count crawl samples
        n_crawl = int(np.sum(sb[m] < crawl))
        if n_crawl * 0.04 >= 8.0:
            dwell_tracks += 1
    if dwell_tracks >= 3:
        notes.append(f"dwell_tracks={dwell_tracks}")

    # Crossing flow / fat corridor
    y_span = float(np.percentile(y[in_box], 95) - np.percentile(y[in_box], 5))
    x_span = x_max - x_min
    if y_span > 25.0 and y_span > 0.35 * x_span:
        notes.append(f"wide_lateral_span={y_span:.1f}m")

    return notes


def select_midblock_corridor(
    tracks: list[Track],
    target_len: float = 120.0,
    y_half_width: float = 4.65,
    min_tracks: int = 15,
    window_duration: float = 180.0,
) -> tuple[Corridor, dict]:
    """
    Pick a straight-ish midblock corridor without strong signal/intersection cues.

    Searches top heading clusters, multiple lengths, and time windows that
    minimize crawl (not just maximize traffic count). Requires a clean window.
    """
    if not tracks:
        raise ValueError("no tracks")

    all_lat = np.concatenate([tr.lat for tr in tracks])
    all_lon = np.concatenate([tr.lon for tr in tracks])
    lat0 = float(np.median(all_lat))
    lon0 = float(np.median(all_lon))

    prepared = []
    headings = []
    for tr in tracks:
        east, north = _latlon_to_xy(tr.lat, tr.lon, lat0, lon0)
        h, r2 = _track_heading(east, north)
        if r2 < 0.85:
            continue
        de = np.diff(east)
        dn = np.diff(north)
        step = np.hypot(de, dn)
        ok = step > 0.3
        if ok.sum() < 5:
            continue
        bearings = np.arctan2(dn[ok], de[ok])
        b0 = bearings[0]
        spread = float(np.mean([_wrap_angle_diff(b, b0) for b in bearings]))
        if spread > 0.35:
            continue
        prepared.append((tr, east, north, h, r2))
        headings.append(h)

    if len(prepared) < min_tracks:
        raise RuntimeError(f"too few straight tracks: {len(prepared)}")

    headings_arr = np.asarray(headings)
    directed = headings_arr % (2 * np.pi)
    hist, edges = np.histogram(directed, bins=36, range=(0, 2 * np.pi))
    # try top heading bins
    top_bins = np.argsort(hist)[::-1][:4]

    lengths = sorted({80.0, 100.0, float(target_len), 60.0}, reverse=True)
    win_list = sorted({float(window_duration), 120.0, 90.0, 60.0}, reverse=True)

    candidates: list[_Candidate] = []
    n_aligned_max = 0

    for b in top_bins:
        if hist[b] < min_tracks:
            continue
        h0 = float(0.5 * (edges[b] + edges[b + 1]))

        aligned = []
        for tr, east, north, h, r2 in prepared:
            if _wrap_angle_diff(h, h0) < np.deg2rad(20):
                aligned.append((tr, east, north, h, r2))
        n_aligned_max = max(n_aligned_max, len(aligned))
        if len(aligned) < min_tracks:
            continue

        xs, ys, ss, ts, kids, tids = [], [], [], [], [], []
        for tr, east, north, h, r2 in aligned:
            x, y = _project(east, north, h0)
            xs.append(x)
            ys.append(y)
            ss.append(tr.speed)
            ts.append(tr.t)
            kids.extend([tr.kind] * len(x))
            tids.append(np.full(len(x), tr.track_id))

        X = np.concatenate(xs)
        Y = np.concatenate(ys)
        S = np.concatenate(ss)
        T = np.concatenate(ts)
        TID = np.concatenate(tids)
        kinds = np.asarray(kids)

        x_lo, x_hi = np.percentile(X, [5, 95])
        usable = x_hi - x_lo
        if usable < 50:
            continue
        trim = min(25.0, 0.18 * usable)
        x_lo += trim
        x_hi -= trim

        track_kind = {tr.track_id: tr.kind for tr, *_ in aligned}

        for road_len in lengths:
            if x_hi - x_lo < road_len:
                continue
            starts = np.arange(x_lo, x_hi - road_len + 1e-6, 10.0)
            if len(starts) == 0:
                continue

            for x0 in starts:
                x1 = x0 + road_len
                band = (X >= x0) & (X <= x1)
                if band.sum() < 120:
                    continue
                y_med = float(np.median(Y[band]))
                lat_ok = band & (np.abs(Y - y_med) <= y_half_width)
                if lat_ok.sum() < 120:
                    continue

                tt = T[lat_ok]
                ss_lat = S[lat_ok]

                for win in win_list:
                    t_starts = np.arange(
                        float(tt.min()),
                        max(float(tt.min()) + 1e-6, float(tt.max()) - win),
                        max(5.0, win / 8),
                    )
                    if len(t_starts) == 0:
                        t_starts = np.array([float(tt.min())])

                    # pick time window with lowest crawl among those with enough points
                    best_local = None
                    for t0 in t_starts:
                        t1 = t0 + win
                        tw = (tt >= t0) & (tt <= t1)
                        if tw.sum() < 100:
                            continue
                        crawl = float(np.mean(ss_lat[tw] < 1.0))
                        n_pts = int(tw.sum())
                        # composite: low crawl, enough data
                        local_score = -100.0 * crawl + 0.001 * n_pts
                        if best_local is None or local_score > best_local[0]:
                            best_local = (local_score, float(t0), float(t1), crawl)

                    if best_local is None:
                        continue
                    _, t0, t1, _ = best_local
                    mask = lat_ok & (T >= t0) & (T <= t1)
                    if mask.sum() < 100:
                        continue

                    uids = np.unique(TID[mask])
                    n_tr = len(uids)
                    if n_tr < min_tracks:
                        continue

                    n_bike = sum(1 for u in uids if track_kind.get(int(u)) == "bike")
                    n_car = sum(1 for u in uids if track_kind.get(int(u)) == "car")
                    frac_bike = n_bike / max(1, n_bike + n_car)
                    mean_speed = float(np.mean(S[mask]))
                    slow_frac = float(np.mean(S[mask] < 2.0))
                    fast_frac = float(np.mean(S[mask] > 12.0))

                    sample_t = np.linspace(t0, t1, 30)
                    dens = []
                    for ts_ in sample_t:
                        near = mask & (np.abs(T - ts_) <= 0.12)
                        dens.append(len(np.unique(TID[near])) / road_len)
                    mean_density = float(np.mean(dens)) if dens else 0.0

                    rejects = _window_rejects(
                        X[mask],
                        Y[mask] - y_med,
                        S[mask],
                        list(kinds[mask]),
                        TID[mask],
                        x0,
                        x1,
                    )
                    if mean_speed < 6.0:
                        rejects.append(f"low_mean_speed={mean_speed:.2f}")
                    if slow_frac > 0.05:
                        rejects.append(f"slow_frac={slow_frac:.2f}")
                    if slow_frac > 0.04 and fast_frac > 0.25:
                        rejects.append(f"stop_go_bimodal slow={slow_frac:.2f}")

                    score = (
                        n_tr
                        + 0.4 * mean_speed
                        - 25.0 * len(rejects)
                        - 80.0 * slow_frac
                        + (5.0 if win >= 120 else 0.0)
                    )
                    if 0.004 <= mean_density <= 0.07:
                        score += 8.0

                    candidates.append(
                        _Candidate(
                            heading=h0,
                            x_min=float(x0),
                            x_max=float(x1),
                            y_center=y_med,
                            y_half=y_half_width,
                            t_min=t0,
                            t_max=t1,
                            score=score,
                            n_tracks=n_tr,
                            frac_bike=frac_bike,
                            mean_speed=mean_speed,
                            mean_density=mean_density,
                            reject=rejects,
                        )
                    )

    if not candidates:
        raise RuntimeError("no corridor candidates")

    clean = [c for c in candidates if not c.reject]
    debug = {
        "n_tracks_loaded": len(tracks),
        "n_straight": len(prepared),
        "n_aligned_max": n_aligned_max,
        "n_candidates": len(candidates),
        "n_clean": len(clean),
    }

    if not clean:
        # do not silently accept signalized cuts
        worst = max(candidates, key=lambda c: c.score)
        raise RuntimeError(
            "no clean midblock window (no intersection/signal cues). "
            f"best rejected score={worst.score:.1f} notes={worst.reject} "
            f"searched={len(candidates)} candidates"
        )

    best = max(clean, key=lambda c: c.score)
    debug["dominant_heading_deg"] = float(np.rad2deg(best.heading))
    debug["best_score"] = best.score
    debug["window_s"] = best.t_max - best.t_min

    corridor = Corridor(
        origin_lat=lat0,
        origin_lon=lon0,
        heading_rad=best.heading,
        x_min=best.x_min,
        x_max=best.x_max,
        y_center=best.y_center,
        y_half_width=best.y_half,
        t_min=best.t_min,
        t_max=best.t_max,
        road_len=best.x_max - best.x_min,
        n_tracks=best.n_tracks,
        frac_bike=best.frac_bike,
        mean_speed=best.mean_speed,
        mean_density=best.mean_density,
        reject_notes=[],
    )
    return corridor, debug



def extract_corridor_points(
    tracks: list[Track],
    corridor: Corridor,
    min_r2: float = 0.85,
    max_dwell_s: float = 3.0,
    crawl: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Points inside the corridor window, projected to local (x,y).

    Drops misaligned / turning tracks and tracks that dwell (park/stop)
    so the sample matches the midblock free-flow selection criteria.
    """
    xs, ys, ss, accs, ts, kinds, tids = [], [], [], [], [], [], []
    for tr in tracks:
        east, north = _latlon_to_xy(tr.lat, tr.lon, corridor.origin_lat, corridor.origin_lon)
        h, r2 = _track_heading(east, north)
        if r2 < min_r2:
            continue
        d = _wrap_angle_diff(h, corridor.heading_rad)
        if d > np.deg2rad(25):
            continue

        x, y = _project(east, north, corridor.heading_rad)
        y_off = y - corridor.y_center
        in_box = (
            (x >= corridor.x_min)
            & (x <= corridor.x_max)
            & (np.abs(y_off) <= corridor.y_half_width)
            & (tr.t >= corridor.t_min)
            & (tr.t <= corridor.t_max)
        )
        if in_box.sum() < 5:
            continue
        # drop parked / signal-stopped vehicles in this window
        n_crawl = int(np.sum(tr.speed[in_box] < crawl))
        if n_crawl * 0.04 >= max_dwell_s:
            continue

        xs.append(x[in_box] - corridor.x_min)
        ys.append(y_off[in_box])
        ss.append(tr.speed[in_box])
        accs.append(tr.lon_acc[in_box])
        ts.append(tr.t[in_box] - corridor.t_min)
        kinds.extend([tr.kind] * int(in_box.sum()))
        tids.append(np.full(int(in_box.sum()), tr.track_id, dtype=np.int64))

    if not xs:
        raise RuntimeError("no points extracted in corridor")

    out = {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "speed": np.concatenate(ss),
        "lon_acc": np.concatenate(accs),
        "t": np.concatenate(ts),
        "kind": np.asarray(kinds),
        "track_id": np.concatenate(tids),
    }
    # Orient +x along travel (median dx/dt > 0)
    road_len = corridor.x_max - corridor.x_min
    signed_v = []
    for tid in np.unique(out["track_id"]):
        m = out["track_id"] == tid
        order = np.argsort(out["t"][m])
        xx = out["x"][m][order]
        tt = out["t"][m][order]
        if len(xx) < 2:
            continue
        signed_v.append((xx[-1] - xx[0]) / max(tt[-1] - tt[0], 1e-3))
    if signed_v and float(np.median(signed_v)) < 0:
        out["x"] = road_len - out["x"]
    return out
