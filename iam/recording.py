"""Trajectory recording: capture simulation state and save/load NPZ."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from iam.core.fleet import TYPE_OBSTACLE
from iam.core.road import Road
from iam.scenario import SimParams, build_road


@dataclass
class Recording:
    """Padded per-frame vehicle state for variable fleet size."""

    times: np.ndarray
    mask: np.ndarray
    ids: np.ndarray
    type_id: np.ndarray
    u: np.ndarray
    v: np.ndarray
    speed: np.ndarray
    speed_lat: np.ndarray
    length: np.ndarray
    width: np.ndarray
    road_len: float
    road_width: float
    w_lane: float
    fps: float
    use_traffic_light: bool = False
    u_light: float = 0.0
    green_after: float = 1e9

    @property
    def n_frames(self) -> int:
        return len(self.times)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.savez_compressed(
            path,
            times=self.times,
            mask=self.mask,
            ids=self.ids,
            type_id=self.type_id,
            u=self.u,
            v=self.v,
            speed=self.speed,
            speed_lat=self.speed_lat,
            length=self.length,
            width=self.width,
            road_len=np.float64(self.road_len),
            road_width=np.float64(self.road_width),
            w_lane=np.float64(self.w_lane),
            fps=np.float64(self.fps),
            use_traffic_light=np.bool_(self.use_traffic_light),
            u_light=np.float64(self.u_light),
            green_after=np.float64(self.green_after),
        )

    @classmethod
    def load(cls, path: str | Path) -> Recording:
        data = np.load(path)
        return cls(
            times=data["times"],
            mask=data["mask"],
            ids=data["ids"],
            type_id=data["type_id"],
            u=data["u"],
            v=data["v"],
            speed=data["speed"],
            speed_lat=data["speed_lat"],
            length=data["length"],
            width=data["width"],
            road_len=float(data["road_len"]),
            road_width=float(data["road_width"]),
            w_lane=float(data["w_lane"]),
            fps=float(data["fps"]),
            use_traffic_light=bool(data["use_traffic_light"])
            if "use_traffic_light" in data.files
            else False,
            u_light=float(data["u_light"]) if "u_light" in data.files else 0.0,
            green_after=float(data["green_after"]) if "green_after" in data.files else 1e9,
        )


def _snapshot_frame(road: Road) -> dict[str, np.ndarray]:
    f = road.fleet
    active = f.type_id != TYPE_OBSTACLE
    idx = np.where(active)[0]
    return {
        "ids": f.ids[idx].copy(),
        "type_id": f.type_id[idx].copy(),
        "u": f.u[idx].copy(),
        "v": f.v[idx].copy(),
        "speed": f.speed[idx].copy(),
        "speed_lat": f.speed_lat[idx].copy(),
        "length": f.length[idx].copy(),
        "width": f.width[idx].copy(),
    }


def _stack_frames(times: list[float], frames: list[dict[str, np.ndarray]]) -> Recording:
    n_frames = len(frames)
    n_max = max(len(fr["ids"]) for fr in frames) if frames else 0

    mask = np.zeros((n_frames, n_max), dtype=bool)
    ids = np.full((n_frames, n_max), -1, dtype=np.int64)
    type_id = np.zeros((n_frames, n_max), dtype=np.int8)
    u = np.zeros((n_frames, n_max), dtype=np.float64)
    v = np.zeros((n_frames, n_max), dtype=np.float64)
    speed = np.zeros((n_frames, n_max), dtype=np.float64)
    speed_lat = np.zeros((n_frames, n_max), dtype=np.float64)
    length = np.zeros((n_frames, n_max), dtype=np.float64)
    width = np.zeros((n_frames, n_max), dtype=np.float64)

    for i, fr in enumerate(frames):
        n = len(fr["ids"])
        if n == 0:
            continue
        mask[i, :n] = True
        ids[i, :n] = fr["ids"]
        type_id[i, :n] = fr["type_id"]
        u[i, :n] = fr["u"]
        v[i, :n] = fr["v"]
        speed[i, :n] = fr["speed"]
        speed_lat[i, :n] = fr["speed_lat"]
        length[i, :n] = fr["length"]
        width[i, :n] = fr["width"]

    return Recording(
        times=np.asarray(times, dtype=np.float64),
        mask=mask,
        ids=ids,
        type_id=type_id,
        u=u,
        v=v,
        speed=speed,
        speed_lat=speed_lat,
        length=length,
        width=width,
        road_len=0.0,
        road_width=0.0,
        w_lane=0.0,
        fps=0.0,
        use_traffic_light=False,
        u_light=0.0,
        green_after=1e9,
    )


def run_and_record(params: SimParams, duration: float) -> Recording:
    road = build_road(params)
    n_steps = max(1, int(round(duration * params.fps)))
    times: list[float] = []
    frames: list[dict[str, np.ndarray]] = []

    for _ in range(n_steps):
        frames.append(_snapshot_frame(road))
        times.append(road.time)
        road.step(
            params.dt,
            q_in=params.q_in,
            frac_truck=params.frac_truck,
            frac_bike=params.frac_bike,
            n_lanes=params.n_lanes,
        )

    rec = _stack_frames(times, frames)
    rec.road_len = params.road_len
    rec.road_width = params.road_width
    rec.w_lane = params.w_lane
    rec.fps = float(params.fps)
    rec.use_traffic_light = params.use_traffic_light
    rec.u_light = params.u_light
    rec.green_after = params.green_after
    return rec
