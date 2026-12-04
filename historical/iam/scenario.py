"""Default IAM scenario parameters and road setup."""

from __future__ import annotations

from dataclasses import dataclass

from iam.core.config import SimulationConfig
from iam.core.road import Road


@dataclass
class SimParams:
    road_len: float = 100
    road_width: float = 9.3
    n_lanes: int = 3
    q_in: float = 5
    frac_truck: float = 0.0
    frac_bike: float = 0.60
    dens_init: float = 0.01
    speed_init: float = 8.0
    fps: int = 30
    dt: float = 1.0 / 30.0
    seed: int = 42
    floor_field: bool = False
    acc_floor_max: float = 0.9
    w_lane: float = 3.1
    bikes_no_left_space: bool = True
    push_long: float = 0.5
    push_lat: float = 0.5
    tau_lat_ovm: float = 1.0

    # Traffic light: red until green_after [s], then green (no stop force).
    # Opt-in via record.py --traffic-light (Road/Recording also default off).
    use_traffic_light: bool = False
    u_light: float = 200.0
    traffic_light_strength: float = 8.0
    green_after: float = 41


def build_road(params: SimParams) -> Road:
    cfg = SimulationConfig.lanes_iam()
    cfg.road_width_ref = params.road_width
    cfg.floor_field = params.floor_field
    cfg.acc_floor_max = params.acc_floor_max
    cfg.w_lane = params.w_lane
    cfg.bikes_no_left_space = params.bikes_no_left_space
    cfg.push_long = params.push_long
    cfg.push_lat = params.push_lat
    cfg.tau_lat_ovm = params.tau_lat_ovm

    road = Road(
        road_len=params.road_len,
        road_width=params.road_width,
        config=cfg,
        use_traffic_light=params.use_traffic_light,
        u_light=params.u_light,
        traffic_light_strength=params.traffic_light_strength,
        green_after=params.green_after,
    )
    road.initialize_uniform(
        params.dens_init,
        speed_init=params.speed_init,
        frac_truck=params.frac_truck,
        frac_bike=params.frac_bike,
        seed=params.seed,
    )
    return road
