"""Road segment: NumPy vectorized force aggregation and integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from iam.core.config import SimulationConfig
from iam.core.fleet import TYPE_BIKE, TYPE_CAR, TYPE_OBSTACLE, TYPE_TRUCK, VehicleFleet
from iam.core.vehicle import Vehicle
from iam.models.numpy_forces import (
    acc_boundary_fixed_width,
    acc_free,
    acc_int,
    acc_lat_int as lat_int_force,
    acc_long_int as long_int_force,
    acc_long_leader_select as long_leader_select,
)


@dataclass
class Road:
    """One straight road link with fixed width and IAM dynamics."""

    road_len: float
    road_width: float
    config: SimulationConfig
    is_ring: bool = False
    fleet: VehicleFleet = field(default_factory=VehicleFleet.empty)
    in_veh_buffer: float = 0.0
    in_veh_count: int = 0
    time: float = 0.0
    itime: int = 0
    use_traffic_light: bool = False
    u_light: float = 200.0
    traffic_light_strength: float = 1.0
    green_after: float = 1e9
    half_width: float = field(init=False)

    def __post_init__(self) -> None:
        self.half_width = self.road_width / 2.0
        b_measure = 4.0
        t_measure = 1.0
        l_measure = 10.0
        v0max = self.config.v0max
        self.dumax_lag = l_measure + 0.5 * (
            v0max * t_measure + 0.5 * v0max * v0max / b_measure
        )
        self.dumax_lead = l_measure + 1.0 * (
            v0max * t_measure + 0.5 * v0max * v0max / b_measure
        )
        if self.fleet.n == 0:
            self.fleet = VehicleFleet.empty()

    @property
    def vehicles(self) -> List[Vehicle]:
        return [Vehicle(self.fleet, i) for i in range(self.fleet.n)]

    def sort_vehicles(self) -> None:
        self.fleet.sort_by_u()

    def _veh_type_from_fractions(self, frac_truck: float, frac_bike: float) -> int:
        rnd = self.fleet.rng.random()
        if rnd < frac_truck:
            return TYPE_TRUCK
        if rnd < frac_truck + frac_bike:
            return TYPE_BIKE
        return TYPE_CAR

    def initialize_uniform(
        self,
        dens_init: float,
        speed_init: float,
        frac_truck: float = 0.0,
        frac_bike: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self.fleet.rng = np.random.default_rng(seed)
        nveh = int(self.road_len * dens_init)
        if nveh == 0:
            self.fleet = VehicleFleet.empty(self.fleet.rng)
            return

        u = np.array([(nveh - 1 - i) * self.road_len / nveh for i in range(nveh)])
        v = np.array([(i % 3 - 1) * 0.1 * self.road_width for i in range(nveh)])
        speed = np.full(nveh, speed_init)
        speed_lat = np.zeros(nveh)
        type_id = np.array(
            [self._veh_type_from_fractions(frac_truck, frac_bike) for _ in range(nveh)],
            dtype=np.int8,
        )

        length = np.empty(nveh)
        width = np.empty(nveh)
        v0 = np.empty(nveh)
        T = np.empty(nveh)
        s0 = np.empty(nveh)
        a = np.empty(nveh)
        b = np.empty(nveh)
        speedlimit = np.empty(nveh)
        for i, tid in enumerate(type_id):
            parts = VehicleFleet.build_vehicle_arrays(int(tid), self.config)
            length[i] = parts["length"][0]
            width[i] = parts["width"][0]
            v0[i] = parts["v0"][0]
            T[i] = parts["T"][0]
            s0[i] = parts["s0"][0]
            a[i] = parts["a"][0]
            b[i] = parts["b"][0]
            speedlimit[i] = parts["speedlimit"][0]

        self.fleet = VehicleFleet.from_arrays(
            u, v, speed, speed_lat, length, width, type_id,
            v0, T, s0, a, b, speedlimit, rng=self.fleet.rng,
        )
        self.sort_vehicles()

    def _neighbor_range(self, i: int) -> Tuple[int, int]:
        u_i = self.fleet.u[i]
        imin = i
        while imin > 0 and self.fleet.u[imin] - u_i <= self.dumax_lead:
            imin -= 1
        if i > 0 and self.fleet.u[imin] - u_i > self.dumax_lead:
            imin += 1

        imax = i
        n = self.fleet.n
        while imax < n - 1 and u_i - self.fleet.u[imax] <= self.dumax_lag:
            imax += 1
        if i < n - 1 and u_i - self.fleet.u[imax] > self.dumax_lag:
            imax -= 1
        return imin, imax

    def calc_accelerations(self) -> None:
        f = self.fleet
        cfg = self.config
        n = f.n
        if n == 0:
            return

        active = f.is_active()

        acc_long_free = acc_free(f.speed, f.v0, f.a, f.speedlimit)
        acc_lat_free = -f.speed_lat / cfg.tau_lat_ovm

        acc_long_b, acc_lat_b = acc_boundary_fixed_width(
            f.v,
            f.speed,
            f.width,
            self.half_width,
            cfg.s0y_b,
            cfg.s0y_lat_b,
            cfg.glob_acc_long_b_ref,
            cfg.glob_acc_lat_b_ref,
            cfg.glob_acc_lat_b_max,
            cfg.v0max,
        )

        acc_long_base = np.where(active, acc_long_free + acc_long_b, 0.0)
        acc_lat_base = np.where(active, acc_lat_free + acc_lat_b, 0.0)

        # Custom stop-line force: assemble before publishing each vehicle's total
        # so downstream CAH sees its completed acceleration, including this force.
        approaching = active & (f.u < self.u_light)
        a_light = None
        if self.use_traffic_light and self.time < self.green_after:
            s_light = np.maximum(0.0, self.u_light - f.u)
            s_eff = np.where(
                (f.type_id == TYPE_BIKE) & (s_light > 10.0), s_light + 10.0, s_light
            )
            zeros = np.zeros(n)
            a_light = self.traffic_light_strength * acc_int(
                s_eff, f.speed, zeros, zeros,
                f.s0, f.T, f.a, f.b, f.v0, f.speedlimit,
            )

        if cfg.floor_field:
            v_phase0 = 0.5 * cfg.road_width_ref - 0.5 * cfg.w_lane
            phase = 2.0 * np.pi * (f.v - v_phase0) / cfg.w_lane
            is_car_truck = (f.type_id == TYPE_CAR) | (f.type_id == TYPE_TRUCK)
            is_bike = f.type_id == TYPE_BIKE
            acc_floor = np.zeros(n)
            acc_floor[is_car_truck] = -cfg.acc_floor_max * np.sin(phase[is_car_truck])
            acc_floor[is_bike] = cfg.acc_floor_max * np.sin(phase[is_bike])
            acc_floor *= 2.0 * (1.0 - 2.0 * np.abs(f.v / cfg.road_width_ref))
            acc_lat_base += np.where(active, acc_floor, 0.0)
            if cfg.bikes_no_left_space:
                dy_left = self.half_width - 0.5 * f.width + f.v
                tweak = 42.0 * np.exp(-dy_left / 0.4)
                acc_lat_base += np.where(is_bike & active, tweak, 0.0)

        acc_bias = np.full(n, cfg.acc_bias_right_others)
        acc_bias[f.type_id == TYPE_TRUCK] = cfg.acc_bias_right_truck
        acc_bias[f.type_id == TYPE_BIKE] = cfg.acc_bias_right_bike
        acc_lat_base += np.where(active, acc_bias, 0.0)

        # Keep stored totals until each front-to-back vehicle is processed.
        # Leaders expose this pass's total; ego exposes its previous total while
        # the follower's response is evaluated. Do not prefill f.acc_long.
        for i in range(n):
            if not active[i]:
                continue

            imin, imax = self._neighbor_range(i)
            neighbors = np.arange(imin, imax + 1)
            neighbors = neighbors[neighbors != i]

            dx = f.u[neighbors] - f.u[i]
            dy = f.v[neighbors] - f.v[i]
            wavg = 0.5 * (f.width[i] + f.width[neighbors])

            acc_sel = long_leader_select(
                dx, dy, np.full(neighbors.size, f.speed[i]),
                f.speed[neighbors], f.acc_long[neighbors], f.length[neighbors],
                wavg, np.full(neighbors.size, f.s0[i]), np.full(neighbors.size, f.T[i]),
                np.full(neighbors.size, f.a[i]), np.full(neighbors.size, f.b[i]),
                np.full(neighbors.size, f.v0[i]), np.full(neighbors.size, f.speedlimit[i]),
                cfg.s0y, cfg.s0y_lat,
            )
            is_leader = (neighbors < i) & (acc_sel < -cfg.b_int_crit)
            leaders = neighbors[is_leader]

            dx_j_to_i = f.u[i] - f.u[neighbors]
            dy_j_to_i = f.v[i] - f.v[neighbors]
            acc_follow_sel = long_leader_select(
                dx_j_to_i, dy_j_to_i, f.speed[neighbors],
                np.full(neighbors.size, f.speed[i]),
                np.full(neighbors.size, f.acc_long[i]),
                np.full(neighbors.size, f.length[i]),
                wavg, f.s0[neighbors], f.T[neighbors], f.a[neighbors], f.b[neighbors],
                f.v0[neighbors], f.speedlimit[neighbors],
                cfg.s0y, cfg.s0y_lat,
            )
            gap = f.u[i] - f.length[i] - f.u[neighbors]
            is_follower = (
                (neighbors > i) & (f.type_id[neighbors] != TYPE_OBSTACLE)
                & (acc_follow_sel < -cfg.b_int_crit) & (gap < cfg.smax_follow)
            )
            followers = neighbors[is_follower]

            long_int_sum = 0.0
            if leaders.size > 0:
                acc_leaders = long_int_force(
                    f.u[leaders] - f.u[i],
                    f.v[leaders] - f.v[i],
                    np.full(leaders.size, f.speed[i]),
                    f.speed[leaders], f.acc_long[leaders], f.length[leaders],
                    0.5 * (f.width[i] + f.width[leaders]),
                    np.full(leaders.size, f.s0[i]), np.full(leaders.size, f.T[i]),
                    np.full(leaders.size, f.a[i]), np.full(leaders.size, f.b[i]),
                    np.full(leaders.size, f.v0[i]), np.full(leaders.size, f.speedlimit[i]),
                    cfg.s0y, cfg.long_par_reduct_factor,
                )
                if cfg.use_several_leaders:
                    long_int_sum = float(np.sum(acc_leaders))
                else:
                    idx = int(np.argmin(acc_leaders))
                    long_int_sum = float(acc_leaders[idx])
                    f.leader_idx[i] = int(leaders[idx])

            if followers.size > 0:
                nf = followers.size
                push_vals = -cfg.push_long * long_int_force(
                    f.u[i] - f.u[followers],
                    f.v[i] - f.v[followers],
                    f.speed[followers],
                    np.full(nf, f.speed[i]),
                    np.full(nf, f.acc_long[i]),
                    np.full(nf, f.length[i]),
                    0.5 * (f.width[i] + f.width[followers]),
                    f.s0[followers], f.T[followers], f.a[followers], f.b[followers],
                    f.v0[followers], f.speedlimit[followers],
                    cfg.s0y, cfg.long_par_reduct_factor,
                )
                long_int_sum += float(
                    np.sum(push_vals) if cfg.use_several_leaders else np.max(push_vals)
                )

            lat_int_sum = 0.0
            if leaders.size > 0:
                # A virtual red light spans its stopping line: suppress the
                # lateral tie-break within its width, as the reference wrapper does.
                is_light = (f.ids[leaders] >= 100) & (f.ids[leaders] < 150)
                lat_leaders = np.where(
                    is_light & (np.abs(f.v[i] - f.v[leaders]) < f.width[leaders]),
                    f.v[i], f.v[leaders],
                )
                lat_int_sum += float(
                    np.sum(
                        lat_int_force(
                            np.full(leaders.size, f.u[i]), f.u[leaders],
                            np.full(leaders.size, f.v[i]), lat_leaders,
                            np.full(leaders.size, f.speed[i]), f.speed[leaders],
                            np.full(leaders.size, f.speed_lat[i]), f.speed_lat[leaders],
                            f.acc_long[leaders],
                            np.full(leaders.size, f.length[i]), f.length[leaders],
                            np.full(leaders.size, f.width[i]), f.width[leaders],
                            cfg.road_width_ref,
                            np.full(leaders.size, f.s0[i]), np.full(leaders.size, f.T[i]),
                            np.full(leaders.size, f.a[i]), np.full(leaders.size, f.b[i]),
                            np.full(leaders.size, f.v0[i]), np.full(leaders.size, f.speedlimit[i]),
                            cfg.s0y_lat, cfg.s0y_lat_b, cfg.sens_lat, cfg.tau_lat_ovm,
                            False,
                        )
                    )
                )
            if followers.size > 0:
                non_obs = f.type_id[followers] != TYPE_OBSTACLE
                flw = followers[non_obs]
                if flw.size > 0:
                    nf = flw.size
                    lat_int_sum -= float(
                        np.sum(
                            cfg.push_lat
                            * lat_int_force(
                                f.u[flw], np.full(nf, f.u[i]), f.v[flw], np.full(nf, f.v[i]),
                                f.speed[flw], np.full(nf, f.speed[i]),
                                f.speed_lat[flw], np.full(nf, f.speed_lat[i]),
                                np.full(nf, f.acc_long[i]),
                                f.length[flw], np.full(nf, f.length[i]),
                                f.width[flw], np.full(nf, f.width[i]),
                                cfg.road_width_ref,
                                f.s0[flw], f.T[flw], f.a[flw], f.b[flw],
                                f.v0[flw], f.speedlimit[flw],
                                cfg.s0y_lat, cfg.s0y_lat_b, cfg.sens_lat, cfg.tau_lat_ovm,
                                True,
                            )
                        )
                    )

            if a_light is not None and approaching[i]:
                long_int_sum = min(long_int_sum, a_light[i])
            relspeed = f.speed[i] / f.v0[i]
            f.acc_long[i] = (
                acc_long_base[i] + long_int_sum
                + cfg.acc_noise_ampl_long * (f.rng.random() - 0.5) * relspeed
            )
            f.acc_lat[i] = (
                acc_lat_base[i] + lat_int_sum
                + cfg.acc_noise_ampl_lat * (f.rng.random() - 0.5) * relspeed
            )

    def update_speed_positions(self, dt: float) -> None:
        cfg = self.config
        f = self.fleet
        n = f.n
        if n == 0:
            return

        speed_old = f.speed.copy()
        speed_lat_old = f.speed_lat.copy()
        acc_long = f.acc_long.copy()

        f.speed = speed_old + acc_long * dt
        f.speed_lat = speed_lat_old + f.acc_lat * dt

        dvdu = f.speed_lat / np.maximum(f.speed, 1e-4)
        delta = dvdu - f.dvdu
        sign = np.sign(delta)
        sign[sign == 0] = 1.0
        exceed = np.abs(delta) > dt * cfg.dotdvdumax
        # Literal reference rule: retain the stored ratio for within-limit changes.
        f.dvdu = np.where(exceed, f.dvdu + sign * cfg.dotdvdumax * dt, f.dvdu)
        f.dvdu = np.clip(f.dvdu, -cfg.dvdumax, cfg.dvdumax)

        speed_lat_max = np.abs(f.dvdu * f.speed)
        for i in range(n):
            li = f.leader_idx[i]
            if 0 <= li < n:
                leader_id = f.ids[li]
                is_light = 100 <= leader_id < 150
                is_obstacle = f.type_id[li] == TYPE_OBSTACLE or 50 <= leader_id < 100
                if is_obstacle and not is_light:
                    speed_lat_max[i] = max(cfg.speed_lat_stuck, speed_lat_max[i])

        f.speed_lat = np.clip(f.speed_lat, -speed_lat_max, speed_lat_max)

        du = 0.5 * (speed_old + f.speed) * dt
        dv = 0.5 * (speed_lat_old + f.speed_lat) * dt
        reverse = f.speed < -1e-6
        f.speed = np.where(reverse, 0.0, f.speed)
        stopping = reverse & (acc_long != 0)
        du[stopping] = -0.5 * speed_old[stopping]**2 / acc_long[stopping]

        f.u += du
        f.v += dv
        if self.is_ring:
            f.u = np.where(f.u > self.road_len, f.u - self.road_len, f.u)

        self.sort_vehicles()

    def update_bc_down(self) -> None:
        if self.fleet.n > 0 and not self.is_ring and self.fleet.u[0] > self.road_len:
            self.fleet.pop_front()
            self.sort_vehicles()

    def update_bc_up(
        self,
        q_in: float,
        frac_truck: float,
        frac_bike: float,
        dt: float,
        n_lanes: int = 3,
    ) -> None:
        if self.is_ring:
            return
        self.in_veh_buffer += q_in * dt
        self.in_veh_buffer = min(5.0, self.in_veh_buffer)
        if self.in_veh_buffer < 1.0:
            return

        u_new = 0.0
        smin = 2
        if self.fleet.n < 2:
            success = True
            
        else:
            last = self.fleet.n - 1
            gap = self.fleet.u[last] - self.fleet.length[last] - u_new
            # Gap-only gate: do not bypass with speed (that caused start-line overlaps).
            success = gap > smin
        if not success:
            return

        v_new_rel = [-0.5 + (0.5 + k) / n_lanes for k in range(n_lanes)]
        veh_type = self._veh_type_from_fractions(frac_truck, frac_bike)
        index = self.in_veh_count % n_lanes
        if veh_type == TYPE_TRUCK and index < 0.5 * n_lanes - 1.01:
            index = (self.in_veh_count + (n_lanes + 1) // 2) % n_lanes

        v_new = self.road_width * v_new_rel[index]
        if self.fleet.n >= 2:
            speed_ref = 1.2 * self.fleet.speed[self.fleet.n - 1]
        else:
            speed_ref = 1000.0
        parts = VehicleFleet.build_vehicle_arrays(veh_type, self.config)
        speed_new = min(parts["v0"][0], max(speed_ref, 3.0))

        self.fleet.append(u_new, v_new, speed_new, 0.0, veh_type, self.config)
        self.in_veh_buffer -= 1.0
        self.in_veh_count += 1
        self.sort_vehicles()

    def step(
        self,
        dt: float,
        q_in: float = 0.0,
        frac_truck: float = 0.0,
        frac_bike: float = 0.0,
        n_lanes: int = 3,
    ) -> None:
        if dt > 0.5 * self.config.tau_lat_ovm:
            dt = 0.5 * self.config.tau_lat_ovm
        self.calc_accelerations()
        self.update_speed_positions(dt)
        self.update_bc_down()
        self.update_bc_up(q_in, frac_truck, frac_bike, dt, n_lanes)
        self.time += dt
        self.itime += 1
