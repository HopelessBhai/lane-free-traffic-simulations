"""NumPy-backed vehicle fleet state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from iam.core.config import SimulationConfig, VehicleTypeParams

TYPE_CAR = 0
TYPE_TRUCK = 1
TYPE_BIKE = 2
TYPE_OBSTACLE = 3
TYPE_NAMES = ("car", "truck", "bike", "obstacle")


@dataclass
class VehicleFleet:
    """Columnar vehicle state for vectorized simulation."""

    u: np.ndarray
    v: np.ndarray
    speed: np.ndarray
    speed_lat: np.ndarray
    acc_long: np.ndarray
    acc_lat: np.ndarray
    length: np.ndarray
    width: np.ndarray
    dvdu: np.ndarray
    type_id: np.ndarray
    ids: np.ndarray
    v0: np.ndarray
    T: np.ndarray
    s0: np.ndarray
    a: np.ndarray
    b: np.ndarray
    speedlimit: np.ndarray
    leader_idx: np.ndarray
    rng: np.random.Generator = field(repr=False)
    _used_ids: set[int] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self._used_ids = set(map(int, self.ids))
        if len(self._used_ids) != len(self.ids):
            raise ValueError("Vehicle IDs must be unique within a fleet")

    @property
    def n(self) -> int:
        return len(self.u)

    @classmethod
    def empty(cls, rng: np.random.Generator | None = None) -> VehicleFleet:
        rng = rng or np.random.default_rng()
        return cls.from_arrays(
            u=np.empty(0),
            v=np.empty(0),
            speed=np.empty(0),
            speed_lat=np.empty(0),
            length=np.empty(0),
            width=np.empty(0),
            type_id=np.empty(0, dtype=np.int8),
            v0=np.empty(0),
            T=np.empty(0),
            s0=np.empty(0),
            a=np.empty(0),
            b=np.empty(0),
            speedlimit=np.empty(0),
            rng=rng,
        )

    @classmethod
    def from_arrays(
        cls,
        u: np.ndarray,
        v: np.ndarray,
        speed: np.ndarray,
        speed_lat: np.ndarray,
        length: np.ndarray,
        width: np.ndarray,
        type_id: np.ndarray,
        v0: np.ndarray,
        T: np.ndarray,
        s0: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        speedlimit: np.ndarray,
        ids: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> VehicleFleet:
        n = len(u)
        rng = rng or np.random.default_rng()
        if ids is None:
            ids = rng.integers(100000, 999999, size=n)
            used: set[int] = set()
            for i in range(n):
                while int(ids[i]) in used:
                    ids[i] = rng.integers(100000, 999999)
                used.add(int(ids[i]))
        speed_lat = np.asarray(speed_lat, dtype=np.float64)
        speed = np.asarray(speed, dtype=np.float64)
        is_obstacle = type_id == TYPE_OBSTACLE
        speed = np.where(is_obstacle, 0.0, speed)
        speed_lat = np.where(is_obstacle, 0.0, speed_lat)
        dvdu = speed_lat / np.maximum(speed, 1e-4)
        return cls(
            u=np.asarray(u, dtype=np.float64),
            v=np.asarray(v, dtype=np.float64),
            speed=speed,
            speed_lat=speed_lat,
            acc_long=np.zeros(n, dtype=np.float64),
            acc_lat=np.zeros(n, dtype=np.float64),
            length=np.asarray(length, dtype=np.float64),
            width=np.asarray(width, dtype=np.float64),
            dvdu=dvdu,
            type_id=np.asarray(type_id, dtype=np.int8),
            ids=np.asarray(ids, dtype=np.int64),
            v0=np.asarray(v0, dtype=np.float64),
            T=np.asarray(T, dtype=np.float64),
            s0=np.asarray(s0, dtype=np.float64),
            a=np.asarray(a, dtype=np.float64),
            b=np.asarray(b, dtype=np.float64),
            speedlimit=np.asarray(speedlimit, dtype=np.float64),
            leader_idx=np.zeros(n, dtype=np.int32),
            rng=rng,
        )

    @staticmethod
    def type_params_array(config: SimulationConfig) -> list[VehicleTypeParams]:
        return [config.car, config.truck, config.bike, config.car]

    @classmethod
    def build_vehicle_arrays(
        cls,
        veh_type: int,
        config: SimulationConfig,
        count: int = 1,
    ) -> dict[str, np.ndarray]:
        params = [config.car, config.truck, config.bike][veh_type] if veh_type < 3 else config.car
        sl = config.speedlimit_truck if veh_type == TYPE_TRUCK else 1000.0
        return {
            "length": np.full(count, params.length),
            "width": np.full(count, params.width),
            "type_id": np.full(count, veh_type, dtype=np.int8),
            "v0": np.full(count, params.v0),
            "T": np.full(count, params.T),
            "s0": np.full(count, params.s0),
            "a": np.full(count, params.a),
            "b": np.full(count, params.b),
            "speedlimit": np.full(count, sl),
        }

    def sort_by_u(self) -> None:
        # Stable ties preserve the reference's leader/follower ordering.
        order = np.argsort(-self.u, kind="stable")
        for name in (
            "u", "v", "speed", "speed_lat", "acc_long", "acc_lat",
            "length", "width", "dvdu", "type_id", "ids",
            "v0", "T", "s0", "a", "b", "speedlimit", "leader_idx",
        ):
            arr = getattr(self, name)
            setattr(self, name, arr[order])

    def append(
        self,
        u: float,
        v: float,
        speed: float,
        speed_lat: float,
        veh_type: int,
        config: SimulationConfig,
    ) -> None:
        parts = self.build_vehicle_arrays(veh_type, config)
        new_id = int(self.rng.integers(100000, 999999))
        # Never reuse an exited vehicle's ID: recordings join samples by ID.
        while new_id in self._used_ids:
            new_id = int(self.rng.integers(100000, 999999))
        self._used_ids.add(new_id)
        if veh_type == TYPE_OBSTACLE:
            speed = 0.0
            speed_lat = 0.0
        self.u = np.append(self.u, u)
        self.v = np.append(self.v, v)
        self.speed = np.append(self.speed, speed)
        self.speed_lat = np.append(self.speed_lat, speed_lat)
        self.acc_long = np.append(self.acc_long, 0.0)
        self.acc_lat = np.append(self.acc_lat, 0.0)
        self.length = np.append(self.length, parts["length"][0])
        self.width = np.append(self.width, parts["width"][0])
        self.dvdu = np.append(self.dvdu, speed_lat / max(speed, 1e-4))
        self.type_id = np.append(self.type_id, veh_type)
        self.ids = np.append(self.ids, new_id)
        self.v0 = np.append(self.v0, parts["v0"][0])
        self.T = np.append(self.T, parts["T"][0])
        self.s0 = np.append(self.s0, parts["s0"][0])
        self.a = np.append(self.a, parts["a"][0])
        self.b = np.append(self.b, parts["b"][0])
        self.speedlimit = np.append(self.speedlimit, parts["speedlimit"][0])
        self.leader_idx = np.append(self.leader_idx, 0)

    def pop_front(self) -> None:
        if self.n == 0:
            return
        for name in (
            "u", "v", "speed", "speed_lat", "acc_long", "acc_lat",
            "length", "width", "dvdu", "type_id", "ids",
            "v0", "T", "s0", "a", "b", "speedlimit", "leader_idx",
        ):
            arr = getattr(self, name)
            setattr(self, name, arr[1:])

    def is_active(self) -> np.ndarray:
        return self.type_id != TYPE_OBSTACLE
