"""Read-only view of a single vehicle inside a VehicleFleet."""

from __future__ import annotations

from dataclasses import dataclass

from iam.core.fleet import TYPE_NAMES, VehicleFleet


@dataclass
class Vehicle:
    """Lightweight index-based view into fleet state (API compatibility)."""

    fleet: VehicleFleet
    index: int

    @property
    def type(self) -> str:
        return TYPE_NAMES[int(self.fleet.type_id[self.index])]

    @property
    def len(self) -> float:
        return float(self.fleet.length[self.index])

    @property
    def length(self) -> float:
        return float(self.fleet.length[self.index])

    @property
    def width(self) -> float:
        return float(self.fleet.width[self.index])

    @property
    def u(self) -> float:
        return float(self.fleet.u[self.index])

    @property
    def v(self) -> float:
        return float(self.fleet.v[self.index])

    @property
    def speed(self) -> float:
        return float(self.fleet.speed[self.index])

    @property
    def speed_lat(self) -> float:
        return float(self.fleet.speed_lat[self.index])

    @property
    def acc_long(self) -> float:
        return float(self.fleet.acc_long[self.index])

    @property
    def acc_lat(self) -> float:
        return float(self.fleet.acc_lat[self.index])

    @property
    def id(self) -> int:
        return int(self.fleet.ids[self.index])

    @property
    def dvdu(self) -> float:
        return float(self.fleet.dvdu[self.index])

    @property
    def most_influencing_leader_index(self) -> int:
        return int(self.fleet.leader_idx[self.index])
