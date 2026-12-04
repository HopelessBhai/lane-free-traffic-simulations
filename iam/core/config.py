"""Simulation configuration and per-vehicle-type parameters."""

from __future__ import annotations

from dataclasses import dataclass, field

from iam.models.acc import ACC
from iam.models.mtm import MTM

# Vehicle spacing defaults (minimum desired gap s0 [m])
CAR_S0 = 5
TRUCK_S0 = CAR_S0 * 2
BIKE_S0 = CAR_S0 / 2


@dataclass
class VehicleTypeParams:
    """Physical and model parameters for one vehicle class."""

    v0: float
    T: float
    s0: float
    a: float
    b: float
    length: float
    width: float


@dataclass
class SimulationConfig:
    """IAM parameters, with the project's spacing and edge-strength defaults."""

    # Lateral kinematic restrictions
    dvdumax: float = 0.3
    dotdvdumax: float = 0.3
    speed_lat_stuck: float = 1.2

    # MTM / IAM interaction
    long_par_reduct_factor: float = 0.1
    s0y: float = 0.20
    s0y_lat: float = 0.30
    sens_lat: float = 1.0
    tau_lat_ovm: float = 1.0
    push_long: float = 0.5
    push_lat: float = 0.5

    # Right-side bias accelerations [m/s^2]
    acc_bias_right_truck: float = 0.2
    acc_bias_right_bike: float = -0.1
    acc_bias_right_others: float = 0.0

    # Floor field (lane keeping)
    floor_field: bool = False
    acc_floor_max: float = 0.5
    w_lane: float = 3.5
    road_width_ref: float = 10.5
    bikes_no_left_space: bool = False

    # Boundary forces
    glob_antic_factor_b: float = 2.0
    glob_acc_lat_b_max: float = 20.0
    glob_acc_long_b_ref: float = 0.5
    glob_acc_lat_b_ref: float = 8.0
    s0y_b: float = 0.20
    s0y_lat_b: float = 0.20

    # Acceleration noise
    acc_noise_ampl_long: float = 1.0
    acc_noise_ampl_lat: float = 0.3

    # Neighbor / interaction selection
    b_int_crit: float = 0.1
    smax_follow: float = 2.0
    use_several_leaders: bool = False

    # Speed limits
    speedlimit_truck: float = 80.0 / 3.6

    # Project lane baseline (adapted from the lanes IAM scenario).
    car: VehicleTypeParams = field(
        default_factory=lambda: VehicleTypeParams(
            v0=11.0, T=1.5, s0=CAR_S0, a=2.0, b=2.0, length=4.5, width=2.0
        )
    )
    truck: VehicleTypeParams = field(
        default_factory=lambda: VehicleTypeParams(
            v0=9.0, T=1.8, s0=TRUCK_S0, a=1.2, b=1.0, length=9.0, width=2.3
        )
    )
    bike: VehicleTypeParams = field(
        default_factory=lambda: VehicleTypeParams(
            v0=13.0, T=0.8, s0=BIKE_S0, a=2.5, b=2.0, length=2.0, width=0.7
        )
    )

    @property
    def v0max(self) -> float:
        return max(self.car.v0, self.truck.v0, self.bike.v0)

    def create_mtm(self, params: VehicleTypeParams) -> MTM:
        long_model = ACC(params.v0, params.T, params.s0, params.a, params.b)
        return MTM(
            long_model=long_model,
            s0y=self.s0y,
            s0y_lat=self.s0y_lat,
            s0y_b=self.s0y_b,
            s0y_lat_b=self.s0y_lat_b,
            sens_lat=self.sens_lat,
            tau_lat_ovm=self.tau_lat_ovm,
            long_par_reduct_factor=self.long_par_reduct_factor,
            acc_lat_b_max=self.glob_acc_lat_b_max,
            acc_lat_b_ref=self.glob_acc_lat_b_ref,
            acc_long_b_ref=self.glob_acc_long_b_ref,
            antic_factor_b=self.glob_antic_factor_b,
            v0max=self.v0max,
        )

    @classmethod
    def lanes_iam(cls) -> SimulationConfig:
        """Project lane baseline, retaining its configured gaps, widths and push.

        This is an adapted scenario, not an exact browser-default preset.
        """
        cfg = cls(
            floor_field=True,
            acc_floor_max=0.9,
            w_lane=3.1,
            road_width_ref=9.3,
            bikes_no_left_space=True,
            glob_acc_long_b_ref=0.5,
        )
        return cfg

    @classmethod
    def main_demo(cls) -> SimulationConfig:
        """Main-demo parameters, retaining the project's lateral edge strength."""
        cfg = cls(
            car=VehicleTypeParams(
                v0=25.0, T=1.0, s0=2.0, a=2.0, b=2.0, length=5.0, width=2.0
            ),
            truck=VehicleTypeParams(
                v0=12.0, T=1.5, s0=2.0, a=1.0, b=2.0, length=10.0, width=2.5
            ),
            bike=VehicleTypeParams(
                v0=25.0, T=0.5, s0=1.5, a=3.0, b=2.0, length=2.0, width=0.7
            ),
            s0y_lat=0.4,
            s0y_b=0.15,
            acc_bias_right_truck=0.8,
            acc_bias_right_bike=0.0,
            push_long=0.0,
            road_width_ref=20.5,
            floor_field=False,
            glob_acc_long_b_ref=2.0,
        )
        return cfg

    @classmethod
    def bicycles_iam(cls) -> SimulationConfig:
        """Cyclist-demo parameters, retaining the project's lateral edge strength.

        The car-labelled class represents faster cyclists in this scenario.
        Road geometry and initial populations are configured separately.
        """
        cfg = cls(
            car=VehicleTypeParams(
                v0=6.0, T=0.5, s0=0.5, a=1.0, b=1.0, length=1.4, width=0.4
            ),
            truck=VehicleTypeParams(
                v0=12.0, T=1.5, s0=2.0, a=1.0, b=2.0, length=10.0, width=2.5
            ),
            bike=VehicleTypeParams(
                v0=5.0, T=0.5, s0=0.5, a=1.0, b=1.0, length=1.4, width=0.4
            ),
            s0y=0.10,
            s0y_lat=0.15,
            s0y_b=0.1,
            s0y_lat_b=0.1,
            long_par_reduct_factor=0.2,
            glob_acc_long_b_ref=0.2,
            floor_field=False,
            w_lane=0.7,
            road_width_ref=2.4,
            speed_lat_stuck=0.2,
            smax_follow=0.5,
            push_long=0.2,
            acc_bias_right_truck=0.8,
            acc_bias_right_bike=0.0,
        )
        return cfg
