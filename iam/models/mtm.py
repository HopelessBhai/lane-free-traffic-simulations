"""Mixed Traffic Model (MTM) — 2D extension of longitudinal CF models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Tuple

from iam.models.acc import ACC
from iam.models.idm import IDM

LongModel = IDM | ACC


@dataclass
class MTM:
    """Fully two-dimensional mixed traffic dynamics built on a longitudinal model."""

    long_model: LongModel
    s0y: float = 0.20
    s0y_lat: float = 0.30
    s0y_b: float = 0.20
    s0y_lat_b: float = 0.20
    sens_lat: float = 1.0
    tau_lat_ovm: float = 1.0
    long_par_reduct_factor: float = 0.1
    acc_lat_b_max: float = 20.0
    acc_lat_b_ref: float = 4.0
    acc_long_b_ref: float = 0.5
    antic_factor_b: float = 2.0
    v0max: float = 25.0
    nj: int = 8

    @property
    def acc_lat_int_max(self) -> float:
        return 4.0 * self.long_model.b

    def copy(self) -> MTM:
        return MTM(
            long_model=self.long_model.copy(),
            s0y=self.s0y,
            s0y_lat=self.s0y_lat,
            s0y_b=self.s0y_b,
            s0y_lat_b=self.s0y_lat_b,
            sens_lat=self.sens_lat,
            tau_lat_ovm=self.tau_lat_ovm,
            long_par_reduct_factor=self.long_par_reduct_factor,
            acc_lat_b_max=self.acc_lat_b_max,
            acc_lat_b_ref=self.acc_lat_b_ref,
            acc_long_b_ref=self.acc_long_b_ref,
            antic_factor_b=self.antic_factor_b,
            v0max=self.v0max,
            nj=self.nj,
        )

    def calc_acc_long_int(
        self,
        dx: float,
        dy: float,
        vx: float,
        vxl: float,
        axl: float,
        ll: float,
        wavg: float,
    ) -> float:
        sx = max(0.0, dx - ll)
        sy = abs(dy) - wavg
        acc_cf_int = self.long_model.calc_acc_int(sx, vx, vxl, axl)
        alpha = min(math.exp(-sy / self.s0y), 1.0)
        if dx < ll and sy > 0:
            alpha *= self.long_par_reduct_factor
        return alpha * acc_cf_int

    def calc_acc_long_leader_select(
        self,
        dx: float,
        dy: float,
        vx: float,
        vxl: float,
        axl: float,
        ll: float,
        wavg: float,
    ) -> float:
        sx = max(0.0, dx - ll)
        sy = abs(dy) - wavg
        acc_cf_int = self.long_model.calc_acc_int(sx, vx, vxl, axl)
        s0y_larger = max(self.s0y, self.s0y_lat)
        alpha = min(math.exp(-sy / s0y_larger), 1.0)
        return alpha * acc_cf_int

    def calc_acc_lat_free(self, vy: float) -> float:
        return -vy / self.tau_lat_ovm

    def calc_acc_lat_int(
        self,
        x: float,
        xl: float,
        y: float,
        yl: float,
        vx: float,
        vxl: float,
        vy: float,
        vyl: float,
        axl: float,
        lveh: float,
        ll: float,
        wveh: float,
        wl: float,
        wroad: float,
        is_pushing: bool = False,
    ) -> float:
        dx = xl - x
        sx = max(0.0, dx - ll)
        acc_cf_int = self.long_model.calc_acc_int(sx, vx, vxl, axl)

        dy = yl - y
        sign_dy = -1.0 if dy < 0 else 1.0
        wavg = 0.5 * (wveh + wl)
        overlap = abs(dy) < wavg

        if overlap:
            alpha = -sign_dy * abs(dy) / wavg
        else:
            alpha = -sign_dy * math.exp(-(abs(dy) - wavg) / self.s0y_lat)

        if overlap:
            sylb_right = 0.5 * wroad - yl - 0.5 * wl
            sylb_left = wroad - sylb_right - wl
            too_narrow_right = sylb_right < wveh + self.s0y_lat_b
            too_narrow_left = sylb_left < wveh + self.s0y_lat_b
            if not (too_narrow_right and too_narrow_left):
                if too_narrow_right and y > yl:
                    alpha = -1.0
                if too_narrow_left and y < yl:
                    alpha = 1.0

        v0_lat_int = -self.sens_lat * alpha * acc_cf_int
        mult_dv_factor = 0.0 if (is_pushing and (yl - y) * (vyl - vy) > 0) else 1.0
        acc_lat_int = v0_lat_int / self.tau_lat_ovm * mult_dv_factor
        return max(
            -self.acc_lat_int_max,
            min(self.acc_lat_int_max, acc_lat_int),
        )

    def _alpha_long_b(self, sy: float) -> float:
        return math.exp(-sy / self.s0y_b) if sy > 0 else 1.0

    def _alpha_lat_b(self, sy: float) -> float:
        return math.exp(-sy / self.s0y_lat_b) if sy > 0 else 1.0 - sy / self.s0y_lat_b

    def calc_acc_b(
        self,
        width_left: Callable[[float], float],
        width_right: Callable[[float], float],
        x: float,
        y: float,
        vx: float,
        vy: float,
        wveh: float,
    ) -> Tuple[float, float]:
        tantic = self.antic_factor_b * self.long_model.T
        dt_antic = 0.0

        alpha_long_left_max = 0.0
        alpha_long_right_max = 0.0
        alpha_lat_left_max = 0.0
        alpha_lat_right_max = 0.0

        for j in range(self.nj):
            ttc = j * dt_antic
            weight = math.exp(-ttc / tantic) if tantic > 0 else 1.0
            sy_left = width_left(x + vx * ttc) + y - 0.5 * wveh
            sy_right = width_right(x + vx * ttc) - y - 0.5 * wveh

            alpha_long_left = self._alpha_long_b(sy_left) * weight
            alpha_long_right = self._alpha_long_b(sy_right) * weight
            alpha_lat_left = self._alpha_lat_b(sy_left) * weight
            alpha_lat_right = self._alpha_lat_b(sy_right) * weight

            alpha_long_left_max = max(alpha_long_left, alpha_long_left_max)
            alpha_long_right_max = max(alpha_long_right, alpha_long_right_max)
            alpha_lat_left_max = max(alpha_lat_left, alpha_lat_left_max)
            alpha_lat_right_max = max(alpha_lat_right, alpha_lat_right_max)

        acc_long_b = self.acc_long_b_ref * (
            -alpha_long_left_max - alpha_long_right_max
        )
        acc_lat_b = self.acc_lat_b_ref * (
            +alpha_lat_left_max - alpha_lat_right_max
        )

        acc_long_b *= vx / self.v0max
        acc_lat_b *= 0.2 + 0.8 * vx / self.v0max
        acc_lat_b = max(-self.acc_lat_b_max, min(self.acc_lat_b_max, acc_lat_b))
        return acc_long_b, acc_lat_b
