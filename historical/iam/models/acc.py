"""Adaptive Cruise Control (ACC) longitudinal car-following model."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _tanh(x: float) -> float:
    if x > 50:
        return 1.0
    if x < -50:
        return -1.0
    return math.tanh(x)


@dataclass
class ACC:
    """ACC blends IDM with the Constant Acceleration Heuristic (CAH)."""

    v0: float = 25.0
    T: float = 1.0
    s0: float = 2.0
    a: float = 2.0
    b: float = 2.0
    cool: float = 0.99
    speedlimit: float = 1000.0
    bmax: float = 9.0

    def copy(self) -> ACC:
        return ACC(
            v0=self.v0,
            T=self.T,
            s0=self.s0,
            a=self.a,
            b=self.b,
            cool=self.cool,
            speedlimit=self.speedlimit,
            bmax=self.bmax,
        )

    def calc_acc_free(self, v: float) -> float:
        v0eff = max(0.01, min(self.v0, self.speedlimit))
        if v < v0eff:
            return self.a * (1.0 - (v / v0eff) ** 4)
        return self.a * (1.0 - v / v0eff)

    def calc_acc_int(self, s: float, v: float, vl: float, al: float = 0.0) -> float:
        sstar = self.s0 + max(
            0.0, v * self.T + 0.5 * v * (v - vl) / math.sqrt(self.a * self.b)
        )
        acc_free = self.calc_acc_free(v)
        acc_int_idm = -self.a * (sstar / max(s, 0.1 * self.s0)) ** 2
        acc_idm = acc_free + acc_int_idm

        if vl * (v - vl) < -2.0 * s * al:
            acc_cah = v * v * al / (vl * vl - 2.0 * s * al)
        else:
            acc_cah = al - (v - vl) ** 2 / (2.0 * max(s, 0.1)) * (1.0 if v > vl else 0.0)
        acc_cah = min(acc_cah, self.a)

        if acc_idm > acc_cah:
            acc_mix = acc_idm
        else:
            acc_mix = acc_cah + self.b * _tanh((acc_idm - acc_cah) / self.b)

        acc_acc = self.cool * acc_mix + (1.0 - self.cool) * acc_idm
        return max(-self.bmax, acc_acc - acc_free)
