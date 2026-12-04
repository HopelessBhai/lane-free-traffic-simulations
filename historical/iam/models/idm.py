"""Intelligent Driver Model (IDM) longitudinal car-following model."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class IDM:
    """Longitudinal IDM with optional speed limit."""

    v0: float = 25.0
    T: float = 1.0
    s0: float = 2.0
    a: float = 2.0
    b: float = 2.0
    speedlimit: float = 1000.0
    bmax: float = 9.0

    def copy(self) -> IDM:
        return IDM(
            v0=self.v0,
            T=self.T,
            s0=self.s0,
            a=self.a,
            b=self.b,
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
        acc_int = -self.a * (sstar / max(s, 0.1 * self.s0)) ** 2
        return max(-self.bmax, acc_int)
