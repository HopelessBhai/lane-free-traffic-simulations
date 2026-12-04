"""Vectorized ACC / MTM force primitives (NumPy)."""

from __future__ import annotations

import numpy as np

COOL = 0.99
BMAX = 9.0


def _f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def acc_free(v: np.ndarray, v0: np.ndarray, a: np.ndarray, speedlimit: np.ndarray) -> np.ndarray:
    v0eff = np.maximum(0.01, np.minimum(v0, speedlimit))
    below = v < v0eff
    out = np.empty_like(v, dtype=np.float64)
    out[below] = a[below] * (1.0 - (v[below] / v0eff[below]) ** 4)
    out[~below] = a[~below] * (1.0 - v[~below] / v0eff[~below])
    return out


def acc_int(
    s: np.ndarray,
    v: np.ndarray,
    vl: np.ndarray,
    al: np.ndarray,
    s0: np.ndarray,
    T: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    v0: np.ndarray,
    speedlimit: np.ndarray,
) -> np.ndarray:
    s = _f64(s)
    v = _f64(v)
    vl = _f64(vl)
    al = _f64(al)
    s0 = _f64(s0)
    T = _f64(T)
    a = _f64(a)
    b = _f64(b)
    v0 = _f64(v0)
    speedlimit = _f64(speedlimit)
    sstar = s0 + np.maximum(0.0, v * T + 0.5 * v * (v - vl) / np.sqrt(a * b))
    acc_free_v = acc_free(v, v0, a, speedlimit)
    acc_int_idm = -a * (sstar / np.maximum(s, 0.1 * s0)) ** 2
    acc_idm = acc_free_v + acc_int_idm

    acc_cah = np.empty_like(v)
    mask = vl * (v - vl) < -2.0 * s * al
    acc_cah[mask] = v[mask] ** 2 * al[mask] / (vl[mask] ** 2 - 2.0 * s[mask] * al[mask])
    acc_cah[~mask] = al[~mask] - (v[~mask] - vl[~mask]) ** 2 / (
        2.0 * np.maximum(s[~mask], 0.1)
    ) * (v[~mask] > vl[~mask])
    acc_cah = np.minimum(acc_cah, a)

    acc_mix = np.where(acc_idm > acc_cah, acc_idm, acc_cah + b * np.tanh((acc_idm - acc_cah) / b))
    acc_acc = COOL * acc_mix + (1.0 - COOL) * acc_idm
    return np.maximum(-BMAX, acc_acc - acc_free_v)


def acc_long_int(
    dx: np.ndarray,
    dy: np.ndarray,
    vx: np.ndarray,
    vxl: np.ndarray,
    axl: np.ndarray,
    ll: np.ndarray,
    wavg: np.ndarray,
    s0: np.ndarray,
    T: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    v0: np.ndarray,
    speedlimit: np.ndarray,
    s0y: float,
    long_par_reduct_factor: float,
) -> np.ndarray:
    sx = np.maximum(0.0, dx - ll)
    sy = np.abs(dy) - wavg
    vx = _f64(vx)
    acc_cf = acc_int(sx, vx, vxl, axl, s0, T, a, b, v0, speedlimit)
    alpha = np.minimum(np.exp(-sy / s0y), 1.0)
    parallel = (dx < ll) & (sy > 0)
    alpha = np.where(parallel, alpha * long_par_reduct_factor, alpha)
    return alpha * acc_cf


def acc_long_leader_select(
    dx: np.ndarray,
    dy: np.ndarray,
    vx: np.ndarray,
    vxl: np.ndarray,
    axl: np.ndarray,
    ll: np.ndarray,
    wavg: np.ndarray,
    s0: np.ndarray,
    T: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    v0: np.ndarray,
    speedlimit: np.ndarray,
    s0y: float,
    s0y_lat: float,
) -> np.ndarray:
    sx = np.maximum(0.0, dx - ll)
    sy = np.abs(dy) - wavg
    vx = _f64(vx)
    acc_cf = acc_int(sx, vx, vxl, axl, s0, T, a, b, v0, speedlimit)
    s0y_larger = max(s0y, s0y_lat)
    alpha = np.minimum(np.exp(-sy / s0y_larger), 1.0)
    return alpha * acc_cf


def acc_lat_int(
    x: float,
    xl: np.ndarray,
    y: float,
    yl: np.ndarray,
    vx: float,
    vxl: np.ndarray,
    vy: float,
    vyl: np.ndarray,
    axl: np.ndarray,
    lveh: float,
    ll: np.ndarray,
    wveh: float,
    wl: np.ndarray,
    wroad: float,
    s0: np.ndarray,
    T: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    v0: np.ndarray,
    speedlimit: np.ndarray,
    s0y_lat: float,
    s0y_lat_b: float,
    sens_lat: float,
    tau_lat_ovm: float,
    is_pushing: bool,
) -> np.ndarray:
    dx = xl - x
    sx = np.maximum(0.0, dx - ll)
    acc_cf = acc_int(sx, np.full_like(sx, vx), vxl, axl, s0, T, a, b, v0, speedlimit)

    dy = yl - y
    sign_dy = np.where(dy < 0, -1.0, 1.0)
    wavg = 0.5 * (wveh + wl)
    overlap = np.abs(dy) < wavg

    alpha = np.where(
        overlap,
        -sign_dy * np.abs(dy) / wavg,
        -sign_dy * np.exp(-(np.abs(dy) - wavg) / s0y_lat),
    )

    if np.any(overlap):
        sylb_right = 0.5 * wroad - yl - 0.5 * wl
        sylb_left = wroad - sylb_right - wl
        too_narrow_right = sylb_right < wveh + s0y_lat_b
        too_narrow_left = sylb_left < wveh + s0y_lat_b
        narrow_ok = ~(too_narrow_right & too_narrow_left)
        alpha = np.where(overlap & narrow_ok & too_narrow_right & (y > yl), -1.0, alpha)
        alpha = np.where(overlap & narrow_ok & too_narrow_left & (y < yl), 1.0, alpha)

    v0_lat_int = -sens_lat * alpha * acc_cf
    if is_pushing:
        mult = np.where((yl - y) * (vyl - vy) > 0, 0.0, 1.0)
    else:
        mult = 1.0
    acc_lat = v0_lat_int / tau_lat_ovm * mult
    acc_lat_int_max = 4.0 * b
    return np.clip(acc_lat, -acc_lat_int_max, acc_lat_int_max)


def acc_boundary_fixed_width(
    y: np.ndarray,
    vx: np.ndarray,
    width: np.ndarray,
    half_road_width: float,
    s0y_b: float,
    s0y_lat_b: float,
    acc_long_b_ref: float,
    acc_lat_b_ref: float,
    acc_lat_b_max: float,
    v0max: float,
) -> tuple[np.ndarray, np.ndarray]:
    sy_left = half_road_width + y - 0.5 * width
    sy_right = half_road_width - y - 0.5 * width

    alpha_long_left = np.where(sy_left > 0, np.exp(-sy_left / s0y_b), 1.0)
    alpha_long_right = np.where(sy_right > 0, np.exp(-sy_right / s0y_b), 1.0)
    alpha_lat_left = np.where(
        sy_left > 0, np.exp(-sy_left / s0y_lat_b), 1.0 - sy_left / s0y_lat_b
    )
    alpha_lat_right = np.where(
        sy_right > 0, np.exp(-sy_right / s0y_lat_b), 1.0 - sy_right / s0y_lat_b
    )

    acc_long_b = acc_long_b_ref * (-alpha_long_left - alpha_long_right) * (vx / v0max)
    acc_lat_b = acc_lat_b_ref * (alpha_lat_left - alpha_lat_right) * (0.2 + 0.8 * vx / v0max)
    return acc_long_b, np.clip(acc_lat_b, -acc_lat_b_max, acc_lat_b_max)
