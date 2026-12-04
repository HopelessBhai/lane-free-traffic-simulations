"""Full-IAM mixed traffic (car / truck / bike) + left-turning vehicles: upstream inflow q, initial density k.

Intersection geometry follows traffic_turn.py; bicycle steering uses pure pursuit and edge-inclusive offset planning.
Turners: a tracked car (index 0, middle lane near turn_x) plus a fraction --turn-veh-frac of all other vehicles
(initial + inflow, any type). Each type has its own band (edge margins from its own size).
Per vehicle i (model params of the reacting vehicle; lateral terms use +y = left):
  afwd = accfree + min_leaders acclongint + max_followers(-push_long * acclongint_f) + abnd.f + abrake
         + noise_long * (U - 0.5) * s/v0                (turner: + turn braking, v0 -> vturn on the arc)
  alat = sum_leaders acclatint - push_lat * sum_followers acclatint + bias(type) + bike left-edge tweak
         + noise_lat * (U - 0.5) * s/v0                 -> dvdes/dt = tau_lat_ovm*alat + (vpref - vdes)/tau_pref
  Front-corner abnd.n joins alat before the plan update.
  steering: k = kpp(target at offset vdes), delta <= deltamax, wheelbase per type
Initial density k on x in [0, xe - front_gap]: lanes round robin, trucks not in the left lane, each lane
capped at jam spacing sum(l + s0). Inflow q at x = 0 as IAM update_bc_up (buffer <= 5, lane round robin,
gate: gap to vehicle ahead in that lane > s0, entry speed min(v0, 1.2 s_ahead, (gap - s0)/T)).
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from animate import animate_traffic, car_corners
from iam.core.config import SimulationConfig
from iam.models.numpy_forces import acc_free
from iam.models.numpy_forces import acc_lat_int as lat_int_force
from iam.models.numpy_forces import acc_long_int as long_int_force
from iam.models.numpy_forces import acc_long_leader_select as leader_select
from turn_band import Band, rect_gap
from turn_road import DS, Geometry, edge_clearance, wrap

CAR, TRUCK, BIKE = 0, 1, 2
TYPE_NAMES = ("car", "truck", "bike")
WHEELBASE = (2.7, 5.4, 1.3)


def boundary2(edges, x, y, h, s, length, width, cfg):
    """IAM edge forces as turn_road.boundary; returns (vec all corners, abrake, vec front corners).
    Lateral planning uses front corners; all-corner forces remain in forward acceleration."""
    corners = car_corners(x, y, h, length, width)
    center = np.array([x, y])
    out = []
    abrake = 0.0
    for cs in (corners, corners[:2]):
        vec = np.zeros(2)
        for e in edges:
            r = edge_clearance(e, cs, center)
            if r is None:
                continue
            sy, nrm = r
            a_lat = np.exp(-sy / cfg.s0y_lat_b) if sy > 0 else 1.0 - sy / cfg.s0y_lat_b
            vec += cfg.glob_acc_lat_b_ref * a_lat * (0.2 + 0.8 * s / cfg.v0max) * nrm
            if cs is corners:
                a_long = np.exp(-sy / cfg.s0y_b) if sy > 0 else 1.0
                abrake -= cfg.glob_acc_long_b_ref * a_long * s / cfg.v0max
        mag = np.linalg.norm(vec)
        if mag > cfg.glob_acc_lat_b_max:
            vec *= cfg.glob_acc_lat_b_max / mag
        out.append(vec)
    return out[0], abrake, out[1]


def project(band: Band, P: np.ndarray):
    """Band coordinates (u, v, centre-line heading, index) of points P (n, 2): coarse 0.5 m search, then refine."""
    j0 = ((P[:, None, :] - band.pts[None, ::10, :]) ** 2).sum(-1).argmin(1) * 10
    cand = np.clip(j0[:, None] + np.arange(-10, 11)[None, :], 0, band.sig.size - 1)
    j = cand[np.arange(P.shape[0]), ((P[:, None, :] - band.pts[cand]) ** 2).sum(-1).argmin(1)]
    u = band.sig[j].copy()
    # Extend the straight ends: inflow centres start upstream of the sampled path.
    # Clamping both centres to its first point destroys their longitudinal gap.
    along = ((P - band.pts[j]) * band.tan[j]).sum(1)
    ends = (j == 0) | (j == band.sig.size - 1)
    u[ends] += along[ends]
    return u, ((P - band.pts[j]) * band.nrm[j]).sum(1), np.arctan2(band.tan[j, 1], band.tan[j, 0]), j


def bike_edge_tweak(clearance: float) -> float:
    """Left-edge exclusion, using local centre-to-edge clearance minus half width [m]."""
    return -42.0 * np.exp(-clearance / 0.4)


def type_params(cfg) -> dict:
    return {tid: dict(v0=p.v0, T=p.T, s0=p.s0, a=p.a, b=p.b, length=p.length, width=p.width, wb=WHEELBASE[tid])
            for tid, p in ((CAR, cfg.car), (TRUCK, cfg.truck), (BIKE, cfg.bike))}


def draw_type(rng, frac_truck: float, frac_bike: float) -> int:
    r = rng.random()
    return TRUCK if r < frac_truck else BIKE if r < frac_truck + frac_bike else CAR


def lane_index(count: int, tid: int, nl: int) -> int:
    idx = count % nl
    if tid == TRUCK and idx < 0.5 * nl - 1.01:
        idx = (count + round(0.5 * nl)) % nl
    return idx


def initial_fleet(k: float, args, tp: dict, rng, lanes: np.ndarray, turn_y: float) -> list[tuple]:
    """Returns [(type, x, y, speed, is_turner)], turner first."""
    lapp = args.xe - args.front_gap
    n_req = int(round(k * lapp))
    lane_t: list[list[int]] = [[] for _ in lanes]
    for c in range(n_req):
        tid = draw_type(rng, args.frac_truck, args.frac_bike)
        lane_t[lane_index(c, tid, lanes.size)].append(tid)
    lt = int(np.argmin(np.abs(lanes - turn_y)))
    if not lane_t[lt]:
        lane_t[lt].append(CAR)

    def pack(tids):
        need = np.cumsum([tp[t]["length"] + tp[t]["s0"] for t in tids])
        nk = int(np.searchsorted(need, lapp, side="right"))
        tids = list(tids[:nk])
        extra = (lapp - (need[nk - 1] if nk else 0.0)) / max(nk, 1)
        xs, cur = [], lapp
        for t in tids:
            cur -= tp[t]["s0"] + extra
            xs.append(cur - 0.5 * tp[t]["length"])
            cur -= tp[t]["length"]
        return tids, np.array(xs), extra

    out = []
    for li, tids in enumerate(lane_t):
        tids, xs, extra = pack(tids)
        jt = -1
        if li == lt:
            jt = int(np.argmin(np.abs(xs - args.turn_x)))
            for _ in range(5):
                tids[jt] = CAR
                tids, xs, extra = pack(tids)
                jt = min(jt, len(tids) - 1)
                if tids[jt] == CAR:
                    break
        for j, (t, x) in enumerate(zip(tids, xs)):
            s = min(tp[t]["v0"], extra / tp[t]["T"])
            y = lanes[li] + (0.0 if j == jt else rng.uniform(-args.y_jit, args.y_jit))
            out.append((t, float(x), float(y), float(s), j == jt))
    out.sort(key=lambda r: not r[4])
    return out


def simulate(k: float, q: float, args, cfg, seed: int) -> dict:
    if args.dt <= 0 or args.tend <= 0 or not 0 <= args.t_warm < args.tend:
        raise ValueError("require dt > 0 and 0 <= t_warm < tend")
    if k < 0 or q < 0:
        raise ValueError("density and inflow must be nonnegative")
    if not (0 <= args.frac_truck and 0 <= args.frac_bike and args.frac_truck + args.frac_bike <= 1):
        raise ValueError("vehicle fractions must be nonnegative and sum to at most 1")
    if not 0 <= args.turn_veh_frac <= 1:
        raise ValueError("turning fraction must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    tp = type_params(cfg)
    bands = {tid: Band(args.W, args.rc, args.xe, SimpleNamespace(length=p["length"], width=p["width"]))
             for tid, p in tp.items()}
    band = bands[CAR]
    road = Geometry(args.W, args.rc, 0.5 * args.W, args.xe, min_offset=False, east_arm=True)
    edges = road.edges()
    hw = road.hw
    lanes = np.array([args.W / 3.0, 0.0, -args.W / 3.0])
    turn_y = hw - band.off_c
    tfrac = args.turn_veh_frac
    draw_turn = lambda: bool(tfrac > 0 and rng.random() < tfrac)
    init = initial_fleet(k, args, tp, rng, lanes, turn_y) if k > 0 else [(CAR, args.turn_x, turn_y, cfg.car.v0, True)]
    n0 = len(init)
    nT = int(args.tend / args.dt) + 1
    Nmax = n0 + int(q * args.tend) + 6
    TURN = 0

    X, Y, H, S = (np.zeros(Nmax) for _ in range(4))
    V0, T_, S0, A_, B_ = (np.ones(Nmax) for _ in range(5))
    L, Wd, WB = np.full(Nmax, 4.5), np.full(Nmax, 2.0), np.full(Nmax, 2.7)
    TYPE = np.zeros(Nmax, dtype=int)
    vpref, vdes, AF = np.zeros(Nmax), np.zeros(Nmax), np.zeros(Nmax)
    active = np.zeros(Nmax, dtype=bool)
    TURNV = np.zeros(Nmax, dtype=bool)
    VTS, VTB = np.zeros(Nmax), np.zeros(Nmax)
    T_DONE = np.full(Nmax, np.nan)

    def add(slot, tid, x, y, s, v0_scale, turn=False):
        p = tp[tid]
        ym = hw - 0.5 * p["width"] - 0.5
        y = float(np.clip(y, -ym, ym))
        X[slot], Y[slot], H[slot], S[slot] = x, y, 0.0, s
        V0[slot] = p["v0"] * v0_scale
        T_[slot], S0[slot], A_[slot], B_[slot] = p["T"], p["s0"], p["a"], p["b"]
        L[slot], Wd[slot], WB[slot], TYPE[slot] = p["length"], p["width"], p["wb"], tid
        vpref[slot] = vdes[slot] = y
        if turn:
            bd = bands[tid]
            TURNV[slot] = True
            VTS[slot] = vpref[slot] = vdes[slot] = bd.off_c - (hw - y)
            VTB[slot] = float(np.clip(VTS[slot], bd.vmin, bd.vmax))
        active[slot] = True

    for slot, (tid, x, y, s, is_t) in enumerate(init):
        add(slot, tid, x, y, s if not is_t else min(s, cfg.car.v0),
            1.0 if is_t else rng.uniform(1.0 - args.dv0, 1.0 + args.dv0), turn=is_t or draw_turn())

    n_used, n_in, buf = n0, 0, 0.0
    pend = draw_type(rng, args.frac_truck, args.frac_bike)
    deltamax = np.radians(args.deltamax)
    hmax = np.arctan(cfg.dvdumax)
    one = lambda val: np.array([val], dtype=np.float64)
    full = lambda val, kk: np.full(kk, val, dtype=np.float64)
    x_end = road.xc + hw + 120.0
    x_det = road.xc + hw + 10.0
    passed_t: list[float] = []

    rec = {key: np.full((nT, Nmax), np.nan) for key in ("X", "Y", "H", "S", "A", "VD")}
    rec["HIT"] = np.zeros((nT, Nmax), dtype=bool)
    rec["U_turn"] = np.full(nT, np.nan)
    coll_cum = np.zeros(nT)
    n_events, turner_events = 0, 0
    overlap_prev: set[tuple[int, int]] = set()
    idx_all = np.arange(Nmax)

    for it in range(nT):
        t = it * args.dt
        # Records include t=0 and the final state; only elapsed time adds demand.
        if it > 0:
            buf = min(5.0, buf + q * args.dt)
        if buf >= 1.0 and n_used < Nmax:
            li = lane_index(n_in, pend, lanes.size)
            p = tp[pend]
            y_new = lanes[li]
            same = active & (np.abs(Y - y_new) < 0.5 * (p["width"] + Wd) + 0.3) & (X + 0.5 * L > -0.5)
            ok, s_new = True, p["v0"]
            if same.any():
                ja = np.flatnonzero(same)[np.argmin(X[same])]
                gap = X[ja] - 0.5 * L[ja]
                ok = gap > p["s0"]
                s_new = float(np.clip(min(1.2 * S[ja], (gap - p["s0"]) / p["T"]), 0.0, p["v0"]))
            if ok:
                add(n_used, pend, -0.5 * p["length"], y_new, s_new, rng.uniform(1.0 - args.dv0, 1.0 + args.dv0),
                    turn=draw_turn())
                n_used += 1
                n_in += 1
                buf -= 1.0
                pend = draw_type(rng, args.frac_truck, args.frac_bike)

        act0 = np.flatnonzero(active)
        P0 = np.c_[X[act0], Y[act0]]
        BC = {}
        for tid in np.unique(TYPE[active & TURNV]):
            ub_, vb_, hc_ = np.full(Nmax, np.nan), np.full(Nmax, np.nan), np.zeros(Nmax)
            jb_ = np.zeros(Nmax, dtype=int)
            ub_[act0], vb_[act0], hc_[act0], jb_[act0] = project(bands[tid], P0)
            BC[tid] = (ub_, vb_, S * np.cos(H - hc_), S * np.sin(H - hc_),
                       0.5 * (L * np.abs(np.sin(H - hc_)) + Wd * np.abs(np.cos(H - hc_))), hc_, jb_)
        vu_s, vv_s = S * np.cos(H), S * np.sin(H)
        ext_s = 0.5 * (L * np.abs(np.sin(H)) + Wd * np.abs(np.cos(H)))

        dhdt = np.zeros(Nmax)
        afwd = np.zeros(Nmax)
        for i in act0:
            turner = bool(TURNV[i])
            if turner:
                bd = bands[TYPE[i]]
                U, V, VU, VV, EXT, hcb, jb = BC[TYPE[i]]
                ub = U
            else:
                U, V, VU, VV, EXT = X, Y, vu_s, vv_s, ext_s
            vmarg = hw - 0.5 * Wd[i] - 0.5
            vlim = (bd.vmin, bd.vmax) if turner else (-vmarg, vmarg)
            front_i = U[i] + 0.5 * L[i]
            du = (U + 0.5 * L) - front_i
            m = active & (idx_all != i) & (du > 0) & (du < 60.0) & (np.abs(V - V[i]) < 6.0)
            a_long_int, a_lat_int = 0.0, 0.0
            own = dict(s0=S0[i], T=T_[i], a=A_[i], b=B_[i], v0=V0[i], speedlimit=V0[i])
            if m.any():
                kk = int(m.sum())
                dx, dvv, Vl = du[m], V[m] - V[i], V[m].copy()
                wavg = 0.5 * (Wd[i] + Wd[m])
                pr = {key: full(val, kk) for key, val in own.items()}
                sel = leader_select(dx, dvv, full(VU[i], kk), VU[m], AF[m], L[m], wavg, pr["s0"], pr["T"],
                                    pr["a"], pr["b"], pr["v0"], pr["speedlimit"], cfg.s0y, cfg.s0y_lat)
                ld_ = sel < -cfg.b_int_crit
                if ld_.any():
                    kl = int(ld_.sum())
                    prl = {key: val[:kl] for key, val in pr.items()}
                    # Braking weights use actual lateral separation, including slow leaders.
                    a_long_int = float(long_int_force(
                        dx[ld_], dvv[ld_], full(VU[i], kl), VU[m][ld_], AF[m][ld_], L[m][ld_],
                        wavg[ld_], prl["s0"], prl["T"], prl["a"], prl["b"], prl["v0"], prl["speedlimit"],
                        cfg.s0y, cfg.long_par_reduct_factor).min())
                    Vt = Vl[ld_].copy()
                    slow_al = (VU[m][ld_] < 1.0) & (np.abs(Vt - V[i]) < args.tie_eps)
                    if slow_al.any():
                        side = np.where((Vt - vlim[0]) >= (vlim[1] - Vt), 1.0, -1.0)
                        Vt = np.where(slow_al, V[i] + args.tie_eps * side, Vt)
                    a_lat_int = -float(lat_int_force(
                        front_i, (U + 0.5 * L)[m][ld_], -V[i], -Vt, VU[i], VU[m][ld_], -VV[i], -VV[m][ld_],
                        AF[m][ld_], L[i], L[m][ld_], Wd[i], Wd[m][ld_], args.W,
                        prl["s0"], prl["T"], prl["a"], prl["b"], prl["v0"], prl["speedlimit"],
                        cfg.s0y_lat, cfg.s0y_lat_b, cfg.sens_lat, cfg.tau_lat_ovm, False).sum())

            rear_i = U[i] - 0.5 * L[i]
            gap_f = rear_i - (U + 0.5 * L)
            mf = (active & (idx_all != i) & (du <= 0) & (gap_f < cfg.smax_follow)
                  & (gap_f > -L[i] - 0.5 * L) & (np.abs(V - V[i]) < 4.0))
            push_long = 0.0
            for jf in np.flatnonzero(mf):
                prf = dict(s0=one(S0[jf]), T=one(T_[jf]), a=one(A_[jf]), b=one(B_[jf]),
                           v0=one(V0[jf]), speedlimit=one(V0[jf]))
                dxf, dyf, wf = one(front_i - (U[jf] + 0.5 * L[jf])), one(V[i] - V[jf]), one(0.5 * (Wd[i] + Wd[jf]))
                selr = leader_select(dxf, dyf, one(VU[jf]), one(VU[i]), one(AF[i]), one(L[i]), wf,
                                     prf["s0"], prf["T"], prf["a"], prf["b"], prf["v0"], prf["speedlimit"],
                                     cfg.s0y, cfg.s0y_lat)[0]
                if selr >= -cfg.b_int_crit:
                    continue
                a_fl = long_int_force(dxf, dyf, one(VU[jf]), one(VU[i]), one(AF[i]), one(L[i]), wf,
                                      prf["s0"], prf["T"], prf["a"], prf["b"], prf["v0"], prf["speedlimit"],
                                      cfg.s0y, cfg.long_par_reduct_factor)[0]
                push_long = max(push_long, -cfg.push_long * float(a_fl))
                a_f = -float(lat_int_force(
                    U[jf] + 0.5 * L[jf], one(front_i), -V[jf], one(-V[i]), VU[jf], one(VU[i]), -VV[jf],
                    one(-VV[i]), one(AF[i]), L[jf], one(L[i]), Wd[jf], one(Wd[i]), args.W,
                    prf["s0"], prf["T"], prf["a"], prf["b"], prf["v0"], prf["speedlimit"],
                    cfg.s0y_lat, cfg.s0y_lat_b, cfg.sens_lat, cfg.tau_lat_ovm, True)[0])
                a_lat_int -= cfg.push_lat * a_f
            a_long_int += push_long

            bias = {CAR: cfg.acc_bias_right_others, TRUCK: cfg.acc_bias_right_truck,
                    BIKE: cfg.acc_bias_right_bike}[TYPE[i]]
            a_extra = -bias
            if TYPE[i] == BIKE and args.bike_tweak:
                left_clearance = (bd.off_c - V[i] if turner else hw - Y[i]) - 0.5 * Wd[i]
                a_extra += bike_edge_tweak(left_clearance)
            relspeed = S[i] / V0[i]
            a_extra += cfg.acc_noise_ampl_lat * (rng.random() - 0.5) * relspeed
            noise_long = cfg.acc_noise_ampl_long * (rng.random() - 0.5) * relspeed

            if turner:
                u_i = ub[i]
                blend = 1.0 if u_i < -bd.ltr else 0.5 * (1.0 - np.cos(np.pi * np.clip(-u_i / bd.ltr, 0, 1)))
                vp = VTB[i] + (VTS[i] - VTB[i]) * blend
                lo_v, hi_v = min(bd.vmin, vp), max(bd.vmax, vp)
            else:
                vp = vpref[i]
                lo_v, hi_v = vlim
            if args.side_guard:
                ms = (active & (idx_all != i) & (np.abs(U - U[i]) < 0.5 * (L[i] + L) + 2.0)
                      & (np.abs(V - V[i]) < 4.0))
                for js in np.flatnonzero(ms):
                    need = EXT[i] + EXT[js] + 0.3
                    if V[js] > V[i]:
                        hi_v = min(hi_v, V[js] - need)
                    else:
                        lo_v = max(lo_v, V[js] + need)
                if lo_v > hi_v:
                    lo_v = hi_v = float(np.clip(V[i], hi_v, lo_v))
            nv = np.array([-np.sin(H[i]), np.cos(H[i])])
            vec, abrake, vec_fr = boundary2(edges, X[i], Y[i], H[i], S[i], L[i], Wd[i], cfg)
            edge_lat = float(vec_fr @ nv)
            rate = cfg.tau_lat_ovm * (a_lat_int + a_extra + edge_lat) + (vp - vdes[i]) / args.tau_pref
            rate_max = cfg.dvdumax * max(S[i], 1.0)
            vdes[i] = float(np.clip(vdes[i] + args.dt * np.clip(rate, -rate_max, rate_max), lo_v, hi_v))

            ld = max(args.ldmin, args.tL * S[i])
            if turner:
                jt = min(bd.sig.size - 1, jb[i] + int(round(ld / DS)))
                tgt = bd.pts[jt] + vdes[i] * bd.nrm[jt]
            else:
                tgt = np.array([X[i] + ld, vdes[i]])
            hdes = np.arctan2(tgt[1] - Y[i], tgt[0] - X[i])
            if turner:
                h_lo, h_hi = sorted((hcb[i], np.arctan2(bd.tan[jt, 1], bd.tan[jt, 0])))
            else:
                h_lo = h_hi = 0.0
            hdes = float(np.clip(hdes, h_lo - hmax, h_hi + hmax))
            s_eff = max(S[i], 0.1)
            k_pp = np.clip(2.0 * np.sin(wrap(hdes - H[i])) / ld, -args.alatmax / s_eff**2, args.alatmax / s_eff**2)
            f = np.array([np.cos(H[i]), np.sin(H[i])])
            kk_ = k_pp
            delta = np.clip(np.arctan(WB[i] * kk_), -deltamax, deltamax)
            dhdt[i] = S[i] * np.tan(delta) / WB[i]

            if turner:
                vturn = np.sqrt(args.alatmax * max(bd.Rc - vdes[i], 1.0))
                if ub[i] < 0:
                    a0 = acc_free(one(S[i]), one(V0[i]), one(A_[i]), one(V0[i]))[0]
                    if S[i] > vturn:
                        bneed = (S[i] ** 2 - vturn**2) / (2.0 * max(-ub[i], 0.5))
                        a0 -= bneed
                elif ub[i] <= bd.larc:
                    a0 = acc_free(one(S[i]), one(vturn), one(A_[i]), one(vturn))[0]
                else:
                    a0 = acc_free(one(S[i]), one(V0[i]), one(A_[i]), one(V0[i]))[0]
            else:
                a0 = acc_free(one(S[i]), one(V0[i]), one(A_[i]), one(V0[i]))[0]
            afwd[i] = max(a0 + a_long_int + float(vec @ f) + abrake + noise_long, -9.0)

        act = np.flatnonzero(active)
        overlap_now: set[tuple[int, int]] = set()
        if act.size > 1:
            P = np.c_[X[act], Y[act]]
            reach = 0.5 * np.hypot(L[act], Wd[act])
            d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
            for a_, b_ in np.argwhere(np.triu(d < reach[:, None] + reach[None, :], 1)):
                i, j = act[a_], act[b_]
                if rect_gap(car_corners(X[i], Y[i], H[i], L[i], Wd[i]), car_corners(X[j], Y[j], H[j], L[j], Wd[j])) < 0:
                    overlap_now.add((i, j))
        new = overlap_now - overlap_prev
        n_events += len(new)
        turner_events += sum(bool(TURNV[a_] or TURNV[b_]) for a_, b_ in new)
        overlap_prev = overlap_now
        coll_cum[it] = n_events
        for i, j in overlap_now:
            rec["HIT"][it, i] = rec["HIT"][it, j] = True

        rec["X"][it, act], rec["Y"][it, act], rec["H"][it, act] = X[act], Y[act], H[act]
        rec["S"][it, act], rec["A"][it, act], rec["VD"][it, act] = S[act], afwd[act], vdes[act]
        for i in act0[TURNV[act0]]:
            u_i = BC[TYPE[i]][0][i]
            if u_i > bands[TYPE[i]].larc + 10.0 and np.isnan(T_DONE[i]):
                T_DONE[i] = t
        rec["U_turn"][it] = BC[CAR][0][TURN] if active[TURN] else np.nan

        if it == nT - 1:
            break
        x_old = X.copy()
        X = X + S * np.cos(H) * args.dt
        Y = Y + S * np.sin(H) * args.dt
        H = H + dhdt * args.dt
        S = np.maximum(0.0, S + afwd * args.dt)
        AF = afwd
        crossed = active & ~TURNV & (x_old <= x_det) & (X > x_det)
        for i in np.flatnonzero(crossed):
            passed_t.append(t + args.dt * (x_det - x_old[i]) / (X[i] - x_old[i]))
        active &= ~(~TURNV & (X > x_end))
        for i in act0[TURNV[act0]]:
            if BC[TYPE[i]][0][i] > bands[TYPE[i]].larc + 100.0:
                active[i] = False

    tt = np.arange(nT) * args.dt
    done = np.flatnonzero(rec["U_turn"] > band.larc + 10.0)
    straight = ~TURNV[:n_used]
    st = rec["S"][:, :n_used][:, straight]
    types = TYPE[:n_used]
    pt = np.array(passed_t)
    tw = args.t_warm
    duration = tt[-1]
    if duration <= tw:
        raise ValueError("recorded duration must exceed t_warm; reduce dt or t_warm")
    mean_by_type = {TYPE_NAMES[tid]: float(np.nanmean(st[:, types[straight] == tid]))
                    if np.any(types[straight] == tid) else np.nan for tid in (CAR, TRUCK, BIKE)}
    n_turners = int(TURNV[:n_used].sum())
    return dict(
        t=tt, X=rec["X"][:, :n_used], Y=rec["Y"][:, :n_used], H=rec["H"][:, :n_used], S=rec["S"][:, :n_used],
        A=rec["A"][:, :n_used], VD=rec["VD"][:, :n_used], HIT=rec["HIT"][:, :n_used], coll_cum=coll_cum, length=L[:n_used],
        width=Wd[:n_used], types=types, turners=TURNV[:n_used].copy(), turner=TURN, band=band, road=road,
        m=dict(
            edge_route="front_heading_normal_to_response", direct_edge_curvature=False,
            k=k, k_eff=n0 / (args.xe - args.front_gap), n_init=n0, n_in=n_in, q_in=n_in / duration,
            q_out=float(np.sum(pt >= tw)) / (duration - tw),
            n_turners=n_turners, n_turned=int(np.sum(~np.isnan(T_DONE[:n_used]))),
            events=n_events, turner_events=turner_events,
            t_turn=tt[done[0]] if done.size else np.nan,
            turn_min_speed=float(np.nanmin(rec["S"][:, TURN])),
            mean_speed=float(np.nanmean(st)) if st.size else np.nan, speed_by_type=mean_by_type,
            hard_brakes=int(np.sum(np.nanmin(rec["A"][:, 1:n_used], axis=0) < -4.0)) if n_used > 1 else 0,
        ),
    )


def _run(job):
    k, q, args, seed = job
    return simulate(k, q, args, SimulationConfig(), seed)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--q", type=float, default=3.0, help="upstream inflow demand [veh/s]")
    p.add_argument("--ks", type=float, nargs="+", default=[round(0.1 * i, 1) for i in range(1, 11)],
                   help="initial density on the approach [veh/m], all lanes")
    p.add_argument("--video-ks", type=float, nargs="+", default=[0.1, 0.2, 0.3, 1.0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--frac-truck", type=float, default=0.1)
    p.add_argument("--frac-bike", type=float, default=0.4)
    p.add_argument("--no-bike-tweak", dest="bike_tweak", action="store_false")
    p.add_argument("--xe", type=float, default=200.0, help="arc entry x [m] (approach length)")
    p.add_argument("--front-gap", type=float, default=10.0, help="initial queue front at xe - front_gap [m]")
    p.add_argument("--y-jit", type=float, default=0.2, help="initial lateral jitter around lane centre [m]")
    p.add_argument("--dv0", type=float, default=0.1, help="desired speed spread (+-fraction), non-turners")
    p.add_argument("--turn-x", type=float, default=100.0, help="spawn x of the tracked turning car (index 0)")
    p.add_argument("--turn-veh-frac", type=float, default=0.0,
                   help="fraction of other vehicles (initial + inflow, any type) that turn left; the tracked car always turns")
    p.add_argument("--tL", type=float, default=0.5)
    p.add_argument("--tau-pref", type=float, default=2.0)
    p.add_argument("--tie-eps", type=float, default=0.05)
    p.add_argument("--no-side-guard", dest="side_guard", action="store_false")
    p.add_argument("--ldmin", type=float, default=3.0)
    p.add_argument("--W", type=float, default=9.3)
    p.add_argument("--rc", type=float, default=5.0)
    p.add_argument("--deltamax", type=float, default=35.0)
    p.add_argument("--alatmax", type=float, default=3.0)
    p.add_argument("--tend", type=float, default=40.0)
    p.add_argument("--t-warm", type=float, default=10.0, help="outflow counted after this time [s]")
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="experiments/traffic_full.png")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    if args.turn_veh_frac > 0 and args.out == p.get_default("out"):
        args.out = args.out.replace(".png", f"_tf{args.turn_veh_frac:g}.png")

    jobs = [(0.0, 0.0, args, args.seed)] + [(k, args.q, args, args.seed) for k in args.ks]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_run, jobs))
    base, runs = res[0], res[1:]
    t_free = base["m"]["t_turn"]
    print(f"turning car alone: turn done t={t_free:.2f}s")
    print(" k_req k_eff n0 | q_in q_out | straight mean v (car/truck/bike) | tracked turn t (delay) vmin "
          "| turned/turners | coll (turner) | hard brk")
    for r in runs:
        mm = r["m"]
        sb = mm["speed_by_type"]
        print(f" {mm['k']:.1f}  {mm['k_eff']:.3f} {mm['n_init']:3d} | {mm['q_in']:.2f} {mm['q_out']:.2f} | "
              f"{mm['mean_speed']:5.2f} ({sb['car']:.2f}/{sb['truck']:.2f}/{sb['bike']:.2f}) | "
              f"{mm['t_turn']:5.2f} ({mm['t_turn'] - t_free:+6.2f}) {mm['turn_min_speed']:.2f} | "
              f"{mm['n_turned']:3d}/{mm['n_turners']:3d} | {mm['events']:3d} ({mm['turner_events']}) | {mm['hard_brakes']}")

    rows = []
    for r in runs:
        row = {key: value for key, value in r["m"].items() if key != "speed_by_type"}
        row.update({f"mean_speed_{name}": value for name, value in r["m"]["speed_by_type"].items()})
        row.update(q=args.q, seed=args.seed, dt=args.dt, tend=args.tend,
                   frac_truck=args.frac_truck, frac_bike=args.frac_bike,
                   turn_veh_frac=args.turn_veh_frac, planned_braking=False,
                   approach_braking="required", t_free=t_free)
        rows.append(row)
    with open(args.out.replace(".png", ".csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ks = np.array([r["m"]["k"] for r in runs])
    M = lambda key: np.array([r["m"][key] for r in runs], dtype=float)
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
    a = ax[0, 0]
    a.plot(ks, M("t_turn"), "o-", label="with traffic")
    a.axhline(t_free, c="k", ls="--", lw=1, label="alone")
    a.set(xlabel="k requested [veh/m]", ylabel="[s]", title="turning car: time to finish turn (nan = not done)")
    a = ax[0, 1]
    a.plot(ks, M("mean_speed"), "ko-", label="all straight")
    for name in TYPE_NAMES:
        a.plot(ks, [r["m"]["speed_by_type"][name] for r in runs], "o--", label=name)
    a.set(xlabel="k requested [veh/m]", ylabel="[m/s]", title="mean speed (time + vehicle avg)")
    a = ax[0, 2]
    a.plot(ks, M("q_in"), "o-", label="achieved inflow")
    a.plot(ks, M("q_out"), "s-", label=f"outflow past junction (t > {args.t_warm:g}s)")
    a.axhline(args.q, c="k", ls="--", lw=1, label=f"demand q={args.q:g}")
    ax2 = a.twinx()
    ax2.plot(ks, M("k_eff"), "r^:", label="k effective")
    ax2.set_ylabel("k effective [veh/m]", color="r")
    a.set(xlabel="k requested [veh/m]", ylabel="[veh/s]", title="flows")
    a = ax[1, 0]
    a.plot(ks, M("events"), "o-", label="all events")
    a.plot(ks, M("turner_events"), "s-", label="any turner involved")
    a.set(xlabel="k requested [veh/m]", ylabel="count", title="collision events")
    cmap = plt.get_cmap("viridis")
    for ci, r in enumerate(runs):
        c = cmap(ci / max(len(runs) - 1, 1))
        ax[1, 1].plot(r["t"], r["S"][:, 0], c=c, label=f"k={r['m']['k']:.1f}")
        straight_speeds = r["S"][:, ~r["turners"]]
        count = np.sum(np.isfinite(straight_speeds), axis=1)
        mean = np.divide(np.nansum(straight_speeds, axis=1), count,
                         out=np.full(count.shape, np.nan), where=count > 0)
        ax[1, 2].plot(r["t"], mean, c=c, label=f"k={r['m']['k']:.1f}")
    ax[1, 1].plot(base["t"], base["S"][:, 0], "k--", lw=1, label="alone")
    ax[1, 1].set(xlabel="t [s]", ylabel="[m/s]", title="turning car speed")
    ax[1, 2].set(xlabel="t [s]", ylabel="[m/s]", title="mean speed of straight vehicles in domain")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle(f"mixed traffic (truck {args.frac_truck:g}, bike {args.frac_bike:g}), turning fraction "
                 f"{args.turn_veh_frac:g} + tracked turner, q={args.q:g} veh/s, seed {args.seed}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    plt.close(fig)
    print(f"saved {args.out}")

    if not args.no_video:
        sel = [r for r in runs if any(abs(r["m"]["k"] - kv) < 1e-9 for kv in args.video_ks)][:4]
        if not sel:
            sel = runs[:4]
        road, band = sel[0]["road"], sel[0]["band"]
        animate_traffic(
            sel, [f"k={r['m']['k']:.1f} (eff {r['m']['k_eff']:.2f}) veh/m, q={args.q:g} veh/s" for r in sel],
            args.out.replace(".png", ".mp4"), edges=road.edge_polylines(), bands=band.limit_lines(),
            xlim=(road.xe - 90, road.xc + road.hw + 40), ylim=(-road.hw - 4, road.cc[1] + 30),
            title="car blue, truck orange, bike green, turners red (tracked one has trail); yellow edge = collision",
        )


if __name__ == "__main__":
    main()
