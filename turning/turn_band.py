"""Left turn inside an allowed turning band, with a parked obstacle (IAM interactions in band coordinates).

Band: centre line = path at offset off_c = (dmin_in + W - dmin_out)/2 from the inner edge (arc radius Rc).
Band coordinates: u = arc length along the centre line, v = lateral offset (+ = toward inner/left).
Band limits: v in [vmin, vmax] = [off_c - (W - dmin_out), off_c - dmin_in]  (radius Rin .. Rout on the arc).

Planning layer (where in the band to drive):
  vpref(u) = spawn offset, blended into the band limits over ltr metres before the arc
  alatint  = IAM acc_lat_int with the obstacle (band coords), applied only while the obstacle is ahead
  dvdes/dt = tau_lat_ovm * alatint + (vpref - vdes) / tau_pref,   vdes clamped to the band
Control layer: pure pursuit to the centre-line point Ld ahead shifted by vdes; bicycle model; road edges on.
Speed: turn braking toward vturn = sqrt(alatmax * (Rc - vdes)), plus IAM acc_long_int with the obstacle.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from animate import animate_runs, car_corners
from iam.core.config import SimulationConfig
from iam.models.numpy_forces import acc_free
from iam.models.numpy_forces import acc_lat_int as lat_int_force
from iam.models.numpy_forces import acc_long_int as long_int_force
from turn_road import DS, Geometry, boundary, wrap


@dataclass
class Obstacle:
    name: str
    frac: float      # position along the centre-line arc (0 = arc entry, 1 = arc exit)
    v: float | str   # lateral offset in band coords, or "inner" / "middle" / "outer"
    length: float = 4.5
    width: float = 2.0


def rect_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Min distance between two convex quads; negative if they overlap."""
    def axes(p):
        e = np.roll(p, -1, axis=0) - p
        return np.c_[-e[:, 1], e[:, 0]] / np.hypot(e[:, 0], e[:, 1])[:, None]
    pen = np.inf
    for ax in np.vstack([axes(a), axes(b)]):
        pa, pb = a @ ax, b @ ax
        ov = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
        if ov <= 0:
            break
        pen = min(pen, ov)
    else:
        return -pen

    def seg_d(p, q0, q1):
        d = q1 - q0
        t = np.clip((p - q0) @ d / (d @ d), 0, 1)
        return np.hypot(*(p - q0 - t * d))
    best = np.inf
    for P, Q in ((a, b), (b, a)):
        for p in P:
            for k in range(4):
                best = min(best, seg_d(p, Q[k], Q[(k + 1) % 4]))
    return best


class Band:
    def __init__(self, W, rc, xe, car, margin=0.5, ltr=20.0):
        ref = Geometry(W, rc, 0.5 * W, xe, margin=margin, ltr=ltr, car_len=car.length, car_wid=car.width)
        self.dmin_in, self.dmin_out, self.spawn_min = ref.dmin_in, ref.dmin_out, ref.spawn_min
        self.off_c = 0.5 * (ref.dmin_in + W - ref.dmin_out)
        self.geo = Geometry(W, rc, self.off_c, xe, min_offset=False, ltr=ltr,
                            car_len=car.length, car_wid=car.width)
        self.sig, self.pts, self.tan, self.larc = self.geo.path()
        self.nrm = np.c_[-self.tan[:, 1], self.tan[:, 0]]
        self.Rc = self.geo.R
        self.vmax = self.off_c - ref.dmin_in
        self.vmin = self.off_c - (W - ref.dmin_out)
        self.ltr = ltr

    def idx(self, u: float) -> int:
        return int(np.clip(np.searchsorted(self.sig, u), 0, self.sig.size - 1))

    def place(self, u: float, v: float):
        j = self.idx(u)
        return self.pts[j] + v * self.nrm[j], np.arctan2(self.tan[j, 1], self.tan[j, 0])

    def limit_lines(self, n_before=25.0, n_after=25.0) -> list[np.ndarray]:
        m = (self.sig >= -n_before) & (self.sig <= self.larc + n_after)
        return [self.pts[m] + v * self.nrm[m] for v in (self.vmin, self.vmax)]


def simulate(off_spawn: float, obstacles: list[Obstacle], band: Band, args, cfg) -> dict:
    car = cfg.car
    geo = band.geo
    edges = geo.edges()
    sig, pts, tan, nrm = band.sig, band.pts, band.tan, band.nrm
    off_spawn = float(np.clip(off_spawn, band.spawn_min, args.W - band.spawn_min))
    v_spawn = band.off_c - off_spawn
    v_band = float(np.clip(v_spawn, band.vmin, band.vmax))

    obs = []
    for o in obstacles:
        v_o = {"inner": band.vmax, "middle": 0.0, "outer": band.vmin}.get(o.v, o.v)
        u_o = o.frac * band.larc
        p, h_o = band.place(u_o, v_o)
        room_in = band.vmax - (v_o + 0.5 * o.width)
        room_out = (v_o - 0.5 * o.width) - band.vmin
        pass_side = 1.0 if room_out >= room_in else -1.0
        obs.append(dict(o=o, u=u_o, v=float(v_o), pass_side=pass_side,
                        poly=car_corners(p[0], p[1], h_o, o.length, o.width)))

    n = int(args.tend / args.dt) + 1
    dt = args.dt
    keys = ("t", "x", "y", "h", "s", "delta", "alat", "u", "v", "vdes", "vpref", "tx", "ty",
            "clear", "obs_gap", "a_obs_long", "a_obs_lat")
    out = {k: np.zeros(n) for k in keys}
    x, y, h, s = 0.0, geo.hw - off_spawn, 0.0, args.vinit
    vdes = v_spawn
    deltamax = np.radians(args.deltamax)
    one = lambda val: np.array([val], dtype=np.float64)
    arr = lambda val: np.array([val], dtype=np.float64)
    j = 0
    for i in range(n):
        lo_i, hi_i = max(0, j - 200), min(sig.size, j + 400)
        j = lo_i + int(np.argmin(np.hypot(pts[lo_i:hi_i, 0] - x, pts[lo_i:hi_i, 1] - y)))
        u = sig[j]
        rel = np.array([x, y]) - pts[j]
        v = float(rel @ nrm[j])
        hc = np.arctan2(tan[j, 1], tan[j, 0])
        vu, vv = s * np.cos(h - hc), s * np.sin(h - hc)

        blend = 1.0 if u < -band.ltr else 0.5 * (1.0 - np.cos(np.pi * np.clip(-u / band.ltr, 0, 1)))
        vpref = v_band + (v_spawn - v_band) * blend

        a_lat_obs, a_long_obs = 0.0, 0.0
        car_poly = car_corners(x, y, h, car.length, car.width)
        gap = np.inf
        for ob in obs:
            o = ob["o"]
            gap = min(gap, rect_gap(car_poly, ob["poly"]))
            xf, xlf = u + 0.5 * car.length, ob["u"] + 0.5 * o.length
            if xlf - xf <= 0.0:
                continue
            P = dict(s0=arr(car.s0), T=arr(car.T), a=arr(car.a), b=arr(car.b), v0=arr(car.v0),
                     speedlimit=arr(car.v0))
            v_ob = ob["v"]
            if abs(v_ob - v) < args.tie_eps:
                v_ob = v + args.tie_eps * ob["pass_side"]
            a_lat_iam = lat_int_force(
                xf, arr(xlf), -v, arr(-v_ob), vu, arr(0.0), -vv, arr(0.0), arr(0.0),
                car.length, arr(o.length), car.width, arr(o.width), args.W,
                P["s0"], P["T"], P["a"], P["b"], P["v0"], P["speedlimit"],
                cfg.s0y_lat, cfg.s0y_lat_b, cfg.sens_lat, cfg.tau_lat_ovm, False)[0]
            a_lat_obs += -float(a_lat_iam)
            v_brake = vdes if args.brake_on_plan else v
            a_long_obs += float(long_int_force(
                arr(xlf - xf), arr(ob["v"] - v_brake), arr(vu), arr(0.0), arr(0.0), arr(o.length),
                arr(0.5 * (car.width + o.width)), P["s0"], P["T"], P["a"], P["b"], P["v0"],
                P["speedlimit"], cfg.s0y, cfg.long_par_reduct_factor)[0])

        lo_v, hi_v = min(band.vmin, vpref), max(band.vmax, vpref)
        vdes += dt * (cfg.tau_lat_ovm * a_lat_obs + (vpref - vdes) / args.tau_pref)
        vdes = float(np.clip(vdes, lo_v, hi_v))

        ld = max(args.ldmin, args.tL * s)
        jt = min(sig.size - 1, j + int(round(ld / DS)))
        tgt = pts[jt] + vdes * nrm[jt]
        hdes = np.arctan2(tgt[1] - y, tgt[0] - x)
        s_eff = max(s, 0.1)
        k_pp = np.clip(2.0 * np.sin(wrap(hdes - h)) / ld, -args.alatmax / s_eff**2, args.alatmax / s_eff**2)

        f = np.array([np.cos(h), np.sin(h)])
        nv = np.array([-np.sin(h), np.cos(h)])
        vec, abrake, clear = boundary(edges, x, y, h, s, car, cfg)
        alat_b = float(vec @ nv)
        k = k_pp + alat_b / s_eff**2
        delta = np.clip(np.arctan(args.L * k), -deltamax, deltamax)
        dhdt = s * np.tan(delta) / args.L

        vturn = np.sqrt(args.alatmax * max(band.Rc - vdes, 1.0))
        if u < 0:
            afwd = acc_free(one(s), one(car.v0), one(car.a), one(car.v0))[0]
            if s > vturn:
                bneed = (s**2 - vturn**2) / (2.0 * max(-u, 0.5))
                afwd -= car.b * (bneed / car.b) ** 2
        elif u <= band.larc:
            afwd = acc_free(one(s), one(vturn), one(car.a), one(vturn))[0]
        else:
            afwd = acc_free(one(s), one(car.v0), one(car.a), one(car.v0))[0]
        afwd = max(afwd + a_long_obs + float(vec @ f) + abrake, -9.0)

        for key, val in (("t", i * dt), ("x", x), ("y", y), ("h", h), ("s", s), ("delta", delta),
                         ("alat", s * dhdt), ("u", u), ("v", v), ("vdes", vdes), ("vpref", vpref),
                         ("tx", tgt[0]), ("ty", tgt[1]), ("clear", clear), ("obs_gap", gap),
                         ("a_obs_long", a_long_obs), ("a_obs_lat", a_lat_obs)):
            out[key][i] = val

        x += s * np.cos(h) * dt
        y += s * np.sin(h) * dt
        h += dhdt * dt
        s = max(0.0, s + afwd * dt)
    out["obs_polys"] = [ob["poly"] for ob in obs]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--off", type=float, default=None, help="spawn lane offset from inner edge [m]; default band centre")
    p.add_argument("--frac", type=float, default=0.5, help="obstacle position along the arc (0..1)")
    p.add_argument("--tL", type=float, default=0.5)
    p.add_argument("--tau-pref", type=float, default=2.0, help="relaxation time back to preferred offset [s]")
    p.add_argument("--brake-on-actual", dest="brake_on_plan", action="store_false",
                   help="obstacle braking uses actual lateral offset instead of planned vdes")
    p.add_argument("--tie-eps", type=float, default=0.05,
                   help="if car and obstacle are laterally aligned within this [m], pass on the roomier side")
    p.add_argument("--ldmin", type=float, default=3.0)
    p.add_argument("--vinit", type=float, default=11.0)
    p.add_argument("--W", type=float, default=9.3)
    p.add_argument("--rc", type=float, default=5.0)
    p.add_argument("--xe", type=float, default=60.0)
    p.add_argument("--L", type=float, default=2.7)
    p.add_argument("--deltamax", type=float, default=35.0)
    p.add_argument("--alatmax", type=float, default=3.0)
    p.add_argument("--tend", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--out", default="experiments/turn_band.png")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    cfg = SimulationConfig()
    band = Band(args.W, args.rc, args.xe, cfg.car)
    off = band.off_c if args.off is None else args.off
    print(f"band: radius {band.Rc - band.vmax:.2f}..{band.Rc - band.vmin:.2f} m (centre {band.Rc:.2f}), "
          f"v in [{band.vmin:.2f}, {band.vmax:.2f}], spawn off={off:.2f}")
    cases = [
        ("parked car, inner side", [Obstacle("inner", args.frac, "inner")]),
        ("parked car, middle", [Obstacle("middle", args.frac, "middle")]),
        ("parked car, outer side", [Obstacle("outer", args.frac, "outer")]),
        ("wide obstacle (4.5 m), middle", [Obstacle("wide", args.frac, "middle", length=4.5, width=4.5)]),
    ]
    polys = band.geo.edge_polylines()
    limits = band.limit_lines()
    runs, labels = [], []
    fig, ax = plt.subplots(2, 4, figsize=(22, 10))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ci, (name, obstacles) in enumerate(cases):
        r = simulate(off, obstacles, band, args, cfg)
        m = r["u"] <= band.larc + 60.0
        rm = {k: v[m] for k, v in r.items() if isinstance(v, np.ndarray)}
        runs.append(r)
        labels.append(name)
        c = colors[ci]
        a = ax[0, ci]
        for e in polys:
            a.plot(e[:, 0], e[:, 1], "k-", lw=2)
        for bl in limits:
            a.plot(bl[:, 0], bl[:, 1], "g-", lw=0.8)
        for ob in r["obs_polys"]:
            a.add_patch(plt.Polygon(ob, fc="0.5", ec="k"))
        a.plot(r["x"], r["y"], c=c)
        a.set(aspect="equal", title=name, xlim=(band.geo.xe - 20, band.geo.xc + band.geo.hw + 3),
              ylim=(-band.geo.hw - 2, band.geo.cc[1] + 20), xlabel="x [m]", ylabel="y [m]")
        ax[1, 0].plot(rm["t"], rm["s"], c=c, label=name)
        ax[1, 1].plot(rm["u"], rm["v"], c=c, label=f"{name} (v)")
        ax[1, 1].plot(rm["u"], rm["vdes"], c=c, ls=":", lw=1)
        ax[1, 2].plot(rm["u"], np.minimum(rm["obs_gap"], 10), c=c, label=name)
        ax[1, 3].plot(rm["u"], np.minimum(rm["clear"], 5), c=c, label=name)

        stopped = rm["s"][-1] < 0.1
        passed = rm["u"][-1] > band.larc + 10
        print(f"{name:>30}: {'PASSED' if passed else ('STOPPED' if stopped else 'stuck/slow')}, "
              f"collision={'YES' if rm['obs_gap'].min() < 0 else 'no'}, "
              f"min gap to obstacle={rm['obs_gap'].min():5.2f} m, min edge clearance={rm['clear'].min():5.2f} m, "
              f"max shift from vpref={np.abs(rm['vdes'] - rm['vpref']).max():4.2f} m, "
              f"min speed={rm['s'].min():4.2f} m/s, peak alat={np.abs(rm['alat']).max():4.2f}, "
              f"peak steer={np.degrees(np.abs(rm['delta'])).max():4.1f} deg")

    ax[1, 0].set(xlabel="t [s]", ylabel="[m/s]", title="speed")
    ax[1, 1].axhline(band.vmin, c="g", lw=0.8)
    ax[1, 1].axhline(band.vmax, c="g", lw=0.8)
    ax[1, 1].set(xlabel="u along band [m] (0 = arc entry)", ylabel="[m]",
                 title="lateral offset in band (solid v, dotted vdes; green = band limits)")
    ax[1, 2].axhline(0, c="r", lw=0.8)
    ax[1, 2].set(xlabel="u along band [m]", ylabel="[m]", title="gap to obstacle (<0 = collision)")
    ax[1, 3].axhline(0, c="r", lw=0.8)
    ax[1, 3].set(xlabel="u along band [m]", ylabel="[m]", title="clearance to road edges")
    for a in ax[1]:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    for a in ax[1, 1:]:
        a.axvspan(0, band.larc, color="0.9", zorder=0)
        a.set_xlim(-30, band.larc + 30)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")

    if not args.no_video:
        animate_runs(
            runs, labels, args.out.replace(".png", ".mp4"), path_xy=None, edges=polys,
            obstacles=[r["obs_polys"] for r in runs], bands=[limits] * len(runs),
            xlim=(band.geo.xe - 35, band.geo.xc + band.geo.hw + 5),
            ylim=(-band.geo.hw - 3, band.geo.cc[1] + 30),
            length=cfg.car.length, width=cfg.car.width,
            title="left turn in a turning band (green) with a parked obstacle (grey); red x = lookahead target",
        )


if __name__ == "__main__":
    main()
