"""Single vehicle left turn at a 4-way intersection: pure pursuit + bicycle + IAM road-edge forces.

Geometry (roads of width W):
  approach road along +x, centerline y = 0, edges y = +-W/2, ending at the junction box
  exit road along +y, centerline x = xc, edges x = xc +- W/2, starting at the junction box
  inside the box only the inner corner curb exists: quarter circle radius rc, centre cc
  reference path: lane at distance `off` from the inner edge, arc concentric with the curb (R = rc + off)

Edge force per edge (IAM acc_boundary_fixed_width, sy = clearance of the nearest car-body corner):
  alat_e = acc_lat_b_ref * alpha_lat(sy) * (0.2 + 0.8 s / v0max) * inward normal
  alpha_lat = exp(-sy / s0y_lat_b) if sy > 0 else 1 - sy / s0y_lat_b
  abrake    = -acc_long_b_ref * sum(alpha_long) * s / v0max,  alpha_long = exp(-sy / s0y_b) or 1
  abnd (global vector, |.| <= acc_lat_b_max) -> afwd += abnd.f + abrake,  alat_b = abnd.n
Steering: k = clip(2 sin(alpha)/Ld, +-alatmax/s^2) + alat_b/s^2,  delta = clip(atan(L k), +-deltamax)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from animate import animate_runs, car_corners
from iam.core.config import SimulationConfig
from iam.models.numpy_forces import acc_free

DS = 0.05


def wrap(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class Geometry:
    """off = starting-lane distance from the inner edge, clamped to [spawn_min, W - spawn_min]
    (spawn_min = car half width + margin). The arc/exit lane uses off_arc = off clamped to
    [dmin_in, W - dmin_out]; the approach shifts from off to off_arc over ltr metres.
    min_offset=False disables both clamps."""

    W: float
    rc: float
    off: float
    xe: float
    min_offset: bool = True
    margin: float = 0.5
    ltr: float = 20.0
    car_len: float = 4.5
    car_wid: float = 2.0
    east_arm: bool = False

    def __post_init__(self) -> None:
        hw = 0.5 * self.W
        self.hw = hw
        self.xc = self.xe + hw + self.rc
        self.cc = np.array([self.xe, hw + self.rc])
        half_w, half_l = 0.5 * self.car_wid, 0.5 * self.car_len
        self.dmin_in = half_w + self.margin
        r_out = self.rc + self.W - self.dmin_in
        corner_extra = np.hypot(r_out + half_w, half_l) - (r_out + half_w)
        self.dmin_out = half_w + corner_extra + self.margin
        self.spawn_min = half_w + self.margin
        self.off_requested = self.off
        if self.min_offset:
            self.off = float(np.clip(self.off, self.spawn_min, self.W - self.spawn_min))
            self.off_arc = float(np.clip(self.off, self.dmin_in, self.W - self.dmin_out))
        else:
            self.off_arc = self.off
        self.R = self.rc + self.off_arc
        self.ya = hw - self.off
        self.ya_arc = hw - self.off_arc
        self.xb = self.xc - hw + self.off_arc

    def edges(self, far: float = 200.0) -> list[dict]:
        hw, xc, cc, rc = self.hw, self.xc, self.cc, self.rc
        out = [
            dict(kind="line", name="approach left (inner)", p0=np.array([0.0, hw]), t=np.array([1.0, 0.0]),
                 ext=(-far, cc[0]), n=np.array([0.0, -1.0])),
            dict(kind="arc", name="inner curb", c=cc, r=rc, ang=(-0.5 * np.pi, 0.0)),
            dict(kind="line", name="exit left (inner)", p0=np.array([xc - hw, 0.0]), t=np.array([0.0, 1.0]),
                 ext=(cc[1], far), n=np.array([1.0, 0.0])),
            dict(kind="line", name="approach right (outer)", p0=np.array([0.0, -hw]), t=np.array([1.0, 0.0]),
                 ext=(-far, xc - hw), n=np.array([0.0, 1.0])),
        ]
        if not self.east_arm:
            out.append(dict(kind="line", name="exit right (outer)", p0=np.array([xc + hw, 0.0]),
                            t=np.array([0.0, 1.0]), ext=(hw, far), n=np.array([-1.0, 0.0])))
            return out
        ne = np.array([xc + hw + rc, hw + rc])
        out += [
            dict(kind="line", name="exit right (outer)", p0=np.array([xc + hw, 0.0]), t=np.array([0.0, 1.0]),
                 ext=(ne[1], far), n=np.array([-1.0, 0.0])),
            dict(kind="arc", name="NE curb", c=ne, r=rc, ang=(-np.pi, -0.5 * np.pi)),
            dict(kind="line", name="east left", p0=np.array([0.0, hw]), t=np.array([1.0, 0.0]),
                 ext=(ne[0], xc + hw + far), n=np.array([0.0, -1.0])),
            dict(kind="line", name="east right", p0=np.array([0.0, -hw]), t=np.array([1.0, 0.0]),
                 ext=(xc + hw, xc + hw + far), n=np.array([0.0, 1.0])),
        ]
        return out

    def edge_polylines(self) -> list[np.ndarray]:
        out = []
        for e in self.edges(far=150.0):
            if e["kind"] == "line":
                a, b = e["ext"]
                out.append(np.array([e["p0"] + max(a, -5.0) * e["t"], e["p0"] + b * e["t"]]))
            else:
                th = np.linspace(*e["ang"], 50)
                out.append(e["c"] + e["r"] * np.c_[np.cos(th), np.sin(th)])
        return out

    def path(self, l_after: float = 150.0):
        larc = 0.5 * np.pi * self.R
        sig = np.arange(-self.xe, larc + l_after, DS)
        pts = np.zeros((sig.size, 2))
        tan = np.zeros((sig.size, 2))
        pre, arc, post = sig < 0, (sig >= 0) & (sig <= larc), sig > larc
        sp = sig[pre]
        blend = np.where(sp < -self.ltr, 1.0, 0.5 * (1.0 - np.cos(np.pi * np.clip(-sp / self.ltr, 0, 1))))
        y_pre = self.ya_arc + (self.ya - self.ya_arc) * blend
        pts[pre] = np.c_[self.xe + sp, y_pre]
        dy = np.gradient(y_pre, DS) if pre.sum() > 1 else np.zeros(pre.sum())
        tan[pre] = np.c_[np.ones(pre.sum()), dy] / np.hypot(1.0, dy)[:, None]
        phi = sig[arc] / self.R
        pts[arc] = self.cc + self.R * np.c_[np.sin(phi), -np.cos(phi)]
        tan[arc] = np.c_[np.cos(phi), np.sin(phi)]
        pts[post] = np.c_[np.full(post.sum(), self.xb), self.cc[1] + (sig[post] - larc)]
        tan[post] = [0.0, 1.0]
        return sig, pts, tan, larc


def edge_clearance(e: dict, corners: np.ndarray, center: np.ndarray):
    """Min signed clearance (+ inside road) of car corners to edge, and inward normal; None if not facing."""
    if e["kind"] == "line":
        rel = corners - e["p0"]
        proj = rel @ e["t"]
        ok = (proj >= e["ext"][0]) & (proj <= e["ext"][1])
        if not ok.any():
            return None
        return float((rel[ok] @ e["n"]).min()), e["n"]
    rel = corners - e["c"]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    ok = (ang >= e["ang"][0]) & (ang <= e["ang"][1])
    if not ok.any():
        return None
    d = np.hypot(rel[ok, 0], rel[ok, 1]) - e["r"]
    nrm = center - e["c"]
    return float(d.min()), nrm / max(np.linalg.norm(nrm), 1e-6)


def boundary(edges, x, y, h, s, car, cfg):
    corners = car_corners(x, y, h, car.length, car.width)
    center = np.array([x, y])
    vec = np.zeros(2)
    abrake = 0.0
    clear = np.inf
    for e in edges:
        r = edge_clearance(e, corners, center)
        if r is None:
            continue
        sy, nrm = r
        clear = min(clear, sy)
        a_lat = np.exp(-sy / cfg.s0y_lat_b) if sy > 0 else 1.0 - sy / cfg.s0y_lat_b
        a_long = np.exp(-sy / cfg.s0y_b) if sy > 0 else 1.0
        vec += cfg.glob_acc_lat_b_ref * a_lat * (0.2 + 0.8 * s / cfg.v0max) * nrm
        abrake -= cfg.glob_acc_long_b_ref * a_long * s / cfg.v0max
    mag = np.linalg.norm(vec)
    if mag > cfg.glob_acc_lat_b_max:
        vec *= cfg.glob_acc_lat_b_max / mag
    return vec, abrake, clear


def simulate(tL: float, args, geo: Geometry, cfg) -> dict[str, np.ndarray]:
    car = cfg.car
    sig, pts, tan, larc = geo.path()
    edges = geo.edges()
    n = int(args.tend / args.dt) + 1
    dt = args.dt
    keys = ("t", "x", "y", "h", "s", "delta", "alat", "alat_b", "afwd", "sigma", "cte", "tx", "ty", "clear")
    out = {k: np.zeros(n) for k in keys}
    x, y, h, s = 0.0, geo.ya, 0.0, args.vinit
    vturn = np.sqrt(args.alatmax * geo.R)
    deltamax = np.radians(args.deltamax)
    one = lambda v: np.array([v], dtype=np.float64)
    j = 0
    for i in range(n):
        lo, hi = max(0, j - 200), min(sig.size, j + 400)
        j = lo + int(np.argmin(np.hypot(pts[lo:hi, 0] - x, pts[lo:hi, 1] - y)))
        sigma = sig[j]
        off = np.array([x, y]) - pts[j]
        cte = tan[j, 0] * off[1] - tan[j, 1] * off[0]

        ld = max(args.ldmin, tL * s)
        jt = min(sig.size - 1, j + int(round(ld / DS)))
        hdes = np.arctan2(pts[jt, 1] - y, pts[jt, 0] - x)
        s_eff = max(s, 0.1)
        k_pp = np.clip(2.0 * np.sin(wrap(hdes - h)) / ld, -args.alatmax / s_eff**2, args.alatmax / s_eff**2)

        f = np.array([np.cos(h), np.sin(h)])
        nrm = np.array([-np.sin(h), np.cos(h)])
        vec, abrake, clear = boundary(edges, x, y, h, s, car, cfg)
        alat_b = float(vec @ nrm)
        k = k_pp + alat_b / s_eff**2
        delta = np.clip(np.arctan(args.L * k), -deltamax, deltamax)
        dhdt = s * np.tan(delta) / args.L

        if sigma < 0:
            afwd = acc_free(one(s), one(car.v0), one(car.a), one(car.v0))[0]
            if s > vturn:
                bneed = (s**2 - vturn**2) / (2.0 * max(-sigma, 0.5))
                afwd -= car.b * (bneed / car.b) ** 2
        elif sigma <= larc:
            afwd = acc_free(one(s), one(vturn), one(car.a), one(vturn))[0]
        else:
            afwd = acc_free(one(s), one(car.v0), one(car.a), one(car.v0))[0]
        afwd = max(afwd + float(vec @ f) + abrake, -9.0)

        for key, val in (("t", i * dt), ("x", x), ("y", y), ("h", h), ("s", s), ("delta", delta),
                         ("alat", s * dhdt), ("alat_b", alat_b), ("afwd", afwd), ("sigma", sigma),
                         ("cte", cte), ("tx", pts[jt, 0]), ("ty", pts[jt, 1]), ("clear", clear)):
            out[key][i] = val

        x += s * np.cos(h) * dt
        y += s * np.sin(h) * dt
        h += dhdt * dt
        s = max(0.0, s + afwd * dt)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tL", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    p.add_argument("--ldmin", type=float, default=3.0)
    p.add_argument("--vinit", type=float, default=11.0)
    p.add_argument("--W", type=float, default=9.3, help="road width [m]")
    p.add_argument("--rc", type=float, default=5.0, help="inner curb radius [m]")
    p.add_argument("--offs", type=float, nargs="+", default=None,
                   help="spawn lane distances from inner edge [m]; default: random per run")
    p.add_argument("--n-spawn", type=int, default=None,
                   help="use N equally spaced spawn spots across the allowed spawn range")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-min-offset", action="store_true",
                   help="disable spawn and arc min distance from both edges")
    p.add_argument("--path-margin", type=float, default=0.5, help="extra clearance for min offset [m]")
    p.add_argument("--separate-videos", action="store_true", help="one mp4 per run")
    p.add_argument("--ltr", type=float, default=20.0, help="lane-shift length before the arc [m]")
    p.add_argument("--xe", type=float, default=60.0, help="arc entry x [m]")
    p.add_argument("--L", type=float, default=2.7)
    p.add_argument("--deltamax", type=float, default=35.0)
    p.add_argument("--alatmax", type=float, default=3.0)
    p.add_argument("--tend", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--out", default="experiments/turn_road.png")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    cfg = SimulationConfig()
    mk = lambda o: Geometry(args.W, args.rc, o, args.xe, min_offset=not args.no_min_offset,
                            margin=args.path_margin, ltr=args.ltr,
                            car_len=cfg.car.length, car_wid=cfg.car.width)
    ref = mk(0.5 * args.W)
    lo, hi = (ref.spawn_min, args.W - ref.spawn_min) if not args.no_min_offset else (0.0, args.W)
    if args.n_spawn:
        offs = list(np.linspace(lo, hi, args.n_spawn))
    elif args.offs:
        offs = args.offs
    else:
        rng = np.random.default_rng(args.seed)
        offs = [float(rng.uniform(lo, hi)) for _ in args.tL]
    tLs = args.tL * len(offs) if len(args.tL) == 1 else args.tL
    if len(tLs) != len(offs):
        raise SystemExit("need one tL, or as many tL values as spawn offsets")
    geos = [mk(o) for o in offs]
    geo = geos[0]
    polys = geo.edge_polylines()

    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    ax_tr, ax_cl, ax_s = ax[0]
    ax_c, ax_al, ax_d = ax[1]
    for e in polys:
        ax_tr.plot(e[:, 0], e[:, 1], "k-", lw=2)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    runs, labels, paths, larcs = [], [], [], []
    for ci, (tL, g) in enumerate(zip(tLs, geos)):
        c = colors[ci % len(colors)]
        _, pts, _, larc = g.path()
        paths.append(pts)
        larcs.append(larc)
        vturn = np.sqrt(args.alatmax * g.R)
        ax_tr.plot(pts[:, 0], pts[:, 1], c=c, ls="--", lw=0.8, alpha=0.6)
        r = simulate(tL, args, g, cfg)
        lbl = f"tL={tL:g}s, off={g.off:.2f}" + (f"->{g.off_arc:.2f}" if g.off_arc != g.off else "")
        runs.append(r)
        labels.append(f"{lbl} m, R={g.R:.2f} m")
        ax_tr.plot(r["x"], r["y"], c=c, label=lbl)
        for a, key in ((ax_cl, "clear"), (ax_s, "s"), (ax_c, "cte"), (ax_al, "alat_b")):
            a.plot(r["sigma"], r[key], c=c, label=lbl)
        ax_d.plot(r["sigma"], np.degrees(r["delta"]), c=c, label=lbl)

        m = r["sigma"] <= larc + 60.0
        print(f"{lbl}: R={g.R:.2f}, vturn={vturn:.2f} | min clearance={r['clear'][m].min():5.2f} m, "
              f"peak edge push={np.abs(r['alat_b'][m]).max():5.2f} m/s2, "
              f"peak steer={np.degrees(np.abs(r['delta'][m])).max():5.1f} deg, "
              f"peak alat={np.abs(r['alat'][m]).max():5.2f}, "
              f"cte in/out={r['cte'][m].max():.2f}/{-r['cte'][m].min():.2f} m")

    ax_tr.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", xlim=(geo.xe - 25, geo.xc + geo.hw + 5),
              ylim=(-geo.hw - 3, geo.cc[1] + 25),
              title="trajectory (solid = car, dashed = own path)")
    for a in (ax_cl, ax_s, ax_c, ax_al, ax_d):
        a.axvline(0, c="0.5", lw=0.8)
        a.set_xlim(-40, max(larcs) + 30)
        a.set_xlabel("progress along own path [m] (0 = arc entry)")
    ax_cl.axhline(0, c="r", lw=0.8)
    ax_cl.set(ylabel="[m]", title="min body clearance to nearest edge (<0 = on curb)", ylim=(-1, 4))
    ax_s.set(ylabel="[m/s]", title="speed")
    ax_c.axhline(0, c="k", lw=0.8)
    ax_c.set(ylabel="[m]", title="offset from path (+ = inside)")
    ax_al.set(ylabel="[m/s2]", title="edge push along car lateral (alat_b)")
    ax_d.set(ylabel="[deg]", title="steering angle")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out}")

    if not args.no_video:
        view = dict(edges=polys, xlim=(geo.xe - 40, geo.xc + geo.hw + 5),
                    ylim=(-geo.hw - 3, geo.cc[1] + 30), length=cfg.car.length, width=cfg.car.width)
        title = f"left turn at intersection, W={args.W:g} m, curb R={args.rc:g} m (red x = lookahead target)"
        if args.separate_videos:
            for k, (r, lbl, pth, g) in enumerate(zip(runs, labels, paths, geos), start=1):
                animate_runs([r], [lbl], args.out.replace(".png", f"_{k}_off{g.off:.2f}.mp4"),
                             path_xy=pth, title=title, **view)
        else:
            animate_runs(runs, labels, args.out.replace(".png", ".mp4"), path_xy=paths, title=title, **view)


if __name__ == "__main__":
    main()
