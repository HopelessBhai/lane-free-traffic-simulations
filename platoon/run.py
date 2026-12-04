"""Controlled longitudinal platoon verification, using the production IAM kernels.

Run from the project root: uv run python platoon/run.py
Use --smoke for a short controlled check before the full experiment.
--data-only writes verified data/plot; --render-only renders saved verified data.

x is forward, y is left; speed v and bumper gap s are separate quantities.
Lateral positions are externally held. The leading vehicle is prescribed, with
speed ve and actual acceleration zero; subsequent accelerations are evaluated
front-to-back at each RK4 stage. All upstream vehicles participate in the force
minimum. The >2 m follower gap condition is checked, so push is inactive.
All cases start at equilibrium; disturbances are applied exactly at t=10 s.
No freely evolving lateral dynamics or string-stability claim is tested here.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iam.models.numpy_forces import (  # noqa: E402
    BMAX, acc_boundary_fixed_width, acc_free, acc_long_int,
)


@dataclass(frozen=True)
class Parameters:
    a: float = 2.0
    b: float = 2.0
    T: float = 1.5
    s0: float = 5.0
    v0: float = 11.0
    ve: float = 5.0
    length: float = 4.5
    width: float = 1.8
    road_width: float = 9.3
    edge_strength: float = 8.0
    edge_decay: float = 0.75
    edge_vref: float = 11.0
    lateral_decay: float = 0.2
    yref: float = 1.8
    gap_perturbation: float = 0.10
    speed_perturbation: float = 0.05
    lateral_displacement: float = 0.02
    perturbation_time: float = 10.0
    duration: float = 90.0
    dt: float = 0.04
    followers: int = 5


P = Parameters()


def edge_k(y):
    half = (P.road_width - P.width) / 2
    return P.edge_strength / P.edge_vref * (
        np.exp(-(half - np.asarray(y)) / P.edge_decay)
        + np.exp(-(half + np.asarray(y)) / P.edge_decay)
    )


def edge_kprime(y):
    half = (P.road_width - P.width) / 2
    return P.edge_strength / (P.edge_vref * P.edge_decay) * (
        np.exp(-(half-y) / P.edge_decay) - np.exp(-(half+y) / P.edge_decay)
    )


def free_scalar(v):
    return P.a * (1 - (v / P.v0)**4)


def equilibrium(y):
    available = free_scalar(P.ve) - edge_k(y) * P.ve
    if np.any(available <= 0):
        raise ValueError('No finite admissible moving equilibrium at this placement')
    return (P.s0 + P.T * P.ve) * np.sqrt(P.a / available)


def coefficients():
    s = float(equilibrium(P.yref))
    S = P.s0 + P.T * P.ve
    fv = -4*P.a*P.ve**3/P.v0**4 - 2*P.a*S*P.T/s**2 - edge_k(P.yref)
    fd = P.a*P.ve*S/(np.sqrt(P.a*P.b)*s**2)
    fs = 2*P.a*S**2/s**3
    return s, float(fv), float(fd), float(fs)


class Audit:
    """Check each nonlinear RK stage, including hypothetical intermediate states."""
    def __init__(self):
        self.minimum = {}
        self.max_reduced_force_error = 0.0
        self.evaluations = 0

    def require(self, name, value):
        margin = float(np.min(value))
        self.minimum[name] = min(self.minimum.get(name, float('inf')), margin)
        if not np.isfinite(margin) or margin <= 0:
            raise AssertionError(f'Local regime failed: {name} = {margin}')


def nonlinear(q, y, audit=None):
    """State q[n] = (bumper gap to predecessor, own longitudinal speed)."""
    n = len(q)
    gaps, speeds = q[:, 0], q[:, 1]
    x = np.r_[0., -np.cumsum(gaps + P.length)]
    v = np.r_[P.ve, speeds]
    yy = np.r_[P.yref, y]
    a = np.zeros(n+1)
    fill = lambda count, value: np.full(count, value, dtype=float)
    free = acc_free(speeds, fill(n, P.v0), fill(n, P.a), fill(n, P.v0))
    # Kernel y is positive right; our y is positive left. Negate only at this boundary.
    edge, _ = acc_boundary_fixed_width(
        -y, speeds, fill(n, P.width), P.road_width/2,
        P.edge_decay, P.edge_decay, P.edge_strength, 8.0, 20.0, P.edge_vref,
    )
    if audit is not None:
        audit.evaluations += 1
        audit.require('speed_above_zero_mps', speeds)
        audit.require('below_desired_speed_mps', P.v0-speeds)
        audit.require('gap_above_push_gate_m', gaps-2.)
        audit.require('gap_above_kernel_floor_m', gaps-0.1*P.s0)
        audit.require('edge_body_clearance_m', (P.road_width-P.width)/2-np.abs(yy))
        audit.require('equilibrium_available_accel_mps2', free_scalar(P.ve)-edge_k(y)*P.ve)
    for i in range(1, n+1):
        interaction = acc_long_int(
            x[:i]-x[i], yy[:i]-yy[i], fill(i, v[i]), v[:i], a[:i],
            fill(i, P.length), fill(i, P.width), fill(i, P.s0), fill(i, P.T),
            fill(i, P.a), fill(i, P.b), fill(i, P.v0), fill(i, P.v0), P.lateral_decay, .1,
        )
        selected = int(np.argmin(interaction))
        if selected != i-1:
            raise AssertionError(f'Leader selection changed for follower {i}: {selected}')
        a[i] = free[i-1] + interaction[selected] + edge[i-1]
        if audit is not None:
            gap = gaps[i-1]
            dv = v[i-1]-v[i]
            dynamic = v[i]*P.T-v[i]*dv/(2*np.sqrt(P.a*P.b))
            S = P.s0+dynamic
            Z = free[i-1]-P.a*(S/gap)**2
            al = a[i-1]
            if -v[i-1]*dv < -2*gap*al:
                C = v[i]**2*al/(v[i-1]**2-2*gap*al)
            else:
                C = al-max(-dv, 0.)**2/(2*max(gap, .1))
            C = min(C, P.a)
            audit.require('overlap_margin_m', P.width-abs(yy[i-1]-yy[i]))
            audit.require('positive_dynamic_gap_m', dynamic)
            audit.require('IDM_minus_CAH_mps2', Z-C)
            audit.require('interaction_cap_margin_mps2', Z-free[i-1]+BMAX)
            audit.require('total_acceleration_limit_margin_mps2', BMAX-abs(a[i]))
            if i > 1:
                audit.require('leader_selection_margin_mps2', interaction[:-1]-interaction[-1])
            audit.max_reduced_force_error = max(
                audit.max_reduced_force_error, abs(a[i]-(Z-edge_k(y[i-1])*v[i])))
    return np.column_stack((v[:-1]-v[1:], a[1:]))


def jacobian(n):
    _, fv, fd, fs = coefficients()
    J = np.zeros((2*n, 2*n))
    for i in range(n):
        J[2*i:2*i+2, 2*i:2*i+2] = [[0, -1], [fs, fv-fd]]
        if i:
            J[2*i, 2*i-1] = 1
            J[2*i+1, 2*i-1] = fd
    return J


def exponential(M):
    """Small dense exponential by scaled Taylor series and repeated squaring.

    Avoid eigendecomposing the defective repeated-root finite-platoon matrix.
    Pair propagation is additionally checked against its closed-form solution.
    """
    scale = max(0, int(np.ceil(np.log2(max(np.linalg.norm(M, np.inf), 1.)))))
    reduced = M / 2**scale
    result = term = np.eye(len(M))
    for k in range(1, 100):
        term = term @ reduced / k
        result = result + term
        if np.linalg.norm(term, np.inf) < 1e-17:
            break
    else:
        raise AssertionError('Matrix exponential failed to converge')
    for _ in range(scale):
        result = result @ result
    return result


def pair_exact(t, initial):
    A = jacobian(1)
    mu = np.trace(A)/2
    z = np.sqrt(complex(mu**2-np.linalg.det(A)))
    return np.array([
        (np.exp(mu*time)*(np.cosh(z*time)*np.eye(2)
         + (np.sinh(z*time)/z if abs(z)>1e-14 else time)*(A-mu*np.eye(2))) @ initial).real
        for time in t
    ])


def simulate(n=1, scale=1., displaced=False, combined=False, duration=None, dt=None):
    duration = P.duration if duration is None else duration
    dt = P.dt if dt is None else dt
    count = round(duration/dt)
    event = round(P.perturbation_time/dt)
    if not np.isclose(count*dt, duration) or not np.isclose(event*dt, P.perturbation_time):
        raise ValueError('Duration and perturbation time must align with the step grid')
    t = np.linspace(0, duration, count+1)
    se = coefficients()[0]
    ref = np.tile([se, P.ve], n)
    q = ref.reshape(n, 2).copy()
    y = np.full(n, P.yref)
    history = np.empty((count+1, n, 2))
    linear = np.zeros_like(history)
    y_history = np.empty((count+1, n))
    history[0] = q
    y_history[0] = y
    augmented = np.zeros((2*n+1, 2*n+1))
    augmented[:-1, :-1] = jacobian(n)
    propagator = exponential(augmented*dt)
    z = np.r_[np.zeros(2*n), 1.]
    audit = Audit()
    for k in range(count):
        # Integrate the interval with the current geometry/forcing. At t=10 the
        # event is applied after the previous interval, never smeared across RK stages.
        k1 = nonlinear(q, y, audit)
        k2 = nonlinear(q+dt*k1/2, y, audit)
        k3 = nonlinear(q+dt*k2/2, y, audit)
        k4 = nonlinear(q+dt*k3, y, audit)
        q = q+dt*(k1+2*k2+2*k3+k4)/6
        z = propagator @ z
        if k+1 == event:
            if displaced or combined:
                y[0] += scale*P.lateral_displacement
                augmented[1::2, -1] = -P.ve*edge_kprime(P.yref)*(y-P.yref)
                propagator = exponential(augmented*dt)
            if not displaced or combined:
                jump = scale*np.array([P.gap_perturbation, P.speed_perturbation])
                q[0] += jump
                z[:2] += jump
        history[k+1] = q
        linear[k+1] = z[:-1].reshape(n, 2)
        y_history[k+1] = y
    nonlinear(history[-1], y, audit)
    before = t < P.perturbation_time
    baseline_error = np.max(np.abs(history[before]-ref.reshape(n, 2)), axis=(0, 1))
    assert np.max(baseline_error) < 1e-10, baseline_error
    assert np.all(y_history[before] == P.yref)
    if n == 1 and not (displaced or combined):
        exact = np.zeros((len(t), 2))
        after = t >= P.perturbation_time
        exact[after] = pair_exact(t[after]-P.perturbation_time,
                                 scale*np.array([P.gap_perturbation, P.speed_perturbation]))
        assert np.max(np.abs(exact-linear[:, 0])) < 1e-11
    return dict(t=t, state=history, linear=linear, y=y, y_history=y_history,
                audit=audit, baseline_error=baseline_error)


def discrepancy(run):
    ref = np.array([coefficients()[0], P.ve])
    return np.max(np.abs(run['state']-ref-run['linear']), axis=(0, 1))


def verify_static():
    se, fv, fd, fs = coefficients()
    roots = np.roots([1, fd-fv, fs])
    assert np.all(roots.real < 0)
    errors = {}
    for n in [1, P.followers]:
        q = np.tile([se, P.ve], (n, 1))
        y = np.full(n, P.yref)
        residual = float(np.max(np.abs(nonlinear(q, y, Audit()))))
        assert residual < 1e-12
        h = 1e-5
        numerical = np.empty((2*n, 2*n))
        for j in range(2*n):
            plus, minus = q.copy().ravel(), q.copy().ravel()
            plus[j] += h
            minus[j] -= h
            numerical[:, j] = (nonlinear(plus.reshape(n, 2), y).ravel()
                               - nonlinear(minus.reshape(n, 2), y).ravel())/(2*h)
        err = float(np.max(np.abs(numerical-jacobian(n))))
        assert err < 2e-8
        errors[str(n)] = dict(force_residual_mps2=residual, max_jacobian_error=err)
    return dict(equilibrium_gap_m=se, K_per_s=float(edge_k(P.yref)),
                fv_per_s=fv, fdelta_per_s=fd, fs_per_s2=fs,
                roots_per_s=[dict(real=float(z.real), imag=float(z.imag)) for z in roots],
                static_checks=errors)


def summarize(name, run):
    exact_gaps = equilibrium(run['y'])
    final = run['state'][-1]
    return dict(case=name, followers=len(final),
                max_final_gap_error_m=float(np.max(abs(final[:, 0]-exact_gaps))),
                max_final_speed_error_mps=float(np.max(abs(final[:, 1]-P.ve))),
                max_linear_gap_error_m=float(discrepancy(run)[0]),
                max_linear_speed_error_mps=float(discrepancy(run)[1]),
                min_IDM_CAH_margin_mps2=run['audit'].minimum['IDM_minus_CAH_mps2'],
                max_pre_event_gap_error_m=float(run['baseline_error'][0]),
                max_pre_event_speed_error_mps=float(run['baseline_error'][1]))


def dashboard(runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    axes = axes.ravel()
    se = coefficients()[0]
    specifications = [
        [('Nonlinear ACC', runs['pair']['t'], runs['pair']['state'][:, 0, 0]-se, '-'),
         ('Linear prediction', runs['pair']['t'], runs['pair']['linear'][:, 0, 0], '--')],
        [('Nonlinear ACC', runs['pair']['t'], runs['pair']['state'][:, 0, 1]-P.ve, '-'),
         ('Linear prediction', runs['pair']['t'], runs['pair']['linear'][:, 0, 1], '--')],
        [('Nonlinear ACC', runs['combined']['t'], runs['combined']['state'][:, 0, 0]-se, '-'),
         ('Affine prediction', runs['combined']['t'], runs['combined']['linear'][:, 0, 0], '--')],
        [('Nonlinear ACC', runs['combined']['t'], runs['combined']['state'][:, 0, 1]-P.ve, '-'),
         ('Affine prediction', runs['combined']['t'], runs['combined']['linear'][:, 0, 1], '--')],
    ]
    titles = ['Gap + speed perturbation: gap stability', 'Gap + speed perturbation: speed stability',
              'Gap + speed + lateral perturbation: gap stability',
              'Gap + speed + lateral perturbation: speed stability']
    labels = ['Gap perturbation [m]', 'Speed perturbation [m/s]',
              'Gap perturbation [m]', 'Speed perturbation [m/s]']
    artists = []
    for i, (ax, specs) in enumerate(zip(axes, specifications)):
        for label, t, data, style in specs:
            line, = ax.plot(t, data, style, label=label, lw=1.7)
            artists.append((line, t, data))
        ax.axhline(0, color='0.6', lw=.7)
        ax.axvline(P.perturbation_time, color='0.4', lw=1, ls=':')
        ax.text(P.perturbation_time+.7, .97, 'perturbation',
                transform=ax.get_xaxis_transform(), va='top', fontsize=8, color='0.35',
                bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1))
        ax.set(xlabel='Time [s]', ylabel=labels[i], title=titles[i], xlim=(0, P.duration))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, loc='upper right')
    shifted = float(equilibrium(P.yref+P.lateral_displacement)-se)
    equilibrium_line, = axes[2].plot(
        runs['combined']['t'], np.where(runs['combined']['t'] >= P.perturbation_time, shifted, 0.),
        color='black', ls=':', label='Exact nonlinear equilibrium')
    artists.append((equilibrium_line, runs['combined']['t'],
                    np.where(runs['combined']['t'] >= P.perturbation_time, shifted, 0.)))
    axes[2].legend(fontsize=8, loc='lower right')
    fig.suptitle('Longitudinal platoon stability | nonlinear IAM kernels vs linear prediction\n'
                 'Equilibrium for 10 s; perturbation at t = 10 s; externally held y; active edges', fontsize=12)
    return fig, artists


def save_outputs(out, runs, report, video=True):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'trajectories.npz', **{
        f'{name}_{key}': run[key]
        for name, run in runs.items() for key in ['t', 'state', 'linear', 'y', 'y_history']
    })
    report['cases'] = [summarize(name, run) for name, run in runs.items()]
    report['regime_audits'] = {name: dict(minimum_margins=run['audit'].minimum,
        max_reduced_force_error=run['audit'].max_reduced_force_error,
        evaluations=run['audit'].evaluations) for name, run in runs.items()}
    report['parameters'] = asdict(P)
    report['scope'] = ('Prescribed speed front vehicle; held lateral positions; full production '
                       'ACC and edge kernels; actual predecessor accelerations at every RK stage; '
                       'minimum across all upstream vehicles; gaps >2m; RK4 continuous-time experiment.')
    report['command'] = 'uv run python platoon/run.py'
    report['sha256'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__), ROOT/'iam/models/numpy_forces.py']}
    (out/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(report['cases'][0]))
        writer.writeheader()
        writer.writerows(report['cases'])
    render(out, runs, video)


def render(out, runs, video=True):
    fig, artists = dashboard(runs)
    fig.savefig(out/'platoon_stability.png', dpi=180)
    if video:
        from matplotlib.animation import FFMpegWriter
        fig.set_layout_engine('none')  # Keep the checked static layout during animation.
        writer = FFMpegWriter(fps=20, codec='libx264', extra_args=[
            '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p'])
        stamp = fig.text(.5, .49, '', ha='center', fontsize=9)
        # Four panels show the recorded simulation dynamics, played at 4x speed.
        with writer.saving(fig, str(out/'platoon_stability.mp4'), dpi=100):
            for time in np.linspace(0, P.duration, int(P.duration*5)+1):
                for line, t, data in artists:
                    stop = np.searchsorted(t, time, side='right')
                    line.set_data(t[:stop], data[:stop])
                phase = 'equilibrium' if time < P.perturbation_time else 'after perturbation'
                stamp.set_text(f't = {time:5.1f} s | {phase} (4x playback)')
                writer.grab_frame()
    import matplotlib.pyplot as plt
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--data-only', action='store_true')
    mode.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    out = ROOT/'results'/'platoon'
    if args.render_only:
        saved = json.loads((out/'validation.json').read_text())
        assert saved['status'] == 'PASS' and saved['parameters'] == asdict(P)
        for name, digest in saved['sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
        with np.load(out/'trajectories.npz') as data:
            runs = {row['case']: {key: data[row['case']+'_'+key]
                    for key in ['t', 'state', 'linear', 'y']} for row in saved['cases']}
        render(out, runs)
        print('Saved verified-data plot and combined video', flush=True)
        return
    report = verify_static()
    print('Static equilibrium/Jacobian checks passed:', report, flush=True)
    if args.smoke:
        for kwargs in [{}, dict(displaced=True), dict(combined=True), dict(n=P.followers)]:
            run = simulate(**kwargs, duration=P.perturbation_time+.4)
            print('Controlled smoke:', summarize('smoke', run), flush=True)
        return
    runs = {}
    # Validate the pair before extending the simulation to a finite platoon.
    for name, kwargs in [('equilibrium', dict(scale=0.)), ('pair', {}),
                         ('lateral', dict(displaced=True)), ('combined', dict(combined=True)),
                         ('platoon', dict(n=P.followers))]:
        runs[name] = simulate(**kwargs)
        row = summarize(name, runs[name])
        assert row['max_final_gap_error_m'] < 1e-7, row
        assert row['max_final_speed_error_mps'] < 1e-7, row
        print('Completed:', row, flush=True)
    # Batch verification: half-amplitude and half/quarter-step checks need no separate video.
    refinement = {}
    for name, kwargs in [('pair', {}), ('lateral', dict(displaced=True)),
                         ('combined', dict(combined=True)), ('platoon', dict(n=P.followers))]:
        fine = simulate(dt=P.dt/2, **kwargs)
        difference = np.max(abs(runs[name]['state']-fine['state'][::2]), axis=(0, 1))
        assert max(difference) < 1e-7
        entry = dict(dt_vs_half_dt_gap_m=float(difference[0]),
                     dt_vs_half_dt_speed_mps=float(difference[1]))
        if name == 'pair':
            finer = simulate(dt=P.dt/4)
            diff2 = np.max(abs(fine['state']-finer['state'][::2]), axis=(0, 1))
            ratio = difference/diff2
            assert np.all((ratio > 10) & (ratio < 22)), ratio
            entry['RK4_step_error_ratios'] = ratio.tolist()
        if name != 'platoon':
            half = simulate(scale=.5, **kwargs)
            ratio = discrepancy(runs[name])/discrepancy(half)
            assert np.all((ratio > 3.6) & (ratio < 4.4)), ratio
            entry['nonlinear_linear_error_ratios_full_to_half_amplitude'] = ratio.tolist()
        refinement[name] = entry
        print('Refinement:', name, entry, flush=True)
    report['refinement'] = refinement
    se, _, _, fs = coefficients()
    predicted_shift = P.ve*edge_kprime(P.yref)*P.lateral_displacement/fs
    exact_shift = float(equilibrium(P.yref+P.lateral_displacement)-se)
    half_shift = float(equilibrium(P.yref+P.lateral_displacement/2)-se)
    ratio = abs(exact_shift-predicted_shift)/abs(half_shift-predicted_shift/2)
    assert 3.8 < ratio < 4.2
    report['lateral_spacing'] = dict(affine_shift_m=float(predicted_shift),
        exact_shift_m=exact_shift, quadratic_remainder_ratio=ratio)
    report['status'] = 'PASS'
    print('All numerical verification checks passed. Rendering outputs...', flush=True)
    save_outputs(out, runs, report, video=not args.data_only)
    print('Saved verified results to results/platoon', flush=True)


if __name__ == '__main__':
    main()
