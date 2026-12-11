"""Regression cases for the active turning experiment (no historical scripts changed)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import traffic_full as traffic
from iam.core.config import SimulationConfig


from turning_audit import arguments, quiet_config


class TurningRegressions(unittest.TestCase):
    def test_edge_response_changes_plan_with_pursuit_only_heading(self):
        cfg = quiet_config()
        band = traffic.Band(9.3, 5, 200, cfg.car)
        fleet = [(traffic.CAR, 100.0, 9.3 / 2 - band.off_c, 5.0, True)]
        for sign in (-1.0, 1.0):
            with self.subTest(sign=sign), \
                    patch.object(traffic, 'initial_fleet', return_value=fleet), \
                    patch.object(traffic, 'boundary2', return_value=(
                        np.array([2.0, 0.0]), -0.5, np.array([0.0, sign]))) as edge, \
                    patch.object(traffic, 'acc_free', side_effect=lambda v, *unused: np.zeros_like(v)):
                run = traffic.simulate(0.1, 0, arguments(tend=0.05), cfg, 1)
                planned = 0.05 * sign
                self.assertAlmostEqual(run['VD'][0, 0], planned, places=12)
                # Target is 3 m along the straight reference, shifted by the new plan.
                expected_heading = 0.05 * 5 * 2 * np.sin(np.arctan2(planned, 3.0)) / 3.0
                self.assertAlmostEqual(run['H'][1, 0], expected_heading, places=12)
                self.assertAlmostEqual(run['A'][0, 0], 1.5, places=12)
                self.assertEqual(edge.call_count, len(run['t']))

    def test_edge_has_no_heading_bypass_when_response_to_plan_is_zero(self):
        cfg = quiet_config()
        cfg.tau_lat_ovm = 0.0
        band = traffic.Band(9.3, 5, 200, cfg.car)
        fleet = [(traffic.CAR, 100.0, 9.3 / 2 - band.off_c, 5.0, True)]
        with patch.object(traffic, 'initial_fleet', return_value=fleet), \
                patch.object(traffic, 'boundary2', return_value=(
                    np.zeros(2), 0.0, np.array([0.0, 1.0]))):
            run = traffic.simulate(0.1, 0, arguments(tend=0.05), cfg, 1)
        np.testing.assert_allclose(run['VD'][:, 0], 0, atol=1e-12)
        np.testing.assert_allclose(run['H'][:, 0], 0, atol=1e-12)
        self.assertEqual(run['m']['edge_route'], 'front_heading_normal_to_response')
        self.assertFalse(run['m']['direct_edge_curvature'])

    def test_projection_keeps_upstream_separation(self):
        band = traffic.Band(9.3, 5, 200, SimulationConfig().car)
        u, _, _, _ = traffic.project(band, np.array([[-4.5, 0.0], [-1.0, 0.0]]))
        np.testing.assert_allclose(u, [-204.5, -201.0])
        self.assertAlmostEqual(u[1] - u[0], 3.5)

    def test_bike_exclusion_is_invariant_along_turn(self):
        band = traffic.Band(9.3, 5, 200, SimulationConfig().bike)
        points = np.array([band.place(u, 0.0)[0] for u in [-10, band.larc / 2, band.larc + 20]])
        _, v, _, _ = traffic.project(band, points)
        tweak = traffic.bike_edge_tweak(band.off_c - v - 0.35)
        np.testing.assert_allclose(tweak, np.full(3, tweak[0]), rtol=0.001)
        self.assertLess(np.max(np.abs(tweak)), 0.01)

    def test_slow_leader_braking_uses_actual_lateral_separation(self):
        fleet = [(traffic.CAR, 100.0, 0.0, 5.0, True),
                 (traffic.CAR, 112.0, 0.0, 0.0, False)]
        with patch.object(traffic, 'initial_fleet', return_value=fleet), \
                patch.object(traffic, 'long_int_force', wraps=traffic.long_int_force) as force:
            run = traffic.simulate(0.1, 0.0, arguments(tend=0.1), quiet_config(), 1)
        band = run['band']
        self.assertEqual(force.call_count, len(run['t']))
        for frame, call in enumerate(force.call_args_list):
            positions = np.c_[run['X'][frame], run['Y'][frame]]
            _, lateral, _, _ = traffic.project(band, positions)
            np.testing.assert_allclose(call.args[1], [lateral[1] - lateral[0]], atol=1e-12)
            if frame == 0:
                # The plan moves before the body, exercising the removed exception.
                self.assertGreater(abs(run['VD'][frame, 0] - lateral[0]), 0.001)

    def test_approach_braking_keeps_free_term_and_total_floor(self):
        cfg = quiet_config()
        band = traffic.Band(9.3, 5.0, 200.0, cfg.car)
        lateral = 9.3 / 2 - band.off_c
        target_sq = 3.0 * band.Rc
        # Far, above comfortable b, assembled -9 floor, and below target.
        for distance, speed in ((20.0, 8.0), (5.0, 8.0), (0.5, 8.0), (20.0, 2.0)):
            penalty = max(0.0, (speed**2 - target_sq) / (2 * distance))
            with self.subTest(distance=distance, speed=speed):
                fleet = [(traffic.CAR, 200.0 - distance, lateral, speed, True)]
                with patch.object(traffic, 'initial_fleet', return_value=fleet), \
                        patch.object(traffic, 'boundary2', return_value=(np.zeros(2), 0.0, np.zeros(2))), \
                        patch.object(traffic, 'acc_free', side_effect=lambda v, *args: np.ones_like(v)):
                    run = traffic.simulate(0.1, 0.0, arguments(tend=0.05), cfg, 1)
                # A free acceleration of +1 remains in the assembled speed equation.
                self.assertAlmostEqual(run['A'][0, 0], max(1.0 - penalty, -9.0), places=10)
                self.assertEqual(run['m']['events'], 0)

    def test_turning_bike_completes_exit(self):
        fleet = [(traffic.CAR, 100.0, 0.0, 11.0, True),
                 (traffic.BIKE, 140.0, -3.1, 13.0, False)]
        with patch.object(traffic, 'initial_fleet', return_value=fleet):
            run = traffic.simulate(0.1, 0.0, arguments(turn_veh_frac=1.0), quiet_config(), 1)
        self.assertEqual(run['m']['n_turned'], 2)
        self.assertGreater(np.nanmax(run['Y'][:, 1]), 60.0)
        self.assertTrue(np.all(np.isfinite(run['S'][np.isfinite(run['X'])])))
        self.assertEqual(run['m']['events'], 0)
        band = traffic.Band(9.3, 5, 200, SimulationConfig().bike)
        on_exit = run['Y'][:, 1] > 30
        self.assertGreater(np.min(run['VD'][on_exit, 1]), band.vmin + 0.5)

    def test_inflow_has_no_demand_at_t_zero_or_extra_interval(self):
        run = traffic.simulate(0, 1.0, arguments(tend=1.0), quiet_config(), 1)
        self.assertEqual(run['m']['n_in'], 1)
        self.assertTrue(np.isnan(run['X'][0, 1]))
        self.assertEqual(run['m']['q_in'], 1.0)
        # q=1 / 1.05 used to admit a whole vehicle after counting 21 intervals.
        run = traffic.simulate(0, 1.0 / 1.05, arguments(tend=1.0), quiet_config(), 1)
        self.assertEqual(run['m']['n_in'], 0)

    def test_empty_domain_after_tracked_turner_exits(self):
        run = traffic.simulate(0, 0, arguments(tend=40), quiet_config(), 1)
        self.assertTrue(np.all(np.isnan(run['X'][-1])))
        self.assertEqual(run['m']['n_turned'], 1)

    def test_invalid_flow_window_rejected(self):
        with self.assertRaises(ValueError):
            traffic.simulate(0, 0, arguments(tend=1, t_warm=1), quiet_config(), 1)

    def test_video_falls_back_when_density_selection_is_empty(self):
        run = traffic.simulate(0.05, 0, arguments(tend=0.2), quiet_config(), 1)
        with tempfile.TemporaryDirectory() as directory:
            argv = ['traffic_full.py', '--ks', '0.05', '--out', f'{directory}/audit.png']
            with patch.object(sys, 'argv', argv), patch.object(traffic, 'ProcessPoolExecutor') as pool, \
                    patch.object(traffic, 'animate_traffic') as render:
                pool.return_value.__enter__.return_value.map.return_value = [run, run]
                traffic.main()
                self.assertEqual(len(render.call_args.args[0]), 1)


if __name__ == '__main__':
    unittest.main()
