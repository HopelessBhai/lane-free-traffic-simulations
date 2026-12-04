"""Analytic regression checks for dataset validation integrity."""
import unittest
from unittest.mock import patch

import numpy as np

from corridors.compare_pneuma import EntryEvent, _try_inject, estimate_entry_schedule
from corridors.metrics import edie_fd, leader_gaps_with_speed
from corridors.pneuma import Corridor, Track, _track_heading, extract_corridor_points
from iam.core.config import SimulationConfig
from iam.core.fleet import TYPE_CAR, TYPE_TRUCK, VehicleFleet
from iam.core.road import Road


class IntegrityTests(unittest.TestCase):
    def test_pca_direction(self):
        x = np.arange(20.0)
        h, _ = _track_heading(x, x * 0)
        hr, _ = _track_heading(x[::-1], x * 0)
        self.assertGreater(np.cos(h), .99)
        self.assertLess(np.cos(hr), -.99)

    def test_opposing_traffic_excluded(self):
        t = np.arange(20) * .04
        lon = np.arange(20) * .4 / 111320.
        tracks = [Track(i, 'car', t, t*0, ll, t*0+10, t*0, t*0)
                  for i, ll in [(1, lon), (2, lon[::-1])]]
        corridor = Corridor(0., 0., 0., 0., 10., 0., 4.65, 0., 1.,
                            10., 2, 0., 10., .1, [])
        pts = extract_corridor_points(tracks, corridor)
        np.testing.assert_array_equal(np.unique(pts['track_id']), [1])

    def test_edie_partial_cell(self):
        # One vehicle travels 35 m in 7 s: both cells have k=1/35, q=1/7, v=5.
        t = np.arange(0., 7.01, .1)
        fd = edie_fd(5*t, t, t*0+5, t*0, 35., dx=20., dt=10.)
        np.testing.assert_allclose(fd['density'], 1/35)
        np.testing.assert_allclose(fd['flow'], 1/7)
        np.testing.assert_allclose(fd['speed'], 5.)

    def test_edie_missing_span(self):
        t = np.array([0., .1, .2, 8., 8.1, 8.2])
        fd = edie_fd(t, t, t*0+1, t*0, 10., dt=10.)
        self.assertAlmostEqual(fd['density'][0], .4 / 82.)

    def test_side_by_side_injection(self):
        road = Road(road_len=60., road_width=9.3, config=SimulationConfig.lanes_iam())
        road.fleet = VehicleFleet.empty(rng=np.random.default_rng(1))
        self.assertTrue(_try_inject(road, TYPE_CAR, 3, 10., EntryEvent(0., 'car', -3., 10.)))
        self.assertTrue(_try_inject(road, TYPE_CAR, 3, 10., EntryEvent(0., 'car', 3., 10.)))
        self.assertFalse(_try_inject(road, TYPE_CAR, 3, 10., EntryEvent(0., 'car', -3., 10.)))

    def test_exited_id_never_reused(self):
        fleet = VehicleFleet.empty(rng=np.random.default_rng(1))
        # Force the RNG to propose an exited ID, then a new ID.
        class RepeatedIDs:
            def __init__(self):
                self.values = iter([123456, 123456, 234567])
            def integers(self, *args):
                return next(self.values)
        fleet.rng = RepeatedIDs()
        cfg = SimulationConfig.lanes_iam()
        fleet.append(0., 0., 1., 0., TYPE_CAR, cfg)
        fleet.pop_front()
        fleet.append(0., 0., 1., 0., TYPE_CAR, cfg)
        self.assertEqual(fleet.ids[0], 234567)

    def test_entry_crossing_and_initial_state(self):
        pts = dict(track_id=np.array([1,1,2,2]), x=np.array([10.,11.,20.,21.]),
                   t=np.array([5.,5.1,0.,.1]), y=np.zeros(4),
                   speed=np.ones(4)*10, kind=np.array(['car']*4))
        events = estimate_entry_schedule(pts)
        self.assertEqual(events[0].x, 20.)
        self.assertEqual(events[1].t, 4.)

    def test_synchronized_gap_and_bumper(self):
        g = leader_gaps_with_speed(np.array([0.,11.]), np.array([0.,.1]),
            np.array([10.,10.]), np.array([1,2]), np.array(['car','truck']))
        self.assertAlmostEqual(g['gap'][0], 10.)
        self.assertAlmostEqual(g['bumper_gap'][0], 3.25)

    def test_follower_parameters(self):
        cfg = SimulationConfig.lanes_iam()
        cfg.car.T, cfg.truck.T = .7, 2.3
        road = Road(road_len=60., road_width=9.3, config=cfg)
        road.fleet = VehicleFleet.empty(rng=np.random.default_rng(1))
        road.fleet.append(30., 0., 10., 0., TYPE_TRUCK, cfg)
        road.fleet.append(10., 0., 10., 0., TYPE_CAR, cfg)
        road.sort_vehicles()
        from iam.core import road as module
        real = module.long_int_force
        calls = []
        def spy(*args, **kwargs):
            calls.append(args)
            return real(*args, **kwargs)
        with patch.object(module, 'long_int_force', side_effect=spy):
            road.calc_accelerations()
        # Leader interaction by the car must use the car's T (argument 8).
        ahead = [a for a in calls if np.all(np.asarray(a[0]) > 0)]
        self.assertTrue(ahead)
        self.assertTrue(any(np.all(np.asarray(a[8]) == .7) for a in ahead))


if __name__ == '__main__':
    unittest.main()
