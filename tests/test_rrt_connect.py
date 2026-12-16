import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import LineString, box

from navlab.methods import PlanningFailure
from navlab.methods.rrt_connect.parameters import RRTParameters
from navlab.methods.rrt_connect.planner import _shortcut, rrt_connect
from navlab.methods.rrt_connect.tracker import PurePursuit
from navlab.environment.swept_disc import SweptDisc
from navlab.environment.worlds import Scene, generate


class RRTConnectTests(unittest.TestCase):
    def test_clear_space_and_coincident_endpoints(self):
        scene = Scene("test", 0, [2., 2., 0.], [18., 18., 0.], [])
        np.testing.assert_allclose(rrt_connect(scene), [[2, 2], [18, 18]])
        scene.goal = scene.start.copy()
        np.testing.assert_allclose(rrt_connect(scene), [[2, 2]])

    def test_tight_direct_gap_uses_exact_margin(self):
        # A 0.86 m opening leaves 0.23 m clearance on either side.
        scene = Scene("gap", 1, [2., 10., 0.], [18., 10., 0.],
                      [[10., 4.785, 0.5, 9.57], [10., 15.215, 0.5, 9.57]])
        np.testing.assert_allclose(rrt_connect(scene), [[2., 10.], [18., 10.]])

    def test_offset_passage_in_both_directions(self):
        from navlab.evaluation.runner import run
        from navlab.evaluation.third_experiment import verify_trace

        # The start-goal line misses the narrow band available to the center.
        passages = [
            Scene("vertical_wall", 1, [2., 4., -3.], [18., 15., 0.],
                  [[10., 5., 1., 10.], [10., 15.45, 1., 9.1]]),
            Scene("horizontal_wall", 1, [4., 2., 0.], [15., 18., 0.],
                  [[5., 10., 10., 1.], [15.45, 10., 9.1, 1.]]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for scene in passages:
                with self.subTest(scene=scene.kind):
                    row = run(scene, "rrt_connect", RRTParameters(max_iterations=200),
                              directory, algorithm_seed=0)
                    self.assertEqual(row["success"], 1)
                    verify_trace(scene, row, Path(directory)/(row["trace_id"]+".npz"))

    def test_shortcut_trims_a_bend_without_cutting_through_the_box(self):
        route = np.array([[2., 2.], [2., 8.], [8., 8.]])
        visible = SweptDisc([[5., 5., 2., 2.]], 0.30).clear
        self.assertFalse(visible(route[0], route[-1]))
        path = _shortcut(route, visible)
        np.testing.assert_array_equal(path[[0, -1]], route[[0, -1]])
        self.assertLess(LineString(path).length, LineString(route).length)
        self.assertGreater(LineString(path).distance(box(4., 4., 6., 6.)), 0.50)

    def test_both_tree_orientations_and_reproducibility(self):
        scene = generate("u_shape", 12)
        for seed in range(6):
            path = rrt_connect(scene, seed=seed)
            np.testing.assert_array_equal(path, rrt_connect(scene, seed=seed))
            np.testing.assert_allclose(path[[0, -1]], [scene.start[:2], scene.goal[:2]])
            for x, y, w, h in scene.rectangles:
                self.assertGreater(LineString(path).distance(box(x-w/2, y-h/2, x+w/2, y+h/2)), 0.42)

    def test_blocked_map_exhausts_finite_budget(self):
        scene = Scene("blocked", 0, [2., 10., 0.], [18., 10., 0.], [[10., 10., 1., 20.]])
        with self.assertRaisesRegex(PlanningFailure, "exhausted 20"):
            rrt_connect(scene, RRTParameters(max_iterations=20))

    def test_inflated_start_is_rejected(self):
        scene = Scene("invalid", 0, [0.1, 2., 0.], [18., 18., 0.], [])
        with self.assertRaisesRegex(PlanningFailure, "Start/goal"):
            rrt_connect(scene)

    def test_parameter_validation(self):
        for kwargs in ({"step_size": 0}, {"max_iterations": 1.5}, {"goal_bias": 2},
                       {"linear_acceleration": -1}, {"linear_acceleration": 2}, {"cruise_speed": 2},
                       {"safety_margin": 0.3}, {"path_margin": float("nan")},
                       {"passage_bias": -0.01}, {"passage_bias": 1.01}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RRTParameters(**kwargs)

    def test_turn_in_place_and_acceleration(self):
        scene = Scene("turn", 0, [2., 2., np.pi], [18., 2., 0.], [])
        controller = PurePursuit(scene, RRTParameters(), rrt_connect(scene))
        action = controller.decide(np.array(scene.start), np.zeros(2))
        self.assertEqual(action[0], 0)
        self.assertLessEqual(abs(action[1]), 0.3+1e-9)

    def test_lookahead_is_continuous_and_independent_of_vertex_spacing(self):
        scene = Scene("straight", 1, [2., 2., 0.], [10., 2., 0.], [])
        for path in ([[2., 2.], [10., 2.]],
                     [[2., 2.], [2.113, 2.], [2.113, 2.], [2.67, 2.], [10., 2.]]):
            controller = PurePursuit(scene, RRTParameters(), path)
            np.testing.assert_allclose(controller._target(np.array([2.137, 2.])), [2.637, 2.])
            np.testing.assert_allclose(controller._target(np.array([2.1, 2.])), [2.637, 2.])
        single = PurePursuit(scene, RRTParameters(), [[2., 2.], [2., 2.]])
        np.testing.assert_allclose(single.decide(np.array([2., 2., 1.]), np.zeros(2)), [0., 0.])

    def test_projection_does_not_jump_to_nearby_return_leg(self):
        scene = Scene("fold", 1, [2., 2., 0.], [2., 2.6, 0.], [])
        path = [[2., 2.], [9., 2.], [9., 2.6], [2., 2.6]]
        controller = PurePursuit(scene, RRTParameters(), path)
        np.testing.assert_allclose(controller._target(np.array([2.3, 2.5])), [2.8, 2.])

    def test_braking_safety_uses_swept_segments(self):
        scene = Scene("wall", 0, [2., 2., 0.], [18., 2., 0.], [[2.5, 2., 0.04, 3.]])
        controller = PurePursuit(scene, RRTParameters(), np.array([[2., 2.], [18., 2.]]))
        self.assertFalse(controller._safe(np.array(scene.start), np.array([1., 0.])))
        self.assertTrue(controller._safe(np.array(scene.start), np.array([0., 0.3])))
        np.testing.assert_allclose(controller._brake(np.array([0.1, -0.2])), [0, 0])

    def test_runner_integration_without_dwa_or_astar(self):
        from navlab.evaluation.runner import run
        from navlab.evaluation.third_experiment import verify_trace
        scene = Scene("smoke", 1, [2., 2., 0.], [4., 2., 0.], [])
        with tempfile.TemporaryDirectory() as directory, \
                patch("navlab.methods.astar_dwa.build", side_effect=AssertionError("A* called")), \
                patch("navlab.methods.dwa.build", side_effect=AssertionError("DWA called")):
            row = run(scene, "rrt_connect", RRTParameters(), directory, algorithm_seed=7)
            self.assertEqual(row["success"], 1)
            verify_trace(scene, row, Path(directory)/(row["trace_id"]+".npz"))

    def test_compare_with_different_parameter_types(self):
        import csv
        from navlab.evaluation import runner
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, "KINDS", ("narrow",)), patch.object(runner, "SEEDS", [13]):
            output = Path(directory)/"paired"
            runner.compare(["dwa", "rrt_connect"], output, algorithm_seed=0)
            with (output/"episodes.csv").open(encoding="utf-8-sig", newline="") as file:
                dwa, rrt = csv.DictReader(file)
            self.assertEqual(dwa["algorithm_seed"], "")
            self.assertEqual(rrt["algorithm_seed"], "0")
            self.assertEqual(rrt["obstacle_weight"], "")
            self.assertEqual(rrt["trace_id"], "narrow_13__rrt_connect__s0")
            self.assertEqual(rrt["seed"], dwa["seed"])

    def test_planning_failure_is_saved(self):
        from navlab.evaluation.runner import run
        from navlab.evaluation.third_experiment import verify_trace
        scene = Scene("blocked_test", 0, [2., 10., 0.], [18., 10., 0.], [[10., 10., 1., 20.]])
        with tempfile.TemporaryDirectory() as directory:
            row = run(scene, "rrt_connect", RRTParameters(max_iterations=20), directory)
            self.assertEqual(row["failure_reason"], "planning_failure")
            self.assertEqual(row["steps"], 0)
            verify_trace(scene, row, Path(directory)/(row["trace_id"]+".npz"))

    def test_tracking_stays_near_polyline_with_initial_heading_error(self):
        from navlab.evaluation.runner import run
        from navlab.evaluation.third_experiment import verify_trace
        scene = Scene("corridor_test", 42, [2., 2., np.pi/4], [8., 2., 0.],
                      [[4.5, 2.8, 4., 0.4]])
        with tempfile.TemporaryDirectory() as directory:
            row = run(scene, "rrt_connect", RRTParameters(), directory)
            self.assertEqual(row["success"], 1)
            self.assertGreater(row["min_clearance_m"], 0.25)
            verify_trace(scene, row, Path(directory)/(row["trace_id"]+".npz"))

    def test_atomic_csv_retries_transient_windows_lock(self):
        from navlab.evaluation.runner import write_csv
        with tempfile.TemporaryDirectory() as directory, \
                patch("navlab.evaluation.runner.sleep"), \
                patch("pathlib.Path.replace", side_effect=[PermissionError("sharing"), None]) as replace:
            write_csv([{"value": 1}], Path(directory)/"episodes.csv")
            self.assertEqual(replace.call_count, 2)

    def test_unknown_method_fails_explicitly(self):
        from navlab.evaluation.runner import run
        with self.assertRaisesRegex(ValueError, "Unknown"):
            run(generate("narrow", 13), "typo", RRTParameters(), "unused")


if __name__ == "__main__":
    unittest.main()
