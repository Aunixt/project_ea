"""Black-box observation isolation and shared-grid controller checks."""
import math
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from navlab.environment.worlds import Scene, generate
from navlab.methods._lidar import StaticLidar
from navlab.methods.dwa.planner import DWA
from navlab.methods.frontier_mppi.mapping import ScanMap, GridSpace, FREE, UNKNOWN, HIT
from navlab.methods.lidar_cross import Parameters, build
from navlab.methods.lidar_cross.astar import AStarSearch
from navlab.methods.lidar_cross.forces import surfaces
from navlab.methods.lidar_cross.local import ScanDWA


class CrossTests(unittest.TestCase):
    def test_hidden_geometry_cannot_affect_first_decision(self):
        state = np.array([2., 2., math.pi/4])
        for plan, control in [("astar", "dwa"), ("rrt", "dwa"), ("none", "dwa"),
                              ("none", "apf"), ("none", "wall"), ("astar", "virtual"),
                              ("astar", "apf"), ("rrt", "apf")]:
            results = []
            for walls in ([], [[12., 12., 3., 2.]]):
                scene = Scene("random", 78, state.tolist(), [18., 18., .0], walls)
                params = Parameters(route_search=plan, local_control=control)
                driver, initial = build(scene, params, 17)
                self.assertIsNone(initial)
                with patch.object(driver.sensor, "points", wraps=driver.sensor.points) as read:
                    action = driver.decide(state, np.zeros(2))
                self.assertEqual(read.call_count, 1)
                self.assertGreater(action[0], 0.)
                self.assertTrue(action[0] <= .15+1.e-8 and abs(action[1]) <= .30+1.e-8)
                results.append((action, driver.path, driver.agent.grid.cells))
            for a, b in zip(*results):
                np.testing.assert_array_equal(a, b)

    def test_astar_detour_and_unseen_goal(self):
        grid = ScanMap()
        grid.cells[:] = FREE
        grid.cells[95:105, :135] = HIT
        search = AStarSearch([15., 10.], 17, 360, "wide")
        route = search.plan(grid, np.array([5., 10.]))
        self.assertTrue(route.terminal)
        self.assertGreater(search.iterations, 0)
        self.assertGreater(route.points[:, 1].max(), 13.5)
        safe = GridSpace(grid.distances(), grid.cell)
        self.assertTrue(all(safe.clear(a, b) for a, b in zip(route.points, route.points[1:])))
        grid.cells[95:, :] = UNKNOWN
        partial = search.plan(grid, np.array([5., 10.]))
        self.assertFalse(partial.terminal)
        self.assertLess(partial.points[:, 0].max(), 9.5)

    def test_rrt_rechecks_shortcut_residual_sides(self):
        from navlab.methods.frontier_mppi.search import FrontierSearch
        grid = ScanMap()
        grid.cells[:] = FREE
        grid.cells[95:105, :115] = HIT
        start, goal = np.array([5., 10.]), np.array([15., 10.])
        search = FrontierSearch(goal, 17, 360, "wide")
        bad = np.array([start, [10., 10.], goal])
        with patch("navlab.methods.rrt_connect.planner._shortcut", return_value=bad) as trim:
            route = search.plan(grid, start)
        trim.assert_called()
        self.assertTrue(route.terminal)
        safe = GridSpace(grid.distances(), grid.cell)
        self.assertTrue(all(safe.clear(a, b) for a, b in zip(route.points, route.points[1:])))

    def test_dwa_braking_and_visibility_use_the_scan(self):
        controller = ScanDWA([10., 6.])
        pose = np.array([5., 6., 0.])
        cloud = np.array([[5.56], [6.]])
        controller.set_path(np.array([[5., 6.], [10., 6.]]))
        with patch("navlab.methods.dwa.planner.clearance", side_effect=AssertionError), \
             patch("navlab.methods.dwa.planner.line_clear", side_effect=AssertionError):
            controller.command_from_points(pose, np.zeros(2), cloud)
            valid = controller._braking_safe(pose, np.array([[.1, 0.], [1., 0.]]))
            np.testing.assert_array_equal(valid, [True, False])
            self.assertLess(controller.target(pose)[0], 5.25)
            self.assertAlmostEqual(controller.obstacle_clearance(pose[:2]), .36)
        self.assertFalse(hasattr(controller.scene, "rectangles"))

    def test_dwa_target_shortcut_preserves_course_rule(self):
        sensor = StaticLidar([[6., 5., 1., 3.]], 240, 6.)
        path = np.array([[3., 5.], [5., 7.5], [7., 7.5], [8., 5.]])
        model = ScanDWA([8., 5.])
        model.set_path(path)
        for k in range(0, len(model.path)-1, 7):
            pose = model.poses[k]
            model.command_from_points(pose, np.zeros(2), sensor.points(pose))
            model.progress = k
            ref = DWA.target(model, pose)
            expected = model.progress
            model.progress = k
            np.testing.assert_allclose(model.target(pose), ref)
            self.assertEqual(model.progress, expected)

    def test_surface_seam_and_occlusion(self):
        origin = np.array([3., 5., 0.])
        cloud = StaticLidar([[2.2, 5., .25, 2.]], 240, 6.).points(origin)
        segments = surfaces(cloud, origin[:2], 240)
        across = [p for p in segments if np.any(np.linalg.norm(p-origin[:2], axis=1)<.9)]
        self.assertEqual(len(across), 1)
        self.assertLess(across[0][:, 1].min(), 5.)
        self.assertGreater(across[0][:, 1].max(), 5.)
        self.assertEqual(surfaces(None, origin[:2], 240), [])

    def test_recovery_uses_observed_wall_and_no_hidden_corners(self):
        scene = Scene("random", 3, [5., 5., 0.], [15., 5., 0.], [[6., 5., .6, 6.]])
        for name, plan in [("virtual", "astar"), ("wall", "none")]:
            driver, _ = build(scene, Parameters(route_search=plan, local_control=name), 17)
            for _ in range(39):
                driver.decide(np.array(scene.start), np.zeros(2))
            self.assertEqual(driver.agent.controller.bounds, [])
            if name == "virtual":
                self.assertGreaterEqual(driver.agent.trigger_tick, 30)
                self.assertTrue(driver.agent.events)
                self.assertFalse(driver.agent.events[0][2].terminal)
            else:
                self.assertGreater(driver.agent.controller.triggers, 0)
                self.assertFalse(driver.agent.events)

    def test_bad_combinations_and_dynamic_inputs(self):
        with self.assertRaises(ValueError):
            Parameters(route_search="none", local_control="apf", apf_profile="slow")
        params = Parameters(local_control="apf", apf_profile="slow")
        self.assertAlmostEqual(params.dict()["controller"]["k_rep"], .30)
        driver, _ = build(generate("random", 42000), params, 17)
        ctrl = driver.agent.controller
        ctrl.set_path(np.array([[5., 5.], [9., 5.]]))
        for previous in (.5, 1.):
            speed, _ = ctrl.command_from_points(np.array([5., 5., 0.]), (previous, 0.),
                                                np.array([[5.], [5.58]]))
            self.assertAlmostEqual(speed, max(.56, previous-.15))
        for planner, control in [("none", "mppi"), ("rrt", "wall"), ("unknown", "dwa")]:
            with self.assertRaises(ValueError):
                Parameters(route_search=planner, local_control=control)
        with self.assertRaises(ValueError):
            build(Scene("crossing", 0, [2., 2., 0.], [6., 2., 0.], []), Parameters(), 0)

    @unittest.skipUnless(find_spec("exact_mppi"), "optional JAX backend")
    def test_same_first_guide_across_controllers(self):
        scene = generate("random", 42001)
        for planner in ("astar", "rrt"):
            paths = []
            for c in ("dwa", "mppi", "apf"):
                driver, _ = build(scene, Parameters(route_search=planner, local_control=c), 17)
                driver.prepare_backend()
                driver.decide(np.array(scene.start), np.zeros(2))
                paths.append(driver.path)
            for p in paths[1:]:
                np.testing.assert_array_equal(p, paths[0])


if __name__ == "__main__":
    unittest.main()
