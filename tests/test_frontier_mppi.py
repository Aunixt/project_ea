"""Observation boundary, incremental search and optional backend integration."""
from importlib.util import find_spec
import unittest
import numpy as np

from navlab.methods._lidar import StaticLidar
from navlab.methods.frontier_mppi import Explorer, Parameters, ScanDriver
from navlab.methods.frontier_mppi.mapping import FREE, HIT, UNKNOWN, ScanMap, GridSpace
from navlab.methods.frontier_mppi.search import FrontierSearch, detour_cost, travel_field


class RecordingController:
    no_safe_steps = 0

    def set_path(self, path):
        self.path = path.copy()

    def command_from_points(self, state, previous, points):
        self.points = points
        return np.array([.1, .0])


class ScanMapTests(unittest.TestCase):
    def test_fine_cells_resolve_a_tighter_observed_doorway(self):
        from experiments.frontier_gate_probe import probe
        coarse = probe(.7, .025, .1)
        fine = probe(.7, .025, .05)
        self.assertEqual(coarse["hard_clear"], 0)
        self.assertEqual(fine["hard_clear"], 1)
        self.assertEqual(fine["preferred_clear"], 0)
        self.assertEqual(probe(1.2, .025, .1)["preferred_clear"], 1)

    def test_shadow_and_world_frame_memory(self):
        grid = ScanMap()
        lidar = StaticLidar([[6., 5., .8, 6.]], 240, 6.)
        s = np.array([3., 5., np.pi/3])
        grid.update(s, lidar.points(s), 0)
        self.assertEqual(grid.cells[42, 50], FREE)
        self.assertEqual(grid.cells[75, 50], UNKNOWN)
        self.assertGreater(np.count_nonzero(grid.cells == HIT), 15)
        before = grid.cells.copy()
        other = np.array([10., 5., -np.pi/4])
        grid.update(other, lidar.points(other), 1)
        self.assertEqual(grid.cells[75, 50], FREE)
        self.assertEqual(grid.cells[42, 50], FREE)
        np.testing.assert_array_equal(grid.cells[before == HIT], HIT)
        np.testing.assert_array_equal(grid.at(0), before)
        np.testing.assert_array_equal(grid.at(1), grid.cells)

    def test_no_hits_only_clear_the_visible_disk(self):
        grid = ScanMap(range_m=4.)
        grid.update(np.array([10., 10., 0.]), None, 0)
        self.assertEqual(grid.cells[119, 100], FREE)
        self.assertEqual(grid.cells[142, 100], UNKNOWN)
        self.assertFalse(np.any(grid.cells == HIT))
        space = GridSpace(grid.distances(), grid.cell)
        self.assertTrue(space.clear([10, 10], [13.4, 10]))
        self.assertFalse(space.clear([10, 10], [13.9, 10]))

    def test_unknown_wall_and_diagonal_cut(self):
        grid = ScanMap()
        grid.cells[:] = FREE
        grid.cells[100, :] = UNKNOWN
        space = GridSpace(grid.distances(), grid.cell)
        self.assertFalse(space.clear([4., 10.], [16., 10.]))
        self.assertFalse(space.clear([.15, 1.], [2., 1.]))
        self.assertFalse(space.contains([-1., 9.]))
        mask = np.eye(3, dtype=bool)
        self.assertTrue(np.isinf(travel_field(mask, (0, 0), .1)[1, 1]))


class ExplorationTests(unittest.TestCase):
    def test_heading_preference_keeps_short_range_guides_in_free_space(self):
        grid = ScanMap(range_m=2.)
        pose = np.array([10., 10., 0.])
        grid.update(pose, None, 0)
        search = FrontierSearch([10., 18.], 17, 360, "steady")
        right = search.plan(grid, pose[:2], heading=0.)
        left = search.plan(grid, pose[:2], heading=np.pi)
        self.assertGreater(right.points[-1, 0], left.points[-1, 0])
        space = GridSpace(grid.distances(), grid.cell)
        for route in (right, left):
            self.assertFalse(route.terminal)
            self.assertTrue(space.clear(route.points[0], route.points[-1]))

    def test_forks_have_indistinguishable_starts_but_different_exits(self):
        from experiments.frontier_scenes import FORKS, fixture
        for seed in (67000, 67004):
            scenes = [fixture(kind, seed) for kind in FORKS]
            sensors = [StaticLidar(scene.rectangles, 240, 6.) for scene in scenes]
            for pose in ([2., 10., 0.], [6., 10., 0.]):
                initial = [s.points(np.array(pose)) for s in sensors]
                for data in initial[1:]:
                    np.testing.assert_array_equal(data, initial[0])
            throat = [s.points(np.array([10., 10., 0.])) for s in sensors]
            self.assertFalse(np.array_equal(throat[0], throat[1]))
            np.testing.assert_array_equal(throat[0], throat[2])

    def test_only_observed_walls_add_a_detour(self):
        goal = np.array([18., 10.])
        xy = np.array([[8., 14.], [8., 3.], [14., 10.]])
        distances = np.full((200, 200), 20.)
        np.testing.assert_allclose(detour_cost(distances, .1, goal, xy), 0.)
        distances[110:120, 60:] = 0.
        extra = detour_cost(distances, .1, goal, xy)
        self.assertGreater(extra[0], extra[1] + 5.)
        self.assertEqual(extra[2], 0.)

    @unittest.skipUnless(find_spec("exact_mppi"), "optional EXACT-MPPI checkout")
    def test_real_controller_receives_only_online_guidance(self):
        from exact_mppi.mppi_jax.models import footprint
        from navlab.environment.worlds import generate
        from navlab.methods.frontier_mppi import build

        if not hasattr(footprint, "Circle"):
            self.skipTest("apply circle.patch")
        scene = generate("random", 42000)
        driver, initial = build(scene, Parameters(), 17)
        self.assertIsNone(initial)
        self.assertIsNone(driver.agent.controller.lidar)
        self.assertIsNone(driver.agent.route)
        driver.prepare_backend()
        command = driver.decide(np.array(scene.start), np.zeros(2))
        self.assertFalse(driver.agent.route.terminal)
        self.assertGreater(command[0], 0.)
        self.assertLessEqual(command[0], .15 + 1e-7)
        self.assertLessEqual(abs(command[1]), .3 + 1e-7)
        self.assertEqual(driver.navigation_metrics()["routes"], 1)

    def test_replay_cannot_certify_a_route_using_future_scans(self):
        from experiments.frontier_audit import check_routes
        scene = {"rectangles": [], "goal": [18., 18., 0.]}
        grid = ScanMap()
        grid.first_seen[:] = 1
        grid.first_seen[:70, :] = 0
        trace = dict(global_path=[], first_seen=grid.first_seen, first_hit=grid.first_hit,
                     states=np.array([[2., 2., 0.], [2., 2., 0.]]), decision_ms=[1, 1],
                     map_ms=[0, 0], search_ms=[0, 0], route_ticks=np.array([0]),
                     route_terminal=[True], frontiers=[[-1., -1.]],
                     route_0=np.array([[2., 2.], [18., 18.]]))
        with self.assertRaisesRegex(ValueError, "unknown or blocked"):
            check_routes(trace, scene, Parameters().dict(), replay=False)

    def test_unknown_goal_requires_observed_frontier(self):
        grid = ScanMap()
        pose = np.array([2., 2., .2])
        sensor = StaticLidar([], 240, 6.)
        grid.update(pose, sensor.points(pose), 0)
        search = FrontierSearch([18, 18], 17, 360, "wide")
        route = search.plan(grid, pose[:2])
        self.assertFalse(route.terminal)
        self.assertIsNotNone(route.frontier)
        self.assertLess(np.linalg.norm(route.points[-1] - pose[:2]), 6.)
        self.assertGreater(np.linalg.norm(route.points[-1] - pose[:2]), 4.)
        space = GridSpace(grid.distances(), grid.cell)
        self.assertTrue(all(space.clear(a, b) for a, b in zip(route.points, route.points[1:])))
        cell = tuple((route.frontier/grid.cell).astype(int))
        self.assertEqual(grid.cells[cell], FREE)
        self.assertTrue(any(grid.cells[tuple(cell+v)] == UNKNOWN
                            for v in np.array([[1,0], [-1,0], [0,1], [0,-1]])))

    def test_known_goal_requires_tree_to_go_around_wall(self):
        grid = ScanMap()
        grid.cells[:] = FREE
        grid.cells[95:105, :130] = HIT
        search = FrontierSearch([15., 10.], 17, 900, "wide")
        route = search.plan(grid, np.array([5., 10.]))
        self.assertTrue(route.terminal)
        self.assertGreater(search.iterations, 0)
        self.assertGreater(route.points[:, 1].max(), 13.)
        space = GridSpace(grid.distances(), grid.cell)
        self.assertTrue(all(space.clear(a, b) for a, b in zip(route.points, route.points[1:])))

    def test_local_and_global_receive_same_single_scan(self):
        pose = np.array([2., 2., .0])
        results = []
        for wall in ([], [[12., 12., 2., 2.]]):
            cloud = StaticLidar(wall, 240, 6.).points(pose)

            class Once:
                calls = 0

                def points(self, state):
                    self.calls += 1
                    return cloud

            local = RecordingController()
            driver = ScanDriver(Once(), Explorer([18., 18.], Parameters(), 17, local))
            driver.decide(pose, np.zeros(2))
            self.assertIs(local.points, cloud)
            self.assertEqual(driver.sensor.calls, 1)
            results.append((local.path, driver.agent.grid.cells))
        for a, b in zip(*results):
            np.testing.assert_array_equal(a, b)

    def test_no_frontier_brakes_without_unknown_shortcut(self):
        agent = Explorer([18., 18.], Parameters(), 17, RecordingController())
        s = np.array([5., 5., 0.])
        sensor = StaticLidar([[5., 6.5, 4., .5], [5., 3.5, 4., .5],
                              [6.5, 5., .5, 4.], [3.5, 5., .5, 4.]], 240, 6.)
        command = agent.step(s, np.array([.4, .4]), sensor.points(s))
        np.testing.assert_allclose(command, [.25, .1])
        self.assertIsNone(agent.route)
        self.assertEqual(agent.search.queries, 0)


if __name__ == "__main__":
    unittest.main()
