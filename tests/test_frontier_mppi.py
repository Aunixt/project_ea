"""No neural backend needed to exercise the observation boundary and search."""
import unittest
import numpy as np

from navlab.methods._lidar import StaticLidar
from navlab.methods.frontier_mppi import Explorer, Parameters, ScanDriver
from navlab.methods.frontier_mppi.mapping import FREE, HIT, UNKNOWN, ScanMap, GridSpace
from navlab.methods.frontier_mppi.search import FrontierSearch, travel_field


class RecordingController:
    no_safe_steps = 0

    def set_path(self, path):
        self.path = path.copy()

    def command_from_points(self, state, previous, points):
        self.points = points
        return np.array([.1, .0])


class ScanMapTests(unittest.TestCase):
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
