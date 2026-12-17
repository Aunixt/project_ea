import unittest

import numpy as np

from navlab.environment.swept_disc import SweptDisc
from navlab.environment.worlds import Scene, generate
from navlab.evaluation.p1_maps import gates
from navlab.evaluation.p1_sampling import check_path
from navlab.methods import PlanningFailure, rrt_guided, rrt_online
from navlab.methods.rrt_connect.guidance import PassageGuide
from navlab.methods.rrt_connect.planner import _Tree, rrt_connect, SearchStats
from navlab.methods.rrt_online.motion import MotionDWA, dense_path, predicted_clearance
from navlab.observation import MovingObstacle, Observation


class GuidedSearchTests(unittest.TestCase):
    def test_p1_exhausted_seeds(self):
        p = rrt_guided.Parameters(max_iterations=200)
        for i, seed in ((7, 13), (8, 12), (9, 13)):
            with self.subTest(i=i, seed=seed):
                scene = gates(i, .9, True)
                with self.assertRaises(PlanningFailure):
                    rrt_connect(scene, p, seed, adaptive=True)
                stats = SearchStats()
                path = rrt_connect(scene, p, seed, adaptive=True, guided=True, stats=stats)
                check_path(scene, path, p.path_margin)
                np.testing.assert_array_equal(path, rrt_guided.build(scene, p, seed)[1])
                self.assertLessEqual(stats.iterations, p.max_iterations)
                self.assertGreater(stats.traversals, 0)
                self.assertGreaterEqual(stats.edge_checks, stats.nodes-2)

    def test_exits_remain_candidates_behind_nearer_blocked_nodes(self):
        tree = _Tree([1., 2.])
        anchor = tree.append([6., 2.], 0)
        for y in (9., 9.1, 9.2, 9.3, 9.4):
            tree.append([4., y], 0)
        space = SweptDisc([[5., 10., 1., 8.]], .22)
        guide = PassageGuide([(np.array([2., 2.]), np.array([6., 2.]))], space, 0., None)
        guide.crossed(0, 0, anchor)
        self.assertIsNone(guide.draw(tree, 0, np.random.default_rng(4)))
        self.assertIsNotNone(guide.draw(tree, 1, np.random.default_rng(4)))
        target = np.array([6., 7.])
        self.assertFalse(space.clear(tree.nodes[tree.nearest(target)], target))
        self.assertTrue(space.clear(tree.nodes[anchor], target))
        self.assertEqual(guide.connector(tree, 0, target), anchor)

    def test_blocked_and_tangent_gates(self):
        p = rrt_guided.Parameters(max_iterations=200)
        scene = gates(1, .9)
        scene.rectangles.append([20-8.82, 10., 1., .1])
        for blocked in (scene, gates(0, .84)):
            with self.assertRaises(PlanningFailure):
                rrt_guided.build(blocked, p, 11)

    def test_no_passage_matches_adaptive(self):
        scene = Scene("solid", 4, [2., 10., 0.], [18., 10., 0.], [[10., 10., 1., 8.]])
        p = rrt_guided.Parameters()
        np.testing.assert_array_equal(rrt_guided.build(scene, p, 3)[1],
                                      rrt_connect(scene, p, 3, adaptive=True))


class PredictionBufferTests(unittest.TestCase):
    def test_buffer_applies_before_minimum_and_includes_first_segment(self):
        obs = Observation(0., 1., (MovingObstacle(0, (0., 0.), (0., 0.), .3),))
        paths = np.array([[[1.1, 0.], [1.2, 0.]], [[-1., 0.], [-2., 0.]]])
        pos = np.array([1., 0.])
        np.testing.assert_allclose(predicted_clearance(pos, paths, obs, True), [.5, -.5])
        # The first candidate's later segment becomes limiting. The second
        # crosses the obstacle between samples on the first step.
        np.testing.assert_allclose(predicted_clearance(pos, paths, obs, True, buffer_rate=.2),
                                   [.2, -.7])

    def test_zero_rate_reproduces_predictive_and_invalid_rates_rejected(self):
        for rate in (-.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                rrt_online.Parameters(buffer_rate=rate)
        scene = generate("head_on", 3002)
        baseline = MotionDWA(scene, rrt_online.Parameters().local, dense_path(rrt_connect(scene)), 'predict')
        guarded, _ = rrt_online.build(scene, rrt_online.Parameters(buffer_rate=0.), 0)
        obs = Observation(0., .1, (MovingObstacle(0, (10., 10.), (-.5, 0.), .3),))
        state = np.array([8., 10., 0.])
        previous = np.array([.9, .1])
        np.testing.assert_array_equal(baseline.decide(state, previous, obs),
                                      guarded.decide(state, previous, obs))
