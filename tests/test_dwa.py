"""Regression checks ported from DWA 2c66694, navlab/verification.py."""
import unittest
import numpy as np

from navlab.environment.worlds import Scene, DT
from navlab.methods.dwa.planner import DWA, Parameters, path_cost, path_distance


class DWAStudyTests(unittest.TestCase):
    def test_braking_and_route_scoring(self):
        """Focused regression cases for braking, emergency fallback and route scoring."""
        state = np.array([5., 5., 0.])
        wall = Scene("wall", 1, state.tolist(), [10., 5., 0.], [[5.7, 5., .2, 3.]])
        planner = DWA(wall, Parameters())
        np.testing.assert_array_equal(
            planner._braking_safe(state, np.array([[1., 0.], [.4, 0.]])), [False, True]
        )
        np.testing.assert_allclose(planner.decide(state, np.array([1., .6])), [.85, .3])
        self.assertEqual(planner.no_safe_steps, 1)

        corner = Scene("corner", 1, wall.start, wall.goal, [[5.4, 5.39, .12, .12]])
        moves = np.array([[1., 0.], [1., 1.5], [1., -1.5]])
        np.testing.assert_array_equal(DWA(corner, Parameters())._braking_safe(state, moves),
                                      [True, False, True])
        path = np.array([[5., 5.], [7., 5.], [7., 5.], [7., 8.]])
        points = np.array([[6., 5.2], [7.3, 6.], [7., 9.]])
        np.testing.assert_allclose(path_distance(points, path), [.2, .3, 1.])
        np.testing.assert_allclose(path_distance(points, path[-1:]), np.linalg.norm(points - path[-1], axis=1))
        baseline = DWA(corner, Parameters(), path)
        weighted = DWA(corner, Parameters(path_weight=.05), path)
        args = (points[:, None, :], np.zeros((3, 1)), np.ones(3), np.ones(3), path[-1])
        np.testing.assert_allclose(baseline._score(*args) - weighted._score(*args), [.01, .015, .05])
        trajectories = np.array([[[6., 6.], [6., 5.]], [[5., 5.], [5., 7.]]])
        for mode, expected in (("end", [0., 2.]), ("mean", [.5, 1.]), ("max", [1., 2.])):
            np.testing.assert_allclose(path_cost(trajectories, path, mode), expected)
            args = (trajectories, np.zeros((2, 2)), np.ones(2), np.ones(2), path[-1])
            scored = DWA(corner, Parameters(path_weight=.05, path_cost_mode=mode), path)
            np.testing.assert_allclose(baseline._score(*args) - scored._score(*args), .05*np.array(expected))
        for seconds in (.5, 1., 2., 3., 5.):
            test = DWA(wall, Parameters(horizon=seconds))
            predicted, _ = test._predict(state, moves)
            self.assertEqual(predicted.shape, (3, round(seconds/DT), 2))
            np.testing.assert_allclose(predicted[0, -1], [5 + seconds, 5])
        # At 1 m/s the first 0.1 s is clear,
        # yet a complete emergency stop still needs more space than available.
        short = DWA(wall, Parameters(horizon=.1))
        self.assertFalse(short._braking_safe(state, moves[:1])[0])
        short.decide(state, np.array([1., 0.]))
        total, clear, safe = short.candidate_counts
        self.assertEqual(total, clear)
        self.assertGreater(clear, safe)
        for invalid in (dict(horizon=0.), dict(horizon=.15), dict(horizon=np.inf),
                        dict(path_cost_mode="unknown")):
            with np.testing.assert_raises(ValueError):
                Parameters(**invalid)
        with np.testing.assert_raises(ValueError):
            DWA(wall, Parameters(path_weight=.05))
        for mode in ("end","mean","max"):
            unweighted = DWA(corner, Parameters(path_cost_mode=mode), path)
            np.testing.assert_allclose(unweighted._score(*args), baseline._score(*args))


    def test_online_motion_filter_rejects_all_candidates(self):
        from navlab.methods.rrt_online.motion import MotionDWA
        from navlab.observation import MovingObstacle, Observation

        scene = Scene("open", 1, [2., 2., 0.], [10., 2., 0.], [])
        path = np.array([[2., 2.], [4., 2.], [10., 2.]])
        planner = MotionDWA(scene, Parameters(), path, "predict")
        state = np.array(scene.start)
        previous = np.zeros(2)
        self.assertGreater(planner.decide(state, previous)[0], 0)
        obstacle = MovingObstacle(1, (2.55, 2.), (-0.5, 0.), 0.3)
        observation = Observation(0., DT, (obstacle,))
        np.testing.assert_allclose(planner.decide(state, previous, observation), [0., 0.])
        self.assertEqual(planner.no_safe_steps, 1)
