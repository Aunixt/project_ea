import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from navlab.environment.doorways import DOOR_SEEDS, traffic
from navlab.environment.obstacles import observe
from navlab.environment.worlds import DT, RADIUS, generate
from navlab.methods import PlanningFailure
from navlab.methods.rrt_online import Parameters, build, forecast_box
from navlab.observation import MovingObstacle, Observation


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.scene = generate("door_detour", 9100)
        self.state = np.array([6., 10., 0.])
        self.blocker = MovingObstacle(0, (9.2, 10.), (0., 0.), .37)
        self.blocked = Observation(0., DT, (self.blocker,))
        self.p = Parameters(wait_seconds=.2, retry_seconds=.5)

    def test_schedule_private_and_door_really_closed(self):
        for seed in DOOR_SEEDS:
            spec, = traffic("door_reopen", seed)
            scene = generate("door_reopen", seed)
            for x, y, w, h in scene.rectangles:
                gap = math.hypot(x-w/2-spec.position[0], abs(y-10.)-h/2)-spec.radius
                self.assertLess(gap, 2*RADIUS)
            obj = SimpleNamespace(state=np.array([[9.2], [10.]]))
            for step in (spec.stop_step-1, spec.stop_step, spec.restart_step-1, spec.restart_step):
                o, = observe([obj], [spec], step, DT).obstacles
                self.assertIs(type(o), MovingObstacle)
                self.assertEqual(o.velocity, (0., 0.) if spec.stop_step <= step < spec.restart_step
                                 else spec.velocity)

    def test_yield_then_release_without_replanning(self):
        controller, _ = build(self.scene, self.p, 17)
        action = controller.decide(self.state, np.array([1., .5]), self.blocked)
        np.testing.assert_allclose(action, [.85, .2])
        controller.decide(self.state, np.zeros(2), Observation(.1, DT))
        self.assertIsNone(controller.wait_since)
        self.assertEqual(controller.attempts, [])

    def test_approach_time_is_not_counted_as_parked_time(self):
        controller, _ = build(self.scene, self.p, 17)
        for y in (9.4, 9.5, 9.6, 9.7):
            obs = Observation(0., DT, (MovingObstacle(0, (9.2, y), (0., 1.), .37),))
            controller.decide(self.state, np.zeros(2), obs)
        controller.decide(self.state, np.zeros(2), self.blocked)
        controller.decide(self.state, np.zeros(2), Observation(.5, DT))
        self.assertFalse(controller.attempts)

    def test_cancel_due_retry_while_obstacle_is_departing(self):
        p = Parameters(wait_seconds=.2, stall_seconds=.2, retry_seconds=.5)
        controller, _ = build(self.scene, p, 17)
        with patch("navlab.methods.rrt_online.rrt_connect", side_effect=PlanningFailure("busy")):
            for _ in range(7):
                controller.decide(self.state, np.zeros(2), self.blocked)
            leaving = MovingObstacle(0, (9.2, 10.5), (0., .45), .37)
            controller.decide(self.state, np.zeros(2), Observation(.7, DT, (leaving,)))
        self.assertEqual(controller.attempts, [(2, "blocked", False)])
        self.assertEqual(controller.wait_steps[-1], 7)

    def test_unsafe_wait_delegates_to_predictive_controller(self):
        controller, _ = build(self.scene, self.p, 17)
        threat = MovingObstacle(1, (5., 10.), (1., 0.), .3)
        obs = Observation(0., DT, (self.blocker, threat))
        self.assertIsNone(controller._brake(self.state, np.zeros(2), obs))
        controller.decide(self.state, np.zeros(2), obs)
        self.assertFalse(controller.wait_steps)

    def test_success_restarts_from_current_pose_without_modifying_static_map(self):
        controller, initial = build(self.scene, self.p, 17)
        for _ in range(3):
            controller.decide(self.state, np.zeros(2), self.blocked)
        self.assertEqual(controller.attempts, [(2, "blocked", True)])
        route = controller.navigation_trace()["route_2"]
        np.testing.assert_array_equal(route[0], self.state[:2])
        np.testing.assert_array_equal(route[-1], initial[-1])
        self.assertGreater(route[:, 1].max(), 14.)
        self.assertEqual(len(self.scene.rectangles), 2)
        self.assertEqual(controller.progress, 0)

    def test_failed_search_retains_guide_backs_off_and_releases(self):
        controller, _ = build(self.scene, self.p, 17)
        original = controller.path.copy()
        with patch("navlab.methods.rrt_online.rrt_connect", side_effect=PlanningFailure("busy")):
            for _ in range(15):
                controller.decide(self.state, np.zeros(2), self.blocked)
        self.assertEqual(len(controller.attempts), 2)
        np.testing.assert_array_equal(original, controller.path)
        action = controller.decide(self.state, np.zeros(2), Observation(1.5, DT))
        self.assertGreater(action[0], 0)
        self.assertEqual(controller.failures, 0)

    def test_stall_without_door_and_parameter_validation(self):
        controller, _ = build(generate("head_on", 3000), Parameters(stall_seconds=.2), 11)
        state = np.array([2., 10., 0.])
        for _ in range(4):
            controller.decide(state, np.zeros(2))
        self.assertEqual(controller.attempts, [(2, "stalled", True)])
        for args in (dict(wait_seconds=0), dict(stall_seconds=math.nan),
                     dict(replan_iterations=True), dict(retry_seconds=-1)):
            with self.assertRaises(ValueError):
                Parameters(**args)
        np.testing.assert_allclose(forecast_box(MovingObstacle(0, (4., 2.), (-1., .5), .3)),
                                   [3.5, 2.25, 1.6, 1.1])
