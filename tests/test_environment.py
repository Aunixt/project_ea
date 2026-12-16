import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from navlab.environment.collision import moving_clearance
from navlab.environment.worlds import DT, ROOT, Scene, generate
from navlab.evaluation import runner
from navlab.methods import discover
from navlab.methods.dwa import DWA
from navlab.observation import MovingObstacle, Observation


class EnvironmentTests(unittest.TestCase):
    def test_legacy_imports_and_method_discovery(self):
        from navlab import runner as legacy
        from navlab.planners import DWA as old_dwa
        from navlab.worlds import ROOT as old_root
        self.assertIs(legacy, runner)
        self.assertIs(old_dwa, DWA)
        self.assertEqual(old_root, ROOT)
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"new").mkdir()
            (root/"new"/"__init__.py").write_text("raise AssertionError")
            (root/"legacy.py").touch()
            (root/"_helper.py").touch()
            (root/"incomplete").mkdir()
            self.assertEqual(discover(root), ("legacy", "new"))

    def test_contact_between_samples_and_zero_relative_motion(self):
        def frame(x):
            return Observation(0., DT, (MovingObstacle(0, (x, 0.), (0., 0.), 0.3),))

        self.assertLess(moving_clearance((0., 0.), (0., 0.), frame(-1.), frame(1.)), 0)
        self.assertEqual(moving_clearance((0., 0.5), (0., 0.5), frame(-1.), frame(1.)), 0)
        self.assertAlmostEqual(moving_clearance((0., 0.), (1., 0.), frame(1.), frame(2.)), 0.5)

    def test_controller_observes_current_motion_and_collision_is_logged(self):
        observations = []

        def straight(self, state, previous, observation):
            observations.append(observation)
            return [min(1., previous[0]+0.15), 0.]

        with tempfile.TemporaryDirectory() as folder, patch.object(DWA, "decide", straight):
            row = runner.run(generate("crossing", 3002), "dwa", None, folder)
            self.assertEqual(row["failure_reason"], "collision")
            self.assertLessEqual(row["min_dynamic_clearance_m"], 0.)
            self.assertEqual(len(observations), row["steps"])
            with np.load(Path(folder)/(row["trace_id"]+".npz")) as data:
                track = data["moving_obstacles"]
                self.assertEqual(track.shape, (row["steps"]+1, 1, 5))
                np.testing.assert_allclose(np.diff(track[:,0,:2],axis=0), DT*track[:-1,0,2:4])
                for index, obs in enumerate(observations):
                    self.assertAlmostEqual(obs.time, index*DT)
                    np.testing.assert_allclose(obs.obstacles[0].position, track[index,0,:2])
                    np.testing.assert_allclose(obs.obstacles[0].velocity, track[index,0,2:4])

    def test_offset_encounter_allows_passing(self):
        with tempfile.TemporaryDirectory() as folder:
            row = runner.run(generate("head_on", 3000), "dwa", None, folder)
            self.assertEqual(row["success"], 1)
            self.assertAlmostEqual(row["min_dynamic_clearance_m"], 0.3)

    def test_legacy_decide_on_static_map(self):
        def legacy(self, state, previous):
            return [min(1., previous[0]+0.15), 0.]

        with tempfile.TemporaryDirectory() as folder, patch.object(DWA, "decide", legacy):
            scene = Scene("straight", 13, [2., 2., 0.], [4., 2., 0.], [])
            row = runner.run(scene, "dwa", None, folder)
            self.assertEqual(row["success"], 1)
            self.assertNotIn("min_dynamic_clearance_m", row)
            with np.load(Path(folder)/(row["trace_id"]+".npz")) as data:
                self.assertNotIn("moving_obstacles", data)
