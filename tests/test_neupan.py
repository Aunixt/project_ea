from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from navlab.environment.worlds import Scene
from navlab.methods import load_method


backend = find_spec("neupan")
checkpoint = Path(__file__).resolve().parents[1] / "navlab/methods/neupan/model/circle_r020_16gon.pth"
has_checkpoint = backend and checkpoint.is_file()


@unittest.skipUnless(has_checkpoint, "requires the optional adapted NeuPAN checkout")
class NeuPANTests(unittest.TestCase):
    def test_rejects_dynamic_scene(self):
        from navlab.methods import PlanningFailure

        plugin = load_method("neupan")
        with self.assertRaises(PlanningFailure):
            plugin.build(Scene("crossing", 4, [2., 2., 0.], [6., 2., 0.], []), plugin.Parameters(), 0)

    def test_static_scan_keeps_only_first_hit(self):
        from navlab.methods._lidar import StaticLidar

        scan = StaticLidar([[4, 3, 1, 1], [6, 3, 1, 1]], 4, 6)
        points = scan.points(np.array([2.0, 3.0, 0.0])).T
        self.assertEqual(len(points), 3)
        np.testing.assert_allclose(points, [[0, 3], [2, 0], [3.5, 3]], atol=1e-10)

    def test_plugin_first_command_respects_shared_constraints(self):
        scene = Scene("random", 4, [2., 2., 0.], [6., 2., 0.], [])
        plugin = load_method("neupan")
        planner, path = plugin.build(scene, plugin.Parameters(), 0)
        self.assertIsNone(path)
        command = planner.decide(np.array(scene.start), np.zeros(2))
        self.assertTrue(np.isfinite(command).all())
        self.assertTrue(0 <= command[0] <= 0.15 + 1e-9)
        self.assertLessEqual(abs(command[1]), 0.3 + 1e-9)
