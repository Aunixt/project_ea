import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from navlab.evaluation import runner
from navlab.methods import METHODS, load_method
from navlab.environment.worlds import Scene


class MethodTests(unittest.TestCase):
    def test_representative_rrt_methods(self):
        self.assertEqual({m for m in METHODS if m.startswith("rrt_")},
                         {"rrt_connect", "rrt_guided", "rrt_online", "rrt_cached"})

    def test_each_method_can_start_on_an_open_map(self):
        self.assertTrue({"dwa", "astar_dwa"}.issubset(METHODS))
        # Optional learned and JIT backends have separate integration checks.
        for name in (method for method in METHODS if method not in {"neupan", "exact_mppi", "frontier_mppi"}):
            with self.subTest(method=name):
                scene = Scene("open", 4, [2., 2., 0.], [6., 2., 0.], [])
                plugin = load_method(name)
                parameters = plugin.Parameters()
                self.assertIsInstance(parameters.dict(), dict)
                planner, path = plugin.build(scene, parameters, 0)
                action = np.asarray(planner.decide(np.array(scene.start), np.zeros(2)))
                self.assertEqual(action.shape, (2,))
                self.assertTrue(np.isfinite(action).all())
                self.assertTrue(0 <= action[0] <= 0.15 + 1e-9)
                self.assertLessEqual(abs(action[1]), 0.3 + 1e-9)
                if path is not None:
                    self.assertEqual(np.asarray(path).shape[1:], (2,))

    def test_compare_uses_separate_output_and_preserves_trace_names(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, "KINDS", ("narrow",)), \
                patch.object(runner, "SEEDS", [13]):
            output = Path(directory)/"run"
            runner.compare(["dwa", "astar_dwa"], output)
            with (output/"episodes.csv").open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["trace_id"] for row in rows],
                             ["narrow_13__dwa__w0.4", "narrow_13__astar_dwa__w0.4"])
            for row in rows:
                with np.load(output/"traces"/(row["trace_id"]+".npz")) as data:
                    self.assertEqual(len(data["actions"]), int(row["steps"]))
                    self.assertEqual(bool(len(data["global_path"])), row["method"] == "astar_dwa")
            with self.assertRaises(FileExistsError):
                runner.compare(["dwa", "astar_dwa"], output)

    def test_invalid_method_or_parameters_fail_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"bad"
            with self.assertRaises(ValueError):
                runner.compare(["dwa", "dwa"], output)
            with self.assertRaises(ValueError):
                runner.compare(["dwa", "../unknown"], output)
            with self.assertRaises(TypeError):
                runner.run(None, "dwa", object(), output)
            self.assertFalse(output.exists())
