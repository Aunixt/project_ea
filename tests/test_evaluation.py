import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from navlab.evaluation import runner, verification


class EvaluationTests(unittest.TestCase):
    def test_pilot_keeps_files_in_its_own_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            (project/"run.py").touch()
            lock = project/"requirements-lock.txt"
            lock.write_text("keep", encoding="utf-8")
            output = project/"trial"
            with patch.object(runner, "ROOT", project), patch.object(runner, "run", return_value={
                "success": 1, "failure_reason": "", "sim_time_s": 1., "goal_distance_m": 0.,
                "decision_mean_ms": 0.
            }) as simulate, patch("builtins.print"):
                runner.pilot(output)
            self.assertEqual(simulate.call_count, 6)
            for call in simulate.call_args_list:
                self.assertEqual(call.args[3], output/"traces")
            self.assertEqual(lock.read_text(encoding="utf-8"), "keep")
            self.assertFalse((project/"results").exists())
            self.assertTrue((output/"episodes.csv").is_file())
            metadata = json.loads((output/"environment.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["seeds"], [11, 12, 13])
            self.assertNotIn("executable", metadata)
            with self.assertRaises(FileExistsError):
                runner.pilot(output)
            with self.assertRaises(FileExistsError):
                runner.evaluate(output)

    def test_explicit_verification_requires_saved_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError, "episodes.csv"):
                verification.verify(temp)
