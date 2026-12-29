"""An extracted distribution must work without Git or contacts to a remote."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from experiments import course_snapshot as snapshot


class ExportTests(unittest.TestCase):
    def test_unpacked_experiment_manifest_and_cross_check(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(snapshot, "ROOT", Path(temp)), \
                patch.object(snapshot.subprocess, "check_output", side_effect=AssertionError):
            self.assertEqual(snapshot.revision(), "source snapshot")
            (Path(temp) / "REVISION.txt").write_text("sample\n", encoding="utf-8")
            self.assertEqual(snapshot.revision(), "sample")
            root = Path(temp) / "output" / "course_final"
            (root / "data").mkdir(parents=True)
            (root / "data" / "episodes.csv").write_bytes(b"example")
            with ZipFile(root / "原始轨迹与场景.zip", "w") as z:
                z.writestr("0001/test.npz", b"trace")
            self.assertEqual(snapshot.read_course("data/episodes.csv"), b"example")
            self.assertEqual(snapshot.read_course("raw/0001/test.npz"), b"trace")
