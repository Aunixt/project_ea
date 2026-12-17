import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from navlab.environment.worlds import Scene
from navlab.evaluation import runner


class DisplayTests(unittest.TestCase):
    def run_finished_scene(self, display):
        scene = Scene("finished", 1, [2., 2., 0.], [2.1, 2., 0.], [])
        with tempfile.TemporaryDirectory() as folder, patch.object(runner.irsim, "make") as make:
            env = make.return_value
            env.robot.state = np.array(scene.start)[:, None]
            env.obstacle_list = []
            runner.run(scene, "dwa", None, folder, display=display)
            self.assertEqual(make.call_args.kwargs["headless"], not display)
            self.assertEqual(make.call_args.kwargs["display"], display)
            if not display:
                env.render.assert_not_called()
                env.end.assert_not_called()
                return None
            env.end.assert_called_once()
            return env.end.call_args.args[0]

    @patch("matplotlib.pyplot.get_backend", return_value="agg")
    @patch("matplotlib.pyplot.switch_backend")
    def test_show_uses_window_and_finite_pause(self, switch, backend):
        delay = self.run_finished_scene(True)
        switch.assert_called_once_with("TkAgg")
        self.assertTrue(0 < delay < 5)

    @patch("matplotlib.pyplot.get_backend", return_value="QtAgg")
    @patch("matplotlib.pyplot.switch_backend")
    def test_preserve_existing_gui(self, switch, backend):
        self.assertGreater(self.run_finished_scene(True), 0)
        switch.assert_not_called()

    @patch("matplotlib.pyplot.switch_backend")
    def test_headless_never_requests_a_window(self, switch):
        self.assertIsNone(self.run_finished_scene(False))
        switch.assert_not_called()
