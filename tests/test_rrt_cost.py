import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from navlab.cli_options import add_options, parse_options
from navlab.environment.worlds import generate
from navlab.evaluation import runner
from navlab.methods.rrt_cost import Parameters, build, exit_delay
from navlab.methods.rrt_cached import build as build_cached
from experiments.p4 import schedule


class CostTests(unittest.TestCase):
    def test_estimate_and_stop(self):
        delta = np.array([[1., 0.], [2., 0.]])
        self.assertAlmostEqual(exit_delay(delta, np.array([.5,0.]), .5), 5.)
        self.assertEqual(exit_delay(delta, np.array([-.5,0.]), .5), 0.)
        self.assertTrue(math.isinf(exit_delay(delta, np.zeros(2), .5)))

    def test_switch_requires_benefit_until_cap(self):
        planner, _ = build(generate("door_detour",9100), Parameters(), 17)
        planner.stopped_since = planner.wait_since = 0.
        planner.tick = 10
        planner.delay = math.inf
        expensive = np.array([[2.,10.],[10.,19.],[18.,10.]])
        self.assertFalse(planner._accept(expensive, "blocked"))
        self.assertTrue(planner._accept(np.array([[2.,10.],[18.,10.]]), "blocked"))
        planner.tick = 70
        self.assertTrue(planner._accept(expensive, "blocked"))
        self.assertTrue(planner._accept(expensive, "stalled"))

    def test_scenario_schedule_is_paired(self):
        keys = [(s.name, seed, method) for i in range(4) for s, _, seed, method in schedule(i)]
        self.assertEqual(len(set(keys)), 400)
        self.assertEqual(len({s for s, _, _ in keys}), 100)
        for i in range(0,len(keys),2):
            self.assertEqual(keys[i][:2], keys[i+1][:2])
            self.assertNotEqual(keys[i][2], keys[i+1][2])

    def test_cache_requires_unchanged_pose_and_forecast(self):
        scene = generate("door_detour", 9100)
        p = Parameters()
        planner, _ = build_cached(scene, p, 17)
        with patch("navlab.methods.rrt_online.rrt_connect", return_value=np.ones((2,2))) as search:
            planner._find_route(scene, p, 18)
            planner._find_route(scene, p, 19)
            self.assertEqual(search.call_count, 1)
            scene.start[0] += .01
            planner._find_route(scene, p, 20)
            scene.rectangles[0][0] += .01
            planner._find_route(scene, p, 21)
            self.assertEqual(search.call_count, 3)
            self.assertEqual(planner.hits, 1)
            self.assertTrue(planner._accept(planner.pending[1], "stalled"))
            self.assertIsNone(planner.pending)

    def test_mixed_obstacle_serialization(self):
        from experiments.p4 import case
        from navlab.environment.worlds import save_scene
        with TemporaryDirectory() as folder:
            for followup in (False, True):
                scene, movers = case(80, followup)
                self.assertTrue(save_scene(scene, folder, movers=movers).exists())

    def test_parameters(self):
        parser = argparse.ArgumentParser()
        add_options(parser)
        parser.set_defaults(command="demo", method="rrt_cost", show=False, seed=0, algorithm_seed=17)
        args = parser.parse_args(["--max-iterations","450","--wait-seconds","1.4"])
        p = parse_options(args)["rrt_cost"]
        self.assertEqual((p.max_iterations,p.wait_seconds), (450,1.4))
        args.method = "rrt_guided"
        with self.assertRaises(ValueError):
            parse_options(args)
        for opts in (["--wait-seconds","8"], ["--switch-penalty","nan"],
                     ["--speed","0"], ["--goal-bias","2"], ["--route-speed","0"]):
            with self.assertRaises(ValueError):
                parse_options(parser.parse_args(opts))

    def test_compare_applies_overrides(self):
        with TemporaryDirectory() as folder, patch.object(runner, "KINDS", ("narrow",)), \
                patch.object(runner, "SEEDS", [13]), patch.object(runner, "run") as run:
            run.return_value = dict(trace_id="test", failure_reason="")
            p = Parameters(max_iterations=444)
            runner.compare(["rrt_cost","rrt_online"],Path(folder)/"new",parameters={"rrt_cost":p})
            self.assertIs(run.call_args_list[0].args[2],p)
            self.assertIsNone(run.call_args_list[1].args[2])
