"""P1 regression tests use development fixtures rather than the new test suite."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

from navlab.environment.worlds import Scene, generate
from navlab.evaluation.p1_sampling import check_path
from navlab.evaluation.runner import run
from navlab.methods import PlanningFailure
from navlab.methods.rrt_guided import Parameters, AdaptivePursuit, build
from navlab.methods.rrt_connect import rrt_connect
from navlab.methods.rrt_connect.planner import SearchStats
from navlab.methods.rrt_online.motion import dense_path
from navlab.methods.rrt_online.motion import predicted_clearance
from navlab.observation import MovingObstacle, Observation


class P1Tests(unittest.TestCase):
    def test_paired_passage_search_and_stats(self):
        scene = Scene("pilot",0,[2.,3.,0.],[18.,3.,0.],
                      [[10.,4.775,1.,9.55],[10.,15.225,1.,9.55]])
        p = Parameters(max_iterations=200)
        stats = SearchStats()
        path = rrt_connect(scene,p,1,adaptive=True,guided=True,stats=stats)
        np.testing.assert_array_equal(path,build(scene,p,1)[1])
        check_path(scene,path,p.path_margin)
        self.assertGreater(stats.passage_draws,0)
        self.assertGreater(stats.traversals,0)
        self.assertLessEqual(stats.iterations,200)
        self.assertGreaterEqual(stats.edge_checks,stats.nodes-2)
        scene.rectangles = [[10.,10.,1.,20.]]
        with self.assertRaises(PlanningFailure):
            build(scene,p,1)

    def test_guidance_cannot_tunnel_through_third_obstacle(self):
        scene = Scene("wall",0,[2.,3.,0.],[18.,3.,0.],
                      [[10.,4.775,1.,9.55],[10.,15.225,1.,9.55],[10.,10.,.05,.95]])
        with self.assertRaises(PlanningFailure):
            build(scene,Parameters(max_iterations=200),2)

    def test_speed_cap_and_isolated_path(self):
        scene = generate("u_shape",12)
        p = Parameters(adaptive_sampling=False)
        planner,path = build(scene,p,0)
        np.testing.assert_array_equal(path,rrt_connect(scene,seed=0))
        self.assertIsInstance(planner, AdaptivePursuit)
        a,b = np.array([2.,2.]),np.array([2.5,2.])
        self.assertAlmostEqual(planner.speed_limit(a,b,0),1.)
        self.assertLess(planner.speed_limit(a,b,2.),.8)
        self.assertLess(planner.speed_limit([.45,2.],[.45,2.5],0),1.)
        for kwargs in (dict(speed_limit=1.1), dict(lateral_acceleration=0.)):
            with self.assertRaises(ValueError):
                Parameters(**kwargs)

    def test_fusion_retains_vertices_and_max_spacing(self):
        path = np.array([[0.,0.],[1.37,0.],[1.37,0.],[1.37,2.]])
        guide = dense_path(path)
        self.assertTrue(any(np.array_equal(x,path[1]) for x in guide))
        np.testing.assert_array_equal(guide[[0,-1]],path[[0,-1]])
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(guide,axis=0),axis=1)),.2+1e-10)
        np.testing.assert_array_equal(dense_path(path[:1]),path[:1])

    def test_relative_segments_match_independent_geometry(self):
        rng = np.random.default_rng(102)
        position = np.array([3.,4.])
        paths = position + np.cumsum(rng.uniform(-.1,.1,(12,20,2)),axis=1)
        obs = Observation(0.,.1,(MovingObstacle(0,(3.7,4.2),(-.7,0.),.3),
                                  MovingObstacle(1,(3.,4.8),(0.,-.2),.25)))
        for predict in [True,False]:
            expected = []
            for path in paths:
                full = np.vstack([position,path])
                expected.append(min(Point(0,0).distance(LineString(
                    full - o.position - np.arange(len(full))[:,None]*.1*np.array(o.velocity)*predict
                )) - (.2+o.radius) for o in obs.obstacles))
            np.testing.assert_allclose(predicted_clearance(position,paths,obs,predict),expected,atol=1e-10)

    def test_first_step_cannot_jump_over_contact(self):
        obs = Observation(0.,1.,(MovingObstacle(0,(1.,0.),(-2.,0.),.3),))
        paths = np.zeros((1,1,2))
        self.assertAlmostEqual(predicted_clearance(np.zeros(2),paths,obs,True)[0],-.5)
        self.assertAlmostEqual(predicted_clearance(np.zeros(2),paths,obs,False)[0],.5)

    def test_prediction_and_static_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            row = run(generate("head_on",3002),"rrt_online",None,folder)
            self.assertEqual(row["success"],1)
            self.assertGreater(row["min_dynamic_clearance_m"],0.)
            paths = []
            for method in ["rrt_cached","rrt_online"]:
                row = run(generate("narrow",13),method,None,folder)
                with np.load(Path(folder)/(row["trace_id"]+".npz")) as trace:
                    paths.append(trace["states"])
            np.testing.assert_array_equal(*paths)
