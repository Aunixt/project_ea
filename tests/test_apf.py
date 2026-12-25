import math
import unittest

import numpy as np

from navlab.environment.worlds import Scene, DT, RADIUS, generate, wrap
from navlab.methods import load_method
from navlab.methods.apf import APF, Parameters
from navlab.methods.apf.planner import velocity
from navlab.methods.apf.recovery import RecoveryParameters, Stagnation


METHODS = ("apf", "apf_escape", "apf_virtual")


class APFTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene("test", 0, [10., 6., math.pi/2], [10., 17., 0.],
                           [[5., 10., 8.6, 0.8], [15., 10., 8.6, 0.8]])
        self.p = Parameters()
        self.apf = APF(self.scene, self.p)

    def test_negative_gradient_at_corner_and_face(self):
        def potential(q):
            u = self.p.k_att * math.dist(q, self.scene.goal[:2])**2/2
            for x, y, w, h in self.scene.rectangles:
                rho = math.hypot(max(0., abs(q[0]-x)-w/2),
                                 max(0., abs(q[1]-y)-h/2)) - RADIUS
                u += self.p.k_rep * max(0., 1/rho-1/self.p.influence)**2 / 2
            return u

        for q in (np.array([10., 9.35]), np.array([9.9, 9.3]), np.array([8., 8.7])):
            h = 1e-6
            numeric = [(potential(q-a*h)-potential(q+a*h))/(2*h) for a in np.eye(2)]
            rep, gap = self.apf.repulsion(q)
            self.assertGreater(gap, 0)
            np.testing.assert_allclose(self.apf.force(q, self.apf.goal, rep), numeric, atol=1e-6)
        rep, _ = self.apf.repulsion((10., 9.35))
        self.assertAlmostEqual(rep[0], 0.)
        self.assertLess(rep[1], 0.)

    def test_boundary_cutoff_and_contact_are_finite(self):
        self.assertGreater(self.apf.repulsion((0.5, 5.))[0][0], 0.)
        self.assertEqual(self.apf.repulsion((10., 6.))[0], (0., 0.))
        self.assertEqual(self.apf.decide([5., 10., 0.], [0., 0.]), (0., 0.))

    def test_zero_force_turn_wrap_and_braking(self):
        np.testing.assert_allclose(velocity((0., 0.), 0, [1., 1.5], self.p), [.85, 1.2])
        np.testing.assert_allclose(velocity((-1., 0.), 0, [0., 0.], self.p), [0., -.3])
        self.assertAlmostEqual(velocity((-1., 0.), -math.pi+.01, [0., 0.], self.p)[1], -.02)

    def test_detector_suppresses_turning_and_resets(self):
        d = Stagnation(RecoveryParameters())
        self.assertFalse(any(d.update((5, 5), 3, .4, 3-i*.05) for i in range(40)))
        self.assertTrue(any(d.update((5, 5), 3, .4, 0) for _ in range(12)))
        d.reset(10)
        self.assertFalse(any(d.update((5, 5), 3, .4, 0) for _ in range(40)))
        d.reset(0)
        self.assertFalse(any(d.update((5, 5), .4, .4, 0) for _ in range(100)))

    def test_independent_recovery_on_development_map(self):
        scene = generate("u_shape", 12)
        runs = {}
        for name in METHODS:
            plugin = load_method(name)
            ctrl, path = plugin.build(scene, plugin.Parameters(), 12)
            self.assertIsNone(path)
            state, prev = np.array(scene.start), np.zeros(2)
            trace, modes = [], set()
            for _ in range(1200):
                v, w = ctrl.decide(state, prev)
                self.assertLessEqual(abs(v-prev[0]), .15+1e-8)
                self.assertLessEqual(abs(w-prev[1]), .30+1e-8)
                trace.append([v, w])
                modes.add(getattr(ctrl, "mode", "apf"))
                prev = [v, w]
                state += DT * np.array([v*math.cos(state[2]), v*math.sin(state[2]), w])
                state[2] = wrap(state[2])
                if math.dist(state[:2], scene.goal[:2]) < 0.3:
                    break
            runs[name] = trace
            self.assertEqual(len(trace) < 1200, name != "apf")
            if name != "apf":
                self.assertIn("wall" if name == "apf_escape" else "virtual", modes)
                np.testing.assert_allclose(trace[:35], runs["apf"][:35])
                other, _ = plugin.build(scene, plugin.Parameters(), 12)
                self.assertEqual(other.triggers, 0)
                self.assertEqual(other.mode, "apf")
