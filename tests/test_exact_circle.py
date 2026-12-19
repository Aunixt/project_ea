"""Optional tests for the JAX circle extension on the assignment-A checkout."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np


@unittest.skipUnless(find_spec("exact_mppi"), "requires the optional EXACT-MPPI backend")
class CircleTests(unittest.TestCase):
    def test_rejects_dynamic_scene(self):
        from navlab.environment.worlds import Scene
        from navlab.methods import PlanningFailure, load_method

        plugin = load_method("exact_mppi")
        with self.assertRaises(PlanningFailure):
            plugin.build(Scene("crossing", 4, [2., 2., 0.], [6., 2., 0.], []), plugin.Parameters(), 0)

    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp
        from exact_mppi.mppi_jax.models import footprint
        if not hasattr(footprint, "Circle"):
            raise unittest.SkipTest("apply circle.patch for the circle extension")
        cls.circle = footprint.Circle(0.2)
        cls.jnp = jnp

    def test_batch_matches_numpy_and_masks_padding(self):
        jnp = self.jnp
        rng = np.random.default_rng(17)
        xy = rng.uniform(-2, 2, (128, 30, 2))
        points = rng.uniform(-3, 3, (180, 2))
        keep = rng.random(180) > .4
        expected = np.linalg.norm(xy[..., None, :] - points[keep], axis=-1).min(-1) - .2
        actual = self.circle.distances(jnp.asarray(xy[..., 0]), jnp.asarray(xy[..., 1]),
                                       jnp.asarray(points), jnp.asarray(keep))
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_boundary_and_no_returns(self):
        jnp = self.jnp
        x = jnp.array([0., .2, .25])
        args = x, jnp.zeros_like(x), jnp.array([[0., 0.], [.25, 0.]])
        np.testing.assert_allclose(self.circle.distances(*args, jnp.array([1, 0])),
                                   [-.2, 0., .05], atol=1e-7)
        self.assertTrue(np.all(self.circle.distances(*args, jnp.zeros(2)) > 1e10))

    def test_paired_rollouts_are_feasible_and_symmetrical(self):
        from exact_mppi.mppi_jax.models.state import reset_State
        from navlab.environment.worlds import generate
        from navlab.methods.exact_mppi import Parameters, build

        with self.assertRaises(ValueError):
            Parameters(profile="paired", batch_size=7)
        params = Parameters(profile="paired", footprint="circle", batch_size=128, time_steps=15)
        planner, _ = build(generate("random", 2000), params, 17)
        opt = planner.model.optimizer_
        _, state, _ = opt.generateNoisedTrajectories(opt.key_, reset_State(128, 15),
                                                     opt.control_sequence_)
        np.testing.assert_allclose(state.vx[:64], state.vx[64:])
        np.testing.assert_allclose(state.wz[:64], -state.wz[64:])
        self.assertGreater(float(state.vx.max()), 0.)
        for values, lo, hi, step in ((state.vx, 0., 1., .15), (state.wz, -1.5, 1.5, .3)):
            self.assertTrue(np.all((values >= lo) & (values <= hi)))
            self.assertTrue(np.all(np.abs(np.diff(values, axis=1)) <= step + 1e-6))

    def test_cruise_proposals_ramp_and_keep_slow_alternatives(self):
        from exact_mppi.mppi_jax.models.state import reset_State
        from navlab.environment.worlds import generate
        from navlab.methods.exact_mppi import Parameters, build

        for kwargs in (dict(cruise_fraction=1.), dict(cruise_fraction=-.1), dict(steering_accel=4.)):
            with self.assertRaises(ValueError):
                Parameters(profile="paired", **kwargs)
        with self.assertRaises(ValueError):
            Parameters(profile="base", cruise_fraction=.75)
        params = Parameters(profile="paired", footprint="circle", batch_size=128, time_steps=15,
                            cruise_fraction=.75, paired_margin=.33, steering_accel=2.)
        planner, _ = build(generate("narrow", 2000), params, 17)
        opt = planner.model.optimizer_
        _, state, _ = opt.generateNoisedTrajectories(opt.key_, reset_State(128, 15),
                                                     opt.control_sequence_)
        v = np.asarray(state.vx)
        np.testing.assert_allclose(v[:48], np.tile(np.minimum(1., np.arange(15)*.15), (48, 1)),
                                   atol=1e-6)
        self.assertTrue(np.any(v[48:64, -1] < .5))
        np.testing.assert_allclose(v[:64], v[64:])
        np.testing.assert_allclose(state.wz[:64], -state.wz[64:])
        self.assertLessEqual(float(np.abs(np.diff(state.wz, axis=1)).max()), .200001)

    def test_validator_rejects_close_points_at_any_yaw(self):
        from exact_mppi.mppi_jax.optimal_trajectory_validator import (
            OptimalTrajectoryValidator, ValidationResult,
        )
        validator = OptimalTrajectoryValidator(SimpleNamespace(model_dt=.1, time_steps=30),
                                               collision_margin_distance=.01)
        jnp = self.jnp
        trajectory = jnp.zeros((30, 3)).at[:, 2].set(jnp.linspace(-3., 3., 30))
        for distance, expected in ((.19, ValidationResult.SOFT_RESET), (.205, ValidationResult.SOFT_RESET),
                                   (.22, ValidationResult.SUCCESS)):
            status, gap = validator.validateTrajectory(
                trajectory, jnp.array([[0., distance]]), jnp.ones(1), self.circle)
            self.assertEqual(int(status), expected)
            self.assertAlmostEqual(float(gap), distance - .2, places=6)
