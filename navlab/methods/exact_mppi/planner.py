"""EXACT-MPPI for the static assignment-A differential-drive robot."""
from pathlib import Path

import exact_mppi as backend
from exact_mppi.mppi_jax.controller import MPPIController
import numpy as np
import yaml

from ...environment.worlds import DT, RADIUS, wrap
from .. import PlanningFailure
from .._lidar import StaticLidar
from .._point_cloud import limit_command, reference_path, route_poses


class ExactMPPI:
    plan_size = 40

    def __init__(self, model, lidar, path, seed):
        self.model = model
        self.lidar = lidar
        self.seed = seed
        self.no_safe_steps = 0
        self.reuse_stationary_failure = False
        self.cached_failure_steps = 0
        self.set_path(path)

    def set_path(self, path):
        """Update only the guide. Keep the optimizer, its history and RNG alive."""
        self.poses = route_poses(path, spacing=0.08)
        self.goal = self.poses[-1]
        self.padded = np.vstack((self.poses, np.repeat(self.poses[-1:], self.plan_size - 1, axis=0)))
        self.index = 0
        self.stationary_failure_pose = None

    def _optimizer_reset_to_zero(self):
        optimizer = self.model.optimizer_
        # In closed loop the fallback resets the RNG to seed 0, clears the
        # control history and sequence, and returns the retry counter to zero.
        sequence = optimizer.control_sequence_
        return optimizer.counter_ == 0 and all(not np.any(value) for value in (
            optimizer.key_, optimizer.control_history_, sequence.vx, sequence.vy, sequence.wz,
        ))

    def navigation_metrics(self):
        return {"cached_failure_steps": self.cached_failure_steps}

    def prepare_backend(self):
        # Compile fixed-size kernels on synthetic data before timing control steps.
        plan = np.column_stack((np.linspace(0., 3., self.plan_size), np.zeros((self.plan_size, 2))))
        self.model.computeVelocityCommands(np.zeros(3), np.zeros(3), plan, plan[-1],
                                           np.array([[0., 3.]]))
        self.model.optimizer_.reset(self.seed)

    def decide(self, state, previous, observation=None):
        if observation is not None and observation.obstacles:
            raise ValueError("EXACT-MPPI here only supports static obstacles")
        return self.command_from_points(state, previous, self.lidar.points(state))

    def command_from_points(self, state, previous, points):
        """Use a single externally supplied scan, in world coordinates."""
        stationary = self.reuse_stationary_failure and not np.any(previous)
        index_before = self.index
        if stationary and np.array_equal(state, self.stationary_failure_pose):
            self.no_safe_steps += 1
            self.cached_failure_steps += 1
            return np.zeros(2)
        started_reset = stationary and self._optimizer_reset_to_zero()
        # Advance along the guide without skipping ahead to a nearby return leg.
        nearby = self.poses[self.index:self.index + 7]
        self.index += int(np.argmin(np.sum((nearby[:, :2] - state[:2]) ** 2, axis=1)))
        plan = self.padded[self.index:self.index + self.plan_size].copy()
        goal = self.goal.copy()
        cos, sin = np.cos(state[2]), np.sin(state[2])
        rotation = np.array([[cos, -sin], [sin, cos]])
        plan[:, :2] = (plan[:, :2] - state[:2]) @ rotation
        plan[:, 2] = wrap(plan[:, 2] - state[2])
        goal[:2] = (goal[:2] - state[:2]) @ rotation
        goal[2] = wrap(goal[2] - state[2])
        local_points = None if points is None else (points.T - state[:2]) @ rotation
        command = np.asarray(self.model.computeVelocityCommands(
            np.zeros(3), np.array([previous[0], 0., previous[1]]), plan, goal, local_points,
        ), dtype=float).reshape(2)
        if not np.isfinite(command).all():
            raise ValueError("EXACT-MPPI returned a non-finite command")
        self.no_safe_steps += int(self.model.optimal_trajectory_ is None)
        if (started_reset and self.index == index_before and self.model.optimal_trajectory_ is None
                and not np.any(command) and self._optimizer_reset_to_zero()):
            # At this fixed point the next unchanged observation has identical
            # optimizer input and RNG state. Actual simulation steps still run.
            self.stationary_failure_pose = state.copy()
        return limit_command(command, previous)


def build(scene, parameters, seed, *, shared_path=None):
    if scene.kind not in ("random", "u_shape", "narrow", "slalom", "trap", "detour",
                          "fork_top", "fork_middle", "fork_bottom"):
        raise PlanningFailure("EXACT-MPPI here only supports static obstacles")
    path = reference_path(scene, parameters.guidance, seed, shared_path)
    lidar = StaticLidar(scene.rectangles, parameters.beams, parameters.range_m)
    planner = make_controller(parameters, seed, path, lidar)
    return planner, path if parameters.guidance != "direct" else None


def make_controller(parameters, seed, path, lidar=None):
    """Build the local optimizer independently of map geometry or global search."""
    template = Path(backend.__file__).resolve().parents[1] / "example/map3_tshape/planner.yaml"
    if not template.is_file():
        raise FileNotFoundError("Install the EXACT-MPPI checkout's EXACT_MPPI_core in editable mode")
    config = yaml.safe_load(template.read_text(encoding="utf-8"))["MPPI"]
    config.update(motion_model="diff", model_dt=DT, time_steps=parameters.time_steps,
                  batch_size=parameters.batch_size, max_obs_num=parameters.max_obs_num,
                  vx_min=0., vx_max=1., wz_max=1.5, ax_max=1.5, ax_min=-1.5,
                  az_max=3., vx_std=0.45, wz_std=0.8, debug=False, seed=seed)
    critics = config["Critics"]
    critics["PathAlignCritic"]["offset_from_furthest"] = 12
    critics["PathFollowCritic"]["offset_from_furthest"] = 10
    # The authored Map 3 configuration can reverse. Use its forward-heading
    # critic for the assignment robot, which has to turn before driving forward.
    critics["PathAngleCritic"].update(enabled=True, mode=0, cost_weight=5.0, offset_from_furthest=10)
    critics["GoalCritic"]["threshold_to_consider"] = 1.0
    critics["GoalAngleCritic"]["enabled"] = False
    if parameters.profile != "base":
        # A soft speed preference inside the rollout cost, never a minimum
        # command. Keep stop/turn candidates and the original hard validator.
        critics["VelocityDeadbandCritic"].update(
            enabled=True, deadband_velocities=[0.98, 0., 0.], cost_weight=5.)
        critics["ObstaclesCritic"]["collision_margin_distance"] = 0.25
        config.update(vx_std=0.30, wz_std=0.55)
        if parameters.profile in ("smooth", "bounded", "paired"):
            # Reduce steering jitter and encourage larger corner clearances.
            config.update(wz_std=0.38, temperature=0.6)
            critics["ObstaclesCritic"]["collision_margin_distance"] = 0.32
    if parameters.profile in ("bounded", "paired"):
        config.update(bound_samples=True, pair_steering=parameters.profile == "paired")
    if parameters.profile == "paired":
        config.update(cruise_fraction=parameters.cruise_fraction, az_max=parameters.steering_accel)
        critics["ObstaclesCritic"]["collision_margin_distance"] = parameters.paired_margin
    model = MPPIController(**config)
    if parameters.cruise_fraction and not hasattr(model.optimizer_, "cruise_fraction_"):
        raise RuntimeError("Apply the latest circle.patch to enable cruise proposals")
    if config.get("bound_samples") and not getattr(model.optimizer_, "bound_samples_", False):
        raise RuntimeError("The bounded rollout profiles require the updated circle.patch")
    if parameters.footprint == "circle":
        try:
            from exact_mppi.mppi_jax.models.footprint import Circle
        except ImportError as exc:
            raise ImportError("Apply navlab/methods/exact_mppi/circle.patch to EXACT-mppi first") from exc
        model.footprint_ = Circle(RADIUS)
    else:
        angles = np.arange(16) * (2 * np.pi / 16)
        vertices = RADIUS / np.cos(np.pi / 16) * np.column_stack([np.cos(angles), np.sin(angles)])
        model.setPolygonFootprint([vertices])
    planner = ExactMPPI(model, lidar, path, seed)
    planner.reuse_stationary_failure = parameters.reuse_stationary_failure and parameters.guidance == "direct"
    return planner
