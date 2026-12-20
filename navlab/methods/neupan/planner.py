"""NeuPAN with the existing assignment-A circle checkpoint (static scenes)."""
from hashlib import sha256
from inspect import signature

import numpy as np
import torch
import neupan as backend

from .common import MODEL, planner_config

from ...environment.worlds import DT
from .. import PlanningFailure
from .._lidar import StaticLidar
from .._point_cloud import limit_command, reference_path, route_poses


class NeuPANController:
    def __init__(self, model, lidar, checkpoint_sha256):
        self.model = model
        self.lidar = lidar
        self.checkpoint_sha256 = checkpoint_sha256
        self.no_safe_steps = 0

    def decide(self, state, previous, observation=None):
        if observation is not None and observation.obstacles:
            raise ValueError("NeuPAN here only supports static obstacles")
        points = self.lidar.points(state)
        with torch.no_grad():
            action, info = self.model(state.reshape(3, 1), points)
        self.no_safe_steps += int(info["stop"])
        raw = np.asarray(action, dtype=float).reshape(2)
        if not np.isfinite(raw).all():
            raise ValueError("NeuPAN returned a non-finite command")
        return limit_command(raw, previous)

    def navigation_metrics(self):
        return {"model_sha256": self.checkpoint_sha256}


def build(scene, parameters, seed, *, shared_path=None):
    if scene.kind not in ("random", "u_shape", "narrow"):
        raise PlanningFailure("NeuPAN here only supports static obstacles")

    path = reference_path(scene, parameters.guidance, seed, shared_path)
    checkpoint = MODEL
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing assignment-A DUNE checkpoint: {checkpoint}")
    config = planner_config()
    config["ipath"]["waypoints"] = [list(scene.goal)]
    config["pan"]["dune_checkpoint"] = str(checkpoint)
    config["adjust"].update(d_min=parameters.d_min, d_max=parameters.d_max)
    for source, target in (("robot", "robot_kwargs"), ("ipath", "ipath_kwargs"),
                           ("pan", "pan_kwargs"), ("adjust", "adjust_kwargs")):
        config[target] = config.pop(source)

    # The circle checkpoint expects the adapted, normalized polygon half-spaces.
    from neupan.robot import robot
    if not {"min_speed", "normalize_halfspaces"} <= signature(robot).parameters.keys():
        raise RuntimeError("The installed NeuPAN lacks the assignment-A robot adaptation")

    torch.set_num_threads(1)
    model = backend.neupan(**config).eval()
    if parameters.guidance == "direct":
        model.set_initial_path_from_state(np.asarray(scene.start).reshape(3, 1))
    else:
        poses = route_poses(path, spacing=DT * config["ref_speed"])
        model.set_initial_path([np.r_[pose, 1.0].reshape(4, 1) for pose in poses])
    lidar = StaticLidar(scene.rectangles, parameters.beams, parameters.range_m)
    controller = NeuPANController(model, lidar, sha256(checkpoint.read_bytes()).hexdigest())
    return controller, path if parameters.guidance != "direct" else None
