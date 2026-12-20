"""EXACT-MPPI for the static assignment-A differential-drive robot."""
from .parameters import Parameters
from .planner import build


def trace_tag(parameters, seed):
    suffix = "" if (parameters.footprint, parameters.batch_size, parameters.time_steps) == (
        "polygon", 128, 30) else f"_{parameters.footprint}_k{parameters.batch_size}_t{parameters.time_steps}"
    if parameters.profile != "base":
        suffix += f"_{parameters.profile}"
    if parameters.cruise_fraction or parameters.paired_margin != 0.32:
        suffix += f"_v{parameters.cruise_fraction}_m{parameters.paired_margin}"
    if parameters.steering_accel != 3.:
        suffix += f"_a{parameters.steering_accel}"
    return f"{parameters.guidance}_s{seed}{suffix}"
