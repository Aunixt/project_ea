"""DWA branch 2c66694, isolated from the original RRT-compatible DWA."""
from .planner import DWA, Parameters


def build(scene, parameters, seed):
    return DWA(scene, parameters), None
