"""CLI overrides shared by demo and paired comparisons."""
from .methods import load_method

OPTIONS = {
    "route_search": (str, "Online route search: astar, rrt or none"),
    "local_control": (str, "Point cloud control: dwa, mppi, apf, wall or virtual"),
    "dwa_horizon": (float, "Scan DWA prediction horizon (seconds)"),
    "dwa_path_weight": (float, "Scan DWA endpoint path deviation weight"),
    "apf_profile": (str, "Guided scan APF: base or slow (lower repulsion, gap speed cap)"),
    "cell": (float, "Frontier grid cell size (0.1 or 0.05 m)"),
    "range_m": (float, "Static LiDAR maximum range (m)"),
    "policy": (str, "Frontier ranking: basic, wide, lookahead or steady"),
    "horizon": (float, "DWA prediction duration (s)"),
    "path_weight": (float, "A* DWA path deviation weight"),
    "path_cost_mode": (str, "A* DWA deviation metric: end, mean or max"),
    "steering_accel": (float, "Paired EXACT-MPPI prediction angular acceleration limit (rad/s^2)"),
    "cruise_fraction": (float, "Fraction of paired EXACT-MPPI proposals at maximum speed"),
    "paired_margin": (float, "Soft obstacle clearance for paired EXACT-MPPI (m)"),
    "footprint": (str, "EXACT-MPPI footprint: polygon or circle"),
    "profile": (str, "EXACT-MPPI cost profile: base, cruise, smooth, bounded or paired"),
    "batch_size": (int, "EXACT-MPPI trajectory samples"),
    "time_steps": (int, "EXACT-MPPI prediction steps"),
    "guidance": (str, "Point-cloud planner reference: direct goal or rrt"),
    "max_iterations": (int, "Initial RRT iteration limit"),
    "step_size": (float, "RRT extension distance (m)"),
    "goal_bias": (float, "Goal sampling probability"),
    "passage_bias": (float, "Base passage sampling probability"),
    "path_margin": (float, "Extra global clearance (m)"),
    "buffer_rate": (float, "Extra prediction margin per second (m/s)"),
    "wait_seconds": (float, "Stationary blockage threshold (s)"),
    "stall_seconds": (float, "No progress threshold (s)"),
    "retry_seconds": (float, "Initial replan retry interval (s)"),
    "replan_iterations": (int, "Iteration limit per retry"),
    "max_wait": (float, "Accept a feasible bypass after this delay (s)"),
    "route_speed": (float, "Speed estimate used in cost comparison (m/s)"),
    "switch_penalty": (float, "Cost of changing routes (s)"),
}


def add_options(parser):
    group = parser.add_argument_group("planner overrides for demo and compare")
    for key, (cast, description) in OPTIONS.items():
        flag = "--path-cost" if key == "path_cost_mode" else "--"+key.replace("_", "-")
        group.add_argument(flag, dest=key, type=cast, help=description)
    parser.add_argument("--speed", type=int, help="Render every N control steps (demo only)")
    parser.add_argument("--show-path", action="store_true", help="Show active global route in demo")


def parse_options(args):
    if args.command != "demo" and (args.show or args.show_path or args.speed is not None):
        raise ValueError("--show, --show-path and --speed require demo")
    if args.speed is not None and args.speed < 1:
        raise ValueError("--speed must be a positive integer")
    if (args.seed is not None and args.seed < 0) or (args.algorithm_seed is not None and args.algorithm_seed < 0):
        raise ValueError("Seeds must be nonnegative")
    if args.command == "compare" and args.seed is not None:
        raise ValueError("--seed is for demo. compare uses fixed map seeds")
    if args.show_path and args.method in {"dwa", "apf", "apf_escape", "apf_virtual"}:
        raise ValueError(f"{args.method} does not produce a global route")
    overrides = {key: vars(args)[key] for key in OPTIONS if vars(args)[key] is not None}
    if not overrides:
        return {}
    if args.command not in ("demo","compare"):
        raise ValueError("Planner overrides require demo or compare")
    result = {}
    for name in ([args.method] if args.command=="demo" else args.methods or []):
        if "horizon" in overrides and name not in {"dwa", "astar_dwa"}:
            raise ValueError("--horizon requires dwa or astar_dwa")
        if {"path_weight", "path_cost_mode"} & overrides.keys() and name != "astar_dwa":
            raise ValueError("Path deviation settings require astar_dwa")
        if "path_cost_mode" in overrides and overrides.get("path_weight", 0) <= 0:
            raise ValueError("--path-cost requires a positive --path-weight")
        plugin = load_method(name)
        unsupported = overrides.keys()-plugin.Parameters().dict().keys()
        if unsupported:
            raise ValueError(f"{name} does not support {sorted(unsupported)}")
        result[name] = plugin.Parameters(**overrides)
    return result
