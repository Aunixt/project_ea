"""Command-line entry point for the shared IR-SIM navigation project."""
import argparse

from navlab.environment.obstacles import DYNAMIC_KINDS
from navlab.methods import METHODS


def main():
    parser = argparse.ArgumentParser(description="IR-SIM navigation experiments")
    parser.add_argument("command", choices=["demo", "compare", "pilot", "evaluate", "verify"])
    parser.add_argument("--scene", choices=["random", "u_shape", "narrow", *DYNAMIC_KINDS],
                        default="u_shape", help="Map for demo")
    parser.add_argument("--suite", choices=["static", "dynamic"], default="static",
                        help="Maps for compare")
    parser.add_argument("--seed", type=int, default=1000, help="Map seed for demo")
    parser.add_argument("--method", choices=METHODS, default="astar_dwa", help="Method for demo")
    parser.add_argument("--methods", choices=METHODS, nargs="+", help="Methods for compare")
    parser.add_argument("--algorithm-seed", type=int, help="Planner seed for demo/compare (default: map seed)")
    parser.add_argument("--output", help="New directory for compare/pilot/evaluate, or evaluate directory for verify")
    parser.add_argument("--show", action="store_true", help="Open the simulator window for demo")
    args = parser.parse_args()

    if args.command == "verify":
        from navlab.evaluation.verification import verify
        verify(args.output)
        return

    from navlab.evaluation import runner
    if args.command == "compare":
        methods = args.methods or []
        if not args.output or len(methods) < 2 or len(set(methods)) != len(methods):
            parser.error("compare requires --output and at least two distinct --methods without repeats")
        runner.compare(methods, args.output, args.algorithm_seed, args.suite)
    elif args.command == "pilot":
        runner.pilot(args.output)
    elif args.command == "evaluate":
        runner.evaluate(args.output)
    else:
        runner.demo(args.scene, args.seed, args.method, args.show, args.algorithm_seed)


if __name__ == "__main__":
    main()
