r"""Run with .venv\Scripts\python.exe run.py --help."""
import argparse
from navlab.methods import METHODS
from navlab.cli_options import add_options, parse_options
from navlab.environment.obstacles import DYNAMIC_KINDS
from navlab.environment.doorways import DOOR_KINDS


def main():
    parser=argparse.ArgumentParser(description="IR-SIM course A navigation mini-project")
    parser.add_argument("command",choices=["pilot","evaluate","demo","report","verify","compare",
                                           "evaluate-third","verify-third"])
    parser.add_argument("--scene",choices=["random","u_shape","narrow",*DYNAMIC_KINDS,*DOOR_KINDS],default="u_shape")
    parser.add_argument("--suite",choices=["static","dynamic","doors"],default="static",help="Maps for compare")
    parser.add_argument("--seed",type=int,help="Demo map seed (default 1000)")
    parser.add_argument("--method",choices=METHODS,default="astar_dwa",help="Method for demo")
    parser.add_argument("--methods",choices=METHODS,nargs="+",help="Methods for compare")
    parser.add_argument("--algorithm-seed",type=int,help="Planner RNG seed for demo/compare (default: map seed)")
    parser.add_argument("--output",help="New directory for demo/compare/evaluate-third, existing run for verify-third")
    parser.add_argument("--repetitions",type=int,default=3,help="RRT seeds 0..N-1 per map in evaluate-third")
    parser.add_argument("--show",action="store_true",help="Open IR-SIM interactive window for demo")
    add_options(parser)
    args=parser.parse_args()
    try:
        params = parse_options(args)
    except ValueError as error:
        parser.error(str(error))
    if args.command=="report":
        from navlab.evaluation.reporting import build
        build()
    elif args.command=="verify":
        from navlab.evaluation.verification import verify
        verify()
    elif args.command=="evaluate-third":
        from navlab.evaluation.third_experiment import evaluate_third
        evaluate_third(args.output,args.repetitions)
    elif args.command=="verify-third":
        from navlab.evaluation.third_experiment import verify_saved
        verify_saved(args.output)
    else:
        from navlab.evaluation import runner
        if args.command=="compare":
            if not args.output or len(set(args.methods or [])) < 2 or len(set(args.methods)) != len(args.methods):
                parser.error("compare requires --output and at least two distinct --methods without repeats")
            runner.compare(args.methods,args.output,args.algorithm_seed,args.suite,parameters=params)
        elif args.command=="pilot":
            runner.pilot()
        elif args.command=="evaluate":
            runner.evaluate()
        else:
            runner.demo(args.scene,1000 if args.seed is None else args.seed,args.method,args.show or args.show_path or args.speed is not None,
                        args.algorithm_seed, parameters=params.get(args.method),
                        show_path=args.show_path, speed=args.speed or 1, output=args.output)


if __name__=="__main__":
    main()
