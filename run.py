r"""Run with .venv\Scripts\python.exe run.py --help."""
import argparse
from navlab.methods import METHODS
from navlab.environment.obstacles import DYNAMIC_KINDS


def main():
    parser=argparse.ArgumentParser(description="IR-SIM course A navigation mini-project")
    parser.add_argument("command",choices=["pilot","evaluate","demo","report","verify","compare"])
    parser.add_argument("--scene",choices=["random","u_shape","narrow",*DYNAMIC_KINDS],default="u_shape")
    parser.add_argument("--suite",choices=["static","dynamic"],default="static",help="Maps for compare")
    parser.add_argument("--seed",type=int,default=1000)
    parser.add_argument("--method",choices=METHODS,default="astar_dwa",help="Method for demo")
    parser.add_argument("--methods",choices=METHODS,nargs="+",help="Methods for compare")
    parser.add_argument("--algorithm-seed",type=int,help="Planner RNG seed for demo/compare (default: map seed)")
    parser.add_argument("--output",help="Fresh output directory for compare")
    parser.add_argument("--show",action="store_true",help="Open IR-SIM interactive window for demo")
    args=parser.parse_args()
    if args.command=="report":
        from navlab.evaluation.reporting import build
        build()
    elif args.command=="verify":
        from navlab.evaluation.verification import verify
        verify()
    else:
        from navlab.evaluation import runner
        if args.command=="compare":
            if not args.output or len(set(args.methods or [])) < 2 or len(set(args.methods)) != len(args.methods):
                parser.error("compare requires --output and at least two distinct --methods without repeats")
            runner.compare(args.methods,args.output,args.algorithm_seed,args.suite)
        elif args.command=="pilot":
            runner.pilot()
        elif args.command=="evaluate":
            runner.evaluate()
        else:
            runner.demo(args.scene,args.seed,args.method,args.show,args.algorithm_seed)


if __name__=="__main__":
    main()
