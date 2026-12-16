r"""Run with .venv\Scripts\python.exe run.py --help."""
import argparse


def main():
    parser=argparse.ArgumentParser(description="IR-SIM course A navigation mini-project")
    parser.add_argument("command",choices=["pilot","evaluate","demo","report","verify","evaluate-third","verify-third"])
    parser.add_argument("--scene",choices=["random","u_shape","narrow"],default="u_shape")
    parser.add_argument("--seed",type=int,default=1000)
    parser.add_argument("--method",choices=["dwa","astar_dwa","rrt_connect"],default="astar_dwa")
    parser.add_argument("--algorithm-seed",type=int,default=None,help="RRT RNG seed; defaults to scene seed in demo")
    parser.add_argument("--output",default=None,help="Fresh output directory for evaluate-third")
    parser.add_argument("--repetitions",type=int,default=3,help="RRT seeds 0..N-1 per map in evaluate-third")
    parser.add_argument("--show",action="store_true",help="Open IR-SIM interactive window for demo")
    args=parser.parse_args()
    if args.command=="report":
        from navlab.reporting import build
        build()
    elif args.command=="verify":
        from navlab.verification import verify
        verify()
    elif args.command=="evaluate-third":
        from navlab.third_experiment import evaluate_third
        evaluate_third(args.output,args.repetitions)
    elif args.command=="verify-third":
        from navlab.third_experiment import verify_saved
        verify_saved(args.output)
    else:
        from navlab import runner
        if args.command=="pilot":
            runner.pilot()
        elif args.command=="evaluate":
            runner.evaluate()
        else:
            runner.demo(args.scene,args.seed,args.method,args.show,args.algorithm_seed)


if __name__=="__main__":
    main()
