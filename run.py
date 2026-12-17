r"""Run with .venv\Scripts\python.exe run.py --help."""
import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description="IR-SIM course A navigation mini-project")
    parser.add_argument("command",choices=["pilot","evaluate","demo","report","verify","dwa-study","dwa-report",
                                          "sensitivity","sensitivity-report"])
    parser.add_argument("--path-weight", type=float, help="Deviation penalty per metre for astar_dwa demos")
    parser.add_argument("--path-cost", choices=["end","mean","max"], help="Aggregation for positive path weight")
    parser.add_argument("--horizon", type=float, help="Prediction time in seconds (demo)")
    parser.add_argument("--output", type=Path, help="Separate results directory for study or report")
    parser.add_argument("--scene",choices=["random","u_shape","narrow"],default="u_shape")
    parser.add_argument("--seed",type=int,default=1000)
    parser.add_argument("--method",choices=["dwa","astar_dwa"],default="astar_dwa")
    parser.add_argument("--show",action="store_true",help="Open IR-SIM interactive window for demo")
    args=parser.parse_args()
    if args.path_weight is not None and (args.command != "demo" or args.method != "astar_dwa"):
        parser.error("--path-weight requires demo --method astar_dwa")
    if args.path_cost and (args.path_weight is None or args.path_weight <= 0):
        parser.error("--path-cost requires a positive --path-weight")
    if args.horizon is not None and args.command != "demo":
        parser.error("--horizon is only available for demo")
    if args.output and args.command not in ("sensitivity","sensitivity-report","dwa-study","dwa-report"):
        parser.error("--output requires a DWA study or report command")
    if args.command in ("sensitivity","sensitivity-report"):
        from navlab.sensitivity import FOLDER, study
        folder = args.output or FOLDER
        if args.command == "sensitivity":
            study(folder)
        from navlab.sensitivity_report import build
        build(folder)
    elif args.command in ("dwa-study", "dwa-report"):
        from navlab.dwa_study import STUDY, study, report
        folder = args.output or STUDY
        if args.command == "dwa-study":
            study(folder)
        report(folder)
    elif args.command=="report":
        from navlab.reporting import build
        build()
    elif args.command=="verify":
        from navlab.verification import verify
        verify()
    else:
        from navlab import runner
        if args.command=="pilot":
            runner.pilot()
        elif args.command=="evaluate":
            runner.evaluate()
        else:
            runner.demo(args.scene,args.seed,args.method,args.show,args.path_weight or 0.0,
                        args.path_cost or "end",3.0 if args.horizon is None else args.horizon)


if __name__=="__main__":
    main()
