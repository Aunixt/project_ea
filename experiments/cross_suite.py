"""Run the versioned cross matrix; each batch is also runnable with lidar_cross."""
import argparse
from pathlib import Path
import subprocess
import sys


SIX = "--methods astar_dwa rrt_dwa astar_mppi rrt_mppi astar_apf rrt_apf"
FORCE = "--methods none_apf none_wall astar_virtual astar_apf rrt_apf none_dwa"
DW = "--methods astar_dwa rrt_dwa"
SHORT = DW+" --dwa-horizon 1.5"
SLOW = "--methods astar_apf rrt_apf --apf-profile slow"
HOLD = "--suite random --first 64000 --count 10 "
RUNS = {
    "course": "--suite course",
    "repeat31": "--suite course --seeds 31",
    "repeat73": "--suite course --seeds 73",
    "forces": "--suite course "+FORCE,
    "short": "--suite course "+SHORT,
    "weight": "--suite random "+DW+" --dwa-path-weight 0.4",
    "both": "--suite random "+SHORT+" --dwa-path-weight 0.4",
    "slow": "--suite course "+SLOW,
    "shortrepeat": "--suite course --methods rrt_dwa --dwa-horizon 1.5 --seeds 31 73",
    "stress": "--suite stress "+SIX,
    "stressshort": "--suite stress "+SHORT,
    "stressslow": "--suite stress "+SLOW,
    "holdout": HOLD+SIX,
    "holdshort": HOLD+SHORT,
    "holdslow": HOLD+SLOW,
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--only", nargs="+", choices=RUNS, default=list(RUNS))
    p.add_argument("--previous", type=Path, help="Check trajectories against frontier_20261224/raw")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--skip-audit", action="store_true")
    args = p.parse_args()
    if args.skip_audit and args.audit_only:
        p.error("Select at most one audit override")
    for key in args.only:
        root = args.out/("cross_"+key)
        if not args.audit_only:
            subprocess.run([sys.executable, "-B", "-m", "experiments.lidar_cross",
                            str(root), *RUNS[key].split()], check=True)
        if not args.skip_audit:
            extra = ["--previous", str(args.previous)] if args.previous else []
            subprocess.run([sys.executable, "-B", "-m", "experiments.cross_audit",
                            str(root), *extra], check=True)


if __name__ == "__main__":
    main()
