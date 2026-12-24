"""IR-SIM: paired oracle/point-cloud trials with the same local controller."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import subprocess

import jax
import numpy as np

from navlab.environment.worlds import ROOT
from navlab.evaluation.runner import run, write_csv
from navlab.methods.frontier_mppi import Parameters
from .frontier_scenes import fixture, FORKS, STRESS


def design(args):
    if args.suite == "original":
        return [("random", 42000+i) for i in range(10)]
    if args.suite == "holdout":
        return [("random", 64000+i) for i in range(10)]
    if args.suite == "stress":
        return [(kind, 65000+i) for i in range(5) for kind in STRESS]
    if args.suite == "pilot":
        return [(kind, 61000+i) for i in range(2) for kind in STRESS]
    if args.suite == "forks":
        return [(kind, 67000+i) for i in range(5) for kind in FORKS]
    return [(args.suite, args.first+i) for i in range(args.count)]


def metadata(args, scenes):
    def git(*parts):
        return subprocess.check_output(["git", *parts], cwd=ROOT, text=True).strip()

    files = [*sorted((ROOT/"navlab").rglob("*.py")), Path(__file__),
             Path(__file__).with_name("frontier_scenes.py")]
    return dict(suite=args.suite, maps=scenes, seeds=args.seeds, policies=args.policies,
                range_m=args.range_m, revision=git("rev-parse", "HEAD"),
                device=jax.devices()[0].device_kind, processor=platform.processor(),
                python=platform.python_version(), platform=platform.system(),
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                    "MKL_NUM_THREADS", "JAX_PLATFORMS")},
                versions={k: importlib.metadata.version(k) for k in
                          ["ir-sim", "numpy", "jax", "jaxlib", "scipy", "shapely"]},
                sources={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in files})


def episode(scene, policy, seed, folder, radius):
    full = policy == "known"
    method = "exact_mppi" if full else "frontier_mppi"
    config = Parameters(policy="wide" if full else policy, range_m=radius)
    params = config.local() if full else config
    # Each method sees the same scan format, vehicle, motion limits and stopping budget.
    row = run(scene, method, params, folder, algorithm_seed=seed)
    with np.load(folder / (row["trace_id"] + ".npz")) as trace:
        times = trace["decision_ms"]
        dw = np.diff(trace["applied"][:, 1], prepend=0.) / .1
        row.update(policy=policy, range_m=radius, decisions=len(times),
                   p95_ms=float(np.percentile(times, 95)) if len(times) else "",
                   over100=int((times > 100).sum()),
                   angular_rms=float(np.sqrt(np.mean(dw**2))) if len(dw) else "")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--suite", choices=("original", "holdout", "pilot", "stress", "forks",
                                       "random", "narrow", "u_shape", *STRESS), default="original")
    p.add_argument("--first", type=int, default=62000)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 31, 73])
    p.add_argument("--policies", nargs="+", choices=("known", "basic", "wide", "lookahead", "steady"),
                   default=["known", "wide"])
    p.add_argument("--range-m", type=float, default=6.)
    args = p.parse_args()
    if any(len(set(x)) != len(x) for x in (args.seeds, args.policies)) or args.count <= 0:
        p.error("Use unique seeds and policies, and a positive count")
    logging.disable(logging.WARNING)
    maps = design(args)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"design.json").write_text(json.dumps(metadata(args, maps), indent=2), encoding="utf-8")
    rows = []
    total = len(args.seeds)*len(maps)*len(args.policies)
    for k, seed in enumerate(args.seeds):
        for i, (kind, map_id) in enumerate(maps):
            scene = fixture(kind, map_id)
            j = (i+k) % len(args.policies)
            for policy in args.policies[j:] + args.policies[:j]:
                row = episode(scene, policy, seed, args.output/policy, args.range_m)
                rows.append(row)
                write_csv(rows, args.output/"episodes.csv")
                print(f"[{len(rows)}/{total}] {scene.name} s{seed} {policy} "
                      f"{row['failure_reason'] or 'ok'} {row['sim_time_s']}s "
                      f"gap={row['min_clearance_m']:.3f} routes={row.get('routes','-')} "
                      f"mean={row['decision_mean_ms']:.2f}ms", flush=True)


if __name__ == "__main__":
    main()
