"""Paired APF comparison, DWA reference and two one-factor sensitivity checks."""
import argparse
import json
from pathlib import Path

from navlab.environment.worlds import generate, astar
from navlab.evaluation import runner
from navlab.methods import load_method


METHODS = ("apf", "apf_escape", "apf_virtual", "dwa")


EXTRA_SEEDS = list(range(2000, 2050))


def schedule(extra=False):
    if extra:
        methods = METHODS[:3]
        for j, seed in enumerate(EXTRA_SEEDS):
            shift = j % len(methods)
            for name in methods[shift:] + methods[:shift]:
                yield "extra", "random", seed, name, load_method(name).Parameters()
        return
    for i, kind in enumerate(runner.KINDS):
        for j, seed in enumerate(runner.SEEDS):
            shift = (i*len(runner.SEEDS)+j) % len(METHODS)
            for name in METHODS[shift:] + METHODS[:shift]:
                yield "main", kind, seed, name, load_method(name).Parameters()
    for seed in runner.SEEDS:
        for weight in (1., 9.):
            yield "weight", "narrow", seed, "apf", load_method("apf").Parameters(k_rep=weight)
        yield "speed", "u_shape", seed, "apf_escape", load_method("apf_escape").Parameters(speed=1.)


def experiment(folder, extra=False):
    folder.mkdir(parents=True, exist_ok=False)
    runner.provenance(folder, EXTRA_SEEDS if extra else runner.SEEDS)
    jobs = list(schedule(extra))
    manifest = [{"group": group, "scene": kind, "seed": seed, "method": name,
                 "parameters": p.dict()} for group, kind, seed, name, p in jobs]
    (folder/"design.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    keys = dict.fromkeys((kind, seed) for _, kind, seed, _, _ in jobs)
    maps = {key: generate(*key) for key in keys}
    for scene in maps.values():
        astar(scene)  # Feasibility check only. No reference route is passed to a method.
    rows = []
    for i, (group, kind, seed, name, p) in enumerate(jobs, 1):
        result = runner.run(maps[kind, seed], name, p, folder/"traces")
        rows.append({"group": group, **result})
        runner.write_csv(rows, folder/"episodes.csv")
        print(f"[{i}/{len(jobs)}] {result['trace_id']} "
              f"{result['failure_reason'] or 'success'} {result['sim_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New results directory")
    parser.add_argument("--extra", action="store_true", help="Separate 50-map random check")
    args = parser.parse_args()
    experiment(args.output, args.extra)
    from apf_verify import verify
    verify(args.output)
