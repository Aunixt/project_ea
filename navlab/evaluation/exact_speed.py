"""Paired, multi-seed speed study using a single RRT path per trial."""
import argparse
import json
import logging
from pathlib import Path
import site
from time import perf_counter

import numpy as np

from .runner import KINDS, SharedRoute, run, write_csv
from ..environment.worlds import generate, DT
from ..environment.swept_disc import SweptDisc
from ..methods import load_method


def config(label):
    if label == "pp":
        return "rrt_connect", load_method("rrt_connect").Parameters(cruise_speed=1.)
    fraction, margin, *opts = (0., .32) if label == "paired" else map(float, label.split("/"))
    if len(opts) > 2 or (len(opts) == 2 and not opts[1].is_integer()):
        raise ValueError(label)
    return "exact_mppi", load_method("exact_mppi").Parameters(
        footprint="circle", profile="paired", time_steps=15, batch_size=int(opts[1]) if len(opts) > 1 else 512,
        steering_accel=opts[0] if opts else 3.,
        cruise_fraction=fraction, paired_margin=margin)


def measure(row, folder, scene, route):
    with np.load(folder / (row["trace_id"] + ".npz")) as trace:
        np.testing.assert_array_equal(trace["global_path"], route.path)
        state, u, ms = trace["states"], trace["applied"], trace["decision_ms"]
        assert len(state) == len(u) + 1
        previous = np.vstack((np.zeros(2), u))[:-1]
        for a in (u, trace["actions"]):
            assert np.all(a >= [-1e-8, -1.50000001]) and np.all(a <= [1.00000001, 1.50000001])
            assert np.all(np.abs(a - previous) <= [.15000001, .30000001])
        if row["success"]:
            clear = SweptDisc(scene.rectangles, 0.).clear
            assert all(clear(a, b) for a, b in zip(state, state[1:]))
            assert np.linalg.norm(state[-1, :2] - scene.goal[:2]) < .3
        if len(u):
            dv, dw = (u - previous).T
            row.update(turn_tv=float(abs(dw).sum()), angular_rms=float(np.sqrt(np.mean((dw / DT)**2))),
                       linear_rms=float(np.sqrt(np.mean((dv / DT)**2))), median_v=float(np.median(u[:, 0])))
        row["over100"] = int(np.sum(ms > 100))
        row["p95"] = float(np.percentile(ms, 95)) if len(ms) else ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--maps", nargs="+", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True, help="RRT and MPPI seeds")
    p.add_argument("--configs", nargs="+", required=True, help="pp, paired or fraction/margin[/accel[/samples]]")
    p.add_argument("--extra-site")
    p.add_argument("--fixed-rrt", type=int, help="Vary only the controller seed")
    args = p.parse_args()
    if args.extra_site:
        site.addsitedir(args.extra_site)
    import jax
    configs = [(label, *config(label)) for label in args.configs]
    logging.getLogger("MPPI").setLevel(logging.ERROR)
    rrt = load_method("rrt_connect")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, numpy=np.__version__,
                    maps=args.maps, seeds=args.seeds, configs=args.configs, fixed_rrt=args.fixed_rrt)
    (args.output / "design.json").write_text(json.dumps(metadata, indent=2))
    rows = []
    for seed in args.seeds:
        rs = seed if args.fixed_rrt is None else args.fixed_rrt
        folder = args.output / f"s{seed}"
        for m in args.maps:
            for k, kind in enumerate(KINDS):
                scene = generate(kind, m)
                start = perf_counter()
                path = rrt.rrt_connect(scene, rrt.Parameters(), seed=rs)
                route = SharedRoute(path, (perf_counter() - start) * 1000)
                offset = (seed + m + k) % len(configs)
                for label, name, params in configs[offset:] + configs[:offset]:
                    row = run(scene, name, params, folder, algorithm_seed=seed, shared_route=route)
                    measure(row, folder, scene, route)
                    row.update(config=label, rrt_seed=rs)
                    rows.append(row)
                    print(seed, scene.name, label, row["failure_reason"] or "ok", row["sim_time_s"],
                          round(row["min_clearance_m"], 3), round(row.get("angular_rms", 0), 3), flush=True)
                write_csv(rows, args.output / "episodes.csv")


if __name__ == "__main__":
    main()
