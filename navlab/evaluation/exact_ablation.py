"""Run paired EXACT-MPPI trials. Device selection is explicit and fail-closed."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import site

import numpy as np

from .neupan_smoke import evaluate
from .point_cloud_benchmark import prepare_route
from .runner import KINDS, SharedRoute, write_csv
from ..environment.worlds import generate


def route_for(scene, archive):
    if archive is None:
        return prepare_route(scene)
    folder = archive / scene.name / "main"
    with np.load(folder / f"{scene.name}__rrt_connect__s17.npz") as trace:
        path = trace["global_path"]
    saved = json.loads((folder / "scenes" / f"{scene.name}.json").read_text(encoding="utf-8"))
    for key, value in asdict(scene).items():
        np.testing.assert_equal(saved[key], json.loads(json.dumps(value)))
    return SharedRoute(path, 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, help="Previous static30 traces directory")
    parser.add_argument("--extra-site")
    parser.add_argument("--device", required=True, choices=["cpu", "gpu"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1000, 1010)))
    parser.add_argument("--configs", nargs="+", default=["polygon-128-30", "circle-128-30"])
    args = parser.parse_args()
    if args.extra_site:
        site.addsitedir(args.extra_site)
    import jax
    from ..methods.exact_mppi import Parameters

    device = jax.devices()[0]
    if device.platform != args.device:
        raise RuntimeError(f"Requested {args.device}, got {device}")
    meta = dict(python=platform.python_version(), device=device.device_kind, platform=device.platform,
                versions={k: importlib.metadata.version(k) for k in ("ir-sim", "jax", "jaxlib", "numpy")},
                seeds=args.seeds, configs=args.configs, algorithm_seed=17, archived=args.archive is not None)
    print(meta, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    logging.getLogger("MPPI").setLevel(logging.ERROR)
    rows = []
    for seed in args.seeds:
        for kind in KINDS:
            scene = generate(kind, seed)
            route = route_for(scene, args.archive)
            if route.path is None:
                raise ValueError(f"No route for {scene.name}")
            for config in args.configs:
                footprint, samples, steps, *profile = config.split("-")
                params = Parameters(footprint=footprint, batch_size=int(samples), time_steps=int(steps),
                                    profile="-".join(profile) if profile else "base")
                folder = args.output / "traces"
                row, _, path = evaluate(scene, "exact_mppi", folder, params, shared_route=route)
                np.testing.assert_array_equal(path, route.path)
                with np.load(folder / (row["trace_id"] + ".npz")) as trace:
                    applied = trace["applied"]
                    du = np.diff(applied, axis=0, prepend=np.zeros((1, 2)))
                    assert np.all(np.abs(du) <= [0.15000001, 0.30000001])
                    row["turn_variation"] = float(np.abs(du[:, 1]).sum())
                rows.append(dict(row, config=config, device=device.platform))
                write_csv(rows, args.output / "episodes.csv")


if __name__ == "__main__":
    main()
