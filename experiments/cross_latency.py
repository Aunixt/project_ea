"""Serial replay of one fixed map per course family, with trajectory identity checks."""
import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path

import numpy as np

from .frontier_report import save, table
from .frontier_scenes import fixture
from .lidar_cross import trial


def measure(source, out, dest):
    logging.disable(logging.WARNING)
    out.mkdir(parents=True, exist_ok=False)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key in ("course", "short", "forces", "slow"):
        root = source/("cross_"+key)
        for r in table(root/"episodes.csv"):
            if r["seed"] == "42000" and r["planner"] != "none" and r["control"] != "virtual":
                jobs.append((root, r))
    if len(jobs) != 30:
        raise ValueError("Expected 10 methods on each of three maps")
    # This secondary measurement targets warm control latency. Compile the
    # optional JAX backend once, outside all measured episodes. Keep the
    # original initialization and decision budgets active on every repeat.
    from navlab.methods.lidar_cross import Parameters, build
    driver, _ = build(fixture("random", 42000), Parameters(local_control="mppi"), 17)
    driver.prepare_backend()
    # Interleave the different algorithms, rotating the first one per map.
    series, samples = [], {}
    for i, kind in enumerate(("random", "u_shape", "narrow")):
        group = [job for job in jobs if job[1]["scene"] == kind]
        for root, r in group[i:]+group[:i]:
            old = json.loads(r["parameters_json"])
            scene = fixture(kind, 42000)
            current = trial(scene, r["configuration"], 17, out, 6., "wide",
                            old["dwa_horizon"], old["dwa_path_weight"], old["apf_profile"])
            if current["failure_reason"] != r["failure_reason"]:
                raise ValueError((current["trace_id"], current["failure_reason"],
                                  current["global_planning_ms"], current["decision_max_ms"]))
            if current["trace_id"] != r["trace_id"] or json.loads(current["parameters_json"]) != old:
                raise ValueError("Changed method parameters")
            filename = r["trace_id"]+".npz"
            with np.load(root/"traces"/filename) as archived, np.load(out/filename) as live:
                for key in ("states", "applied", "first_seen", "first_hit", "route_ticks"):
                    np.testing.assert_array_equal(live[key], archived[key])
                times = live["decision_ms"]
                samples[f"trial_{len(series)}"] = times
                variant = r["configuration"]+{"short": "_short", "slow": "_slow"}.get(
                    root.name.removeprefix("cross_"), "")
                series.append(dict(scene=kind, seed=42000, variant=variant,
                                   trace_id=r["trace_id"], decisions=len(times),
                                   over100=int((times > 100).sum()), p95_ms=np.percentile(times, 95),
                                   max_ms=times.max(), mean_ms=times.mean(),
                                   setup_ms=current["backend_setup_ms"],
                                   trajectory_sha256=sha256(live["states"].tobytes()+
                                                            live["applied"].tobytes()).hexdigest()))
                print(len(series), variant, kind, round(times.mean(), 2), "ms", flush=True)
    save(series, dest/"latency.csv")
    np.savez_compressed(dest/"serial_ms.npz", **samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Parent of the experiment folders")
    p.add_argument("out", type=Path, help="New scratch folder")
    p.add_argument("dest", type=Path, help="Destination for the timing CSV and arrays")
    args = p.parse_args()
    measure(args.source, args.out, args.dest)
