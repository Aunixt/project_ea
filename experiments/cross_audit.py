"""Offline audit of execution limits, observed routes and common initial conditions."""
import argparse
from contextlib import ExitStack
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .frontier_audit import check_motion, check_routes, require
from .frontier_report import table, save


def check_previous(previous, row, trace):
    """Compare to a previously published RRT + MPPI point-cloud baseline."""
    if previous is None or row["configuration"] != "rrt_mppi":
        return 0
    stem = f"{row['scene']}_{row['seed']}__frontier_mppi__s{row['algorithm_seed']}.npz"
    archive = previous[stem]
    folder = Path(archive.filename).stem + "/wide/"
    with np.load(io.BytesIO(archive.read(folder+stem))) as z:
        for key in ("states", "actions", "applied", "first_hit", "first_seen", "route_ticks"):
            np.testing.assert_array_equal(trace[key], z[key], err_msg=row["trace_id"])
    return 1


def audit(root, replay=True, previous=None):
    meta = json.loads((root/"design.json").read_text(encoding="utf8"))
    expected = {(kind, str(seed), str(k), name) for kind, seed in meta["maps"]
                for k in meta["seeds"] for name in meta["methods"]}
    results, worlds, local_params, initial, common = [], {}, {}, {}, {}
    for r in table(root/"episodes.csv"):
        config = json.loads(r["parameters_json"])
        local = config.pop("controller")
        local.pop("guidance", None)
        planner, ctrl = config.pop("route_search"), config.pop("local_control")
        require(r["configuration"] == f"{planner}_{ctrl}", "method label")
        key = (r["scene"], r["seed"], r["algorithm_seed"], r["configuration"])
        require(key in expected, f"duplicate or unexpected {key}")
        expected.remove(key)
        require(config["policy"] == meta["policy"] and config["range_m"] == meta["range_m"],
                "configuration")
        require(common.setdefault("frontier", config) == config, "different map or exploration")
        # Guided and direct APF intentionally have different attraction rules.
        controller_key = (ctrl, planner == "none") if ctrl == "apf" else ctrl
        require(local_params.setdefault(controller_key, local) == local, "local parameters")
        scene = json.loads((root/f"traces/scenes/{key[0]}_{key[1]}.json").read_text(encoding="utf8"))
        require(worlds.setdefault(key[:2], scene) == scene, "different worlds")
        with np.load(root/"traces"/(r["trace_id"]+".npz")) as z:
            gap = check_motion(r, z, scene)
            routes, edges = check_routes(z, scene, config, replay)
            require(routes == int(r["routes"]), "route count")
            times = z["decision_ms"]
            require(len(times) == int(r["decisions"]), "wrong number of commands")
            require(int((times > 100).sum()) == int(r["over100"]), "latency counter")
            require(np.allclose(np.linalg.norm(np.diff(z["states"][:, :2], axis=0),
                                               axis=1).sum(), float(r["path_length_m"])), "length")
            if planner == "none":
                require(routes == 0 and int(r["search_queries"]) == 0, "direct guide")
            if ctrl == "virtual" and routes:
                require(int(r["trigger_tick"]) >= 30 and z["route_ticks"][0] >= int(r["trigger_tick"]),
                        "premature virtual guidance")
            first = ""
            if planner != "none" and ctrl != "virtual" and routes:
                require(int(z["route_ticks"][0]) == 0, "missing start guide")
                path = z["route_0"]
                # Only the first plan has identical observation, position and RNG
                # for a given solver. Closed-loop trajectories then diverge.
                np.testing.assert_array_equal(initial.setdefault((*key[:3], planner), path), path)
                first = json.dumps(path.tolist(), separators=(",", ":"))
            matched = check_previous(previous, r, z)
            results.append(dict(trace_id=r["trace_id"], continuous_gap_m=gap, route_count=routes,
                                edges=edges, scan_replay_steps=len(times) if replay else 0,
                                start_guide=first, previous_match=matched,
                                map_ms=float(z["map_ms"].mean()), search_ms=float(z["search_ms"].mean()),
                                plan_ms=float(np.sum(z["search_ms"])),
                                mean_candidates=float(z["dwa_counts"][:, 0].mean())
                                if "dwa_counts" in z and len(z["dwa_counts"]) else "",
                                control_steps=len(z["dwa_counts"]) if "dwa_counts" in z else ""))
    require(not expected, f"missing {len(expected)} trials")
    save(results, root/"audit.csv")
    print(root.name, len(results), "verified",
          {k: sum(x[k] for x in results) for k in
           ["edges", "route_count", "scan_replay_steps", "previous_match"]}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots", type=Path, nargs="+")
    cli.add_argument("--quick", action="store_true", help="Use saved observations without reconstructing rays")
    cli.add_argument("--previous", type=Path, help="Prior archive or frontier raw directory")
    args = cli.parse_args()
    with ExitStack() as stack:
        previous = None
        if args.previous:
            previous = {}
            files = [args.previous] if args.previous.is_file() else [
                args.previous/f"lidar_{k}.zip"
                for k in ("original", "holdout", "u", "narrow", "stress", "forks")]
            for path in files:
                archive = stack.enter_context(ZipFile(path))
                for member in archive.namelist():
                    if member.startswith(path.stem+"/wide/") and member.endswith(".npz"):
                        name = Path(member).name
                        require(name not in previous, f"ambiguous baseline {name}")
                        previous[name] = archive
        for root in args.roots:
            audit(root, not args.quick, previous)
