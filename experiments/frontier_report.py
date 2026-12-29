"""Aggregate, match and archive audited paired trials. No JAX dependency."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(rows, path):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def avg(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key, "") != ""]
    return round(float(np.mean(vals)), 6) if vals else ""


def aggregate(root, rows):
    ok = [r for r in rows if r["success"] == "1"]
    latencies, mapping, searches, on_plan = [], [], [], []
    for row in rows:
        with np.load(root/row["policy"]/(row["trace_id"]+".npz")) as z:
            times = z["decision_ms"]
            latencies.extend(times)
            if "route_ticks" in z:
                on_plan.extend(times[z["route_ticks"]])
                mapping.extend(z["map_ms"])
                searches.extend(z["search_ms"])
    return dict(maps=len({r["seed"] for r in rows}), runs=len(rows), successes=len(ok),
                collisions=sum(int(r["collision"]) for r in rows),
                success_time_s=avg(ok, "sim_time_s"), success_length_m=avg(ok, "path_length_m"),
                mean_min_gap_m=avg(rows, "continuous_gap_m"),
                worst_gap_m=min(float(r["continuous_gap_m"]) for r in rows),
                angular_accel_rms=avg(ok, "angular_rms"),
                decision_count=len(latencies),
                **{f"p{k}_ms": round(float(np.percentile(latencies, k)), 5)
                   for k in [50, 95, 99, 100] if latencies},
                over_100_ms=sum(x > 100 for x in latencies),
                mean_decision_ms=np.mean(latencies) if latencies else "",
                mean_mapping_ms=np.mean(mapping) if mapping else "",
                mean_search_ms=np.mean(searches) if searches else "",
                p95_new_guide_ms=np.percentile(on_plan, 95) if on_plan else "",
                setup_ms=avg(rows, "global_planning_ms"), backend_ms=avg(rows, "backend_setup_ms"),
                coverage=avg(rows, "known_fraction"), routes=avg(rows, "routes"),
                frontiers=avg(rows, "frontiers"), recoveries=avg(rows, "recoveries"),
                tree_iters=avg(rows, "rrt_iterations"),
                scans=sum(int(r["scans_replayed"]) for r in rows),
                checked_edges=sum(int(r["edges_checked"]) for r in rows),
                matched_course=sum(int(r["course_matched"]) for r in rows))


def difference(rows, reference):
    baseline = {(r["seed"], r["algorithm_seed"]): r for r in reference}
    pairs = [(r, baseline[r["seed"], r["algorithm_seed"]]) for r in rows]
    valid = [(a, b) for a, b in pairs if a["success"] == b["success"] == "1"]
    if not valid:
        return dict(paired_successes=0)

    def delta(k):
        return np.round([float(a[k])-float(b[k]) for a, b in valid], 7)

    dt = delta("sim_time_s")
    return dict(paired_successes=len(dt), faster=int(sum(dt < 0)), same=int(sum(dt == 0)),
                slower=int(sum(dt > 0)), mean_delta_s=np.mean(dt), median_delta_s=np.median(dt),
                worst_delta_s=max(dt), mean_delta_m=np.mean(delta("path_length_m")),
                mean_delta_gap_m=np.mean(delta("continuous_gap_m")),
                mean_delta_angular_rms=np.mean(delta("angular_rms")))


def report(roots, destination, archive):
    destination.mkdir(parents=True, exist_ok=True)
    episodes, summary, checksums, per_map = [], [], [], []
    if len({root.name for root in roots}) != len(roots):
        raise ValueError("Run folders must have distinct names")
    for root in roots:
        meta = json.loads((root/"design.json").read_text(encoding="utf8"))
        audit = {(r["policy"], r["trace_id"]): r for r in table(root/"audit.csv")}
        rows = table(root/"episodes.csv")
        groups = defaultdict(list)
        for r in rows:
            r.update(audit.pop((r["policy"], r["trace_id"])))
            groups[r["scene"], r["policy"]].append(r)
            episodes.append(dict(run=root.name, **r))
        if audit or len(rows) != len(meta["maps"])*len(meta["seeds"])*len(meta["policies"]):
            raise ValueError(f"Inconsistent audit for {root}")
        for key in sorted(groups):
            scene, policy = key
            items = groups[key]
            ref = groups.get((scene, "known"), [])
            params = dict(run=root.name, scene=scene, policy=policy, range_m=meta["range_m"])
            paired = difference(items, ref) if policy != "known" and ref else {}
            summary.append(dict(**params, **aggregate(root, items), **paired))
            for seed in sorted({r["seed"] for r in items}):
                subset = [r for r in items if r["seed"] == seed]
                ok = [r for r in subset if r["success"] == "1"]
                d = difference(subset, ref) if policy != "known" and ref else {}
                per_map.append(dict(**params, seed=seed, valid=len(ok), n=len(subset),
                                    time_s=avg(ok, "sim_time_s"), length_m=avg(ok, "path_length_m"),
                                    gap_m=avg(subset, "continuous_gap_m"),
                                    turn_rms=avg(ok, "angular_rms"), **d))
        if archive:
            path = destination/"raw"/(root.name+".zip")
            path.parent.mkdir(exist_ok=True)
            with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
                for file in sorted(root.rglob("*")):
                    if file.suffix in (".json", ".csv", ".npz", ".yaml"):
                        z.write(file, file.relative_to(root.parent))
            with ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError("Archive CRC failure")
            checksums.append(hashlib.sha256(path.read_bytes()).hexdigest()+"  raw/"+path.name)
    save(episodes, destination/"episodes.csv")
    save(summary, destination/"summary.csv")
    save(per_map, destination/"maps.csv")
    if archive:
        (destination/"SHA256SUMS").write_text("\n".join(checksums)+"\n", encoding="utf-8")
    print(destination, len(episodes), "episodes", len(per_map), "map results")
    for r in summary:
        print(r["run"], r["scene"], r["policy"], f'{r["successes"]}/{r["runs"]}',
              r["success_time_s"], "s", r["mean_min_gap_m"], "m", r["p95_ms"], "ms")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--archive", action="store_true")
    args = cli.parse_args()
    report(args.folders, args.destination, args.archive)
