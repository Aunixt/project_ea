"""Summarize the scan-only factorial experiment from audited episode folders."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .frontier_report import avg, save, table


CORE = ("astar_dwa", "rrt_dwa", "astar_mppi", "rrt_mppi")
ROOTS = ("course", "repeat31", "repeat73", "forces", "short", "weight", "both", "slow",
         "shortrepeat", "stress", "stressshort", "stressslow", "holdout", "holdshort", "holdslow")
VARIANTS = dict(short="short", weight="weight", both="both", slow="slow",
                holdshort="short", holdslow="slow", stressshort="short", stressslow="slow",
                shortrepeat="short")


def summarize(rows, timing):
    ok = [r for r in rows if int(r["success"])]
    times = np.concatenate([timing[r["trace_id"]] for r in rows])
    return dict(maps=len({(r["scene"], r["seed"]) for r in rows}),
                runs=len(rows), successes=len(ok),
                collisions=sum(int(r["collision"]) for r in rows),
                time_s=avg(ok, "sim_time_s"), length_m=avg(ok, "path_length_m"),
                mean_gap_m=avg(ok, "continuous_gap_m"),
                worst_gap_m=min(float(r["continuous_gap_m"]) for r in rows),
                angular_rms=avg(ok, "angular_rms"),
                issued_routes=avg(rows, "routes"), mean_planning_total_ms=avg(rows, "plan_ms"),
                mean_map_ms=avg(rows, "map_ms"), mean_search_ms=avg(rows, "search_ms"),
                mean_candidates=avg(rows, "mean_candidates"),
                decision_count=len(times), over100=int(np.sum(times > 100.)),
                mean_ms=float(times.mean()), p95_ms=np.percentile(times, 95),
                max_ms=float(times.max()), setup_ms=avg(rows, "backend_setup_ms"),
                edges=sum(int(r["edges"]) for r in rows),
                previous_match=sum(int(r["previous_match"]) for r in rows))


def index(rows):
    return {(r["scene"], r["seed"], r["algorithm_seed"]): r for r in rows}


def compare(a, b):
    """Positive differences mean a larger value for the left method."""
    x, y = index(a), index(b)
    keys = sorted(x.keys() & y.keys())
    valid = [i for i in keys if x[i]["success"] == y[i]["success"] == "1"]
    result = dict(matched=len(keys), both_ok=len(valid),
                  left_only=sum(x[i]["success"] > y[i]["success"] for i in keys),
                  right_only=sum(x[i]["success"] < y[i]["success"] for i in keys))
    if not valid:
        return result
    for key in ("sim_time_s", "path_length_m", "continuous_gap_m", "angular_rms"):
        values = np.round([float(x[i][key])-float(y[i][key]) for i in valid], 8)
        result["delta_"+key] = np.mean(values)
        if key == "sim_time_s":
            result.update(faster=int(sum(values < 0)), tied=int(sum(values == 0)),
                          slower=int(sum(values > 0)), median_delta_s=np.median(values),
                          worst_delta_s=max(values), best_delta_s=min(values))
    return result


def write_archive(root, directory):
    path = directory/(root.name+".zip")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in (".csv", ".json", ".yaml", ".npz"):
                z.write(p, p.relative_to(root.parent).as_posix())
    return sha256(path.read_bytes()).hexdigest()+"  raw/"+path.name


def report(roots, out, archive=False):
    out.mkdir(parents=True, exist_ok=True)
    if archive:
        (out/"raw").mkdir(exist_ok=True)
    checksums, rows, summary, pairs, maps = [], [], [], [], []
    worlds, first_paths, timing = {}, {}, {}
    grouped = defaultdict(lambda: defaultdict(list))
    for root in roots:
        code = root.name.removeprefix("cross_")
        suffix = "_"+VARIANTS[code] if code in VARIANTS else ""
        suite = ("holdout" if code.startswith("hold") else
                 "stress" if code.startswith("stress") else "course")
        checks = {r["trace_id"]: r for r in table(root/"audit.csv")}
        meta = json.loads((root/"design.json").read_text(encoding="utf8"))
        if meta["range_m"] != 6 or meta["policy"] != "wide":
            raise ValueError("Unexpected observation protocol")
        for row in table(root/"episodes.csv"):
            uid = row["trace_id"]
            data = checks.pop(uid)
            if int(data["scan_replay_steps"]) != int(row["decisions"]):
                raise ValueError("Full scan replay required for "+uid)
            map_id = row["scene"]+"_"+row["seed"]
            scene = json.loads((root/"traces"/"scenes"/(map_id+".json")).read_text(encoding="utf8"))
            if worlds.setdefault(map_id, scene) != scene:
                raise ValueError("Different scene geometry for "+map_id)
            guide = data.pop("start_guide")
            if guide:
                key = (map_id, row["algorithm_seed"], row["planner"])
                if first_paths.setdefault(key, guide) != guide:
                    raise ValueError("Different initial guides for "+uid)
            if uid in timing:
                raise ValueError("Duplicate trial "+uid)
            with np.load(root/"traces"/(uid+".npz")) as z:
                timing[uid] = z["decision_ms"]
                fingerprint = sha256(z["states"].tobytes()+z["applied"].tobytes()).hexdigest()
            variant = row["configuration"]+suffix
            rec = dict(batch=root.name, suite=suite, variant=variant, **row,
                       trajectory_sha256=fingerprint, first_guide_sha256=(
                           sha256(guide.encode()).hexdigest() if guide else ""))
            rec.pop("parameters_json")  # retained in the raw archives
            rec.update(data)
            rows.append(rec)
            if suite == "course":
                grouped["s"+row["algorithm_seed"]][variant].append(rec)
                if variant in CORE or variant == "rrt_dwa_short":
                    grouped["course"][variant].append(rec)
            else:
                grouped[suite][variant].append(rec)
        if checks:
            raise ValueError("Orphaned audit rows")
        if archive:
            checksums.append(write_archive(root, out/"raw"))
    for cohort, variants in grouped.items():
        for variant, values in variants.items():
            if len(index(values)) != len(values):
                raise ValueError("Repeated trial in "+variant)
            scenes = sorted({r["scene"] for r in values})
            for scene in ["all"] + scenes:
                subset = [r for r in values if scene in ("all", r["scene"])]
                summary.append(dict(cohort=cohort, variant=variant, scene=scene,
                                    **summarize(subset, timing)))
            for kind, number in sorted({(r["scene"], r["seed"]) for r in values}):
                group = [r for r in values if (r["scene"], r["seed"]) == (kind, number)]
                unique = len({r["trajectory_sha256"] for r in group})
                if variant == "astar_dwa" and unique > 1:
                    raise ValueError("Deterministic A* + DWA changed across repeats")
                maps.append(dict(cohort=cohort, variant=variant, scene=kind, seed=number,
                                 distinct_paths=unique, attempts=len(group),
                                 successes=sum(int(r["success"]) for r in group),
                                 success_mean_s=avg([r for r in group if r["success"] == "1"],
                                                    "sim_time_s")))
        for a, b in [("astar_dwa", "rrt_dwa"), ("astar_mppi", "rrt_mppi"),
                     ("astar_apf", "rrt_apf"), ("astar_dwa_short", "rrt_dwa_short"),
                     ("astar_apf_slow", "rrt_apf_slow"), ("none_wall", "none_apf"),
                     ("astar_virtual", "none_apf"), ("astar_dwa", "none_dwa"),
                     ("astar_apf", "none_wall"), ("astar_apf", "astar_virtual")] + [
                (p+"_"+l, p+"_"+r) for p in ("astar", "rrt")
                for l, r in (("mppi", "dwa"), ("mppi", "dwa_short"), ("mppi", "apf"),
                             ("apf_slow", "apf"), ("dwa_short", "dwa"), ("dwa_weight", "dwa"),
                             ("dwa_both", "dwa"), ("apf_slow", "dwa_short"))]:
            if a not in variants or b not in variants:
                continue
            for scene in ["all"] + sorted({r["scene"] for r in variants[a]}):
                effect = compare(*[[r for r in variants[k] if scene in ("all", r["scene"])]
                                   for k in (a, b)])
                if effect["matched"]:
                    pairs.append(dict(cohort=cohort, left=a, right=b, scene=scene, **effect))
    for name, data in (("episodes", rows), ("summary", summary), ("pairs", pairs), ("maps", maps)):
        save(data, out/(name+".csv"))
    if archive:
        (out/"SHA256SUMS").write_text("\n".join(checksums)+"\n", encoding="utf8", newline="\n")
    print(len(rows), "trials,", len(worlds), "worlds,", len(first_paths), "initial guides,",
          sum(map(len, timing.values())), "decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("results/runs"))
    p.add_argument("--include", nargs="+", choices=ROOTS, default=list(ROOTS))
    p.add_argument("--archive", action="store_true")
    args = p.parse_args()
    report([args.source/("cross_"+k) for k in args.include], args.out, args.archive)
