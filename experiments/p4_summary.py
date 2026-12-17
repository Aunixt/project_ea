"""Report paired arrival, distance and controller latency from a verified P4 run."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from navlab.evaluation.runner import write_csv
from .verify_p1 import records


def summarize(folder):
    rows = records(folder/"episodes.csv")
    methods = sorted({r["method"] for r in rows})
    result = []
    with ZipFile(folder/"traces.zip") as archive:
        for scene in ("random", "u_shape", "narrow", "cross", "mixed", "all"):
            groups = {method: {} for method in methods}
            for r in rows:
                if scene=="all" or r["scene"]==scene:
                    groups[r["method"]][r["scene"], r["seed"], r["algorithm_seed"]] = r
            base = groups["rrt_online"]
            if not base:
                continue
            assert all(group.keys()==base.keys() for group in groups.values())
            common = [k for k in base if all(g[k]["success"]=="1" for g in groups.values())]
            for method, group in groups.items():
                def mean(key):
                    return float(np.mean([float(group[k][key]) for k in common])) if common else ""
                times = []
                for r in group.values():
                    with np.load(BytesIO(archive.read(r["trace_id"]+".npz"))) as trace:
                        times.extend(trace["decision_ms"])
                outcomes = Counter(r["failure_reason"] or "arrived" for r in group.values())
                q95, q99 = np.percentile(times, [95,99])
                data = dict(scene=scene, method=method, maps=len({k[:2] for k in group}),
                            trials=len(group), arrivals=outcomes["arrived"], collisions=outcomes["collision"],
                            paired_arrivals=len(common), pair_time_s=mean("sim_time_s"),
                            pair_length_m=mean("path_length_m"), pair_mean_min_gap_m=mean("min_clearance_m"),
                            p95_ms=q95, p99_ms=q99,
                            attempts=sum(int(r.get("replan_attempts") or 0) for r in group.values()),
                            searches=sum(int(r.get("search_calls") or r["replan_attempts"] or 0)
                                         for r in group.values()),
                            switches=sum(int(r.get("replan_successes") or 0) for r in group.values()),
                            deferrals=sum(int(r.get("deferred_routes") or 0) for r in group.values()))
                result.append(data)
                print(scene,method,dict(outcomes),*(round(v,4) if isinstance(v,float) else v
                      for v in list(data.values())[6:]))
    write_csv(result, folder/"summary.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    summarize(parser.parse_args().directory)
