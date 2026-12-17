"""Recompute matched comparisons from raw simulator records."""
import csv
import json
from collections import defaultdict
from dataclasses import asdict

import numpy as np
from shapely import LineString, distance, points

from .dwa_report import verify_episode
from .planners import DWA
from .reporting import avg
from .runner import write_csv
from .sensitivity import HORIZONS, MODES, WEIGHT, key, parameters, schedule
from .worlds import DT, Scene, astar, generate

OUTCOMES = ("sim_time_s", "path_length_m", "exact_clearance_m", "turn_rad", "omega_tv",
            "length_ratio", "deviation_m", "max_deviation_m")
DIAGNOSTICS = ("safe_fraction", "stationary_fraction", "decision_mean_ms", "decision_std_ms",
               "decision_p95_ms", "decision_max_ms", "over_fraction", "goal_distance_m",
               "candidates_mean", "clear_mean", "safe_mean")


def read(folder):
    if not __debug__:
        raise RuntimeError("Trace verification requires assertions. Run without -O.")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    tasks = list(schedule())
    if (tasks != list(map(tuple, manifest["tasks"])) or manifest["dt"] != DT
            or manifest["weight"] != WEIGHT):
        raise ValueError("Protocol mismatch")
    scenes = {(s["kind"], s["seed"]): Scene(**s) for s in manifest["scenes"]}
    if set(scenes) != {t[1:3] for t in tasks}:
        raise ValueError("Map set mismatch")
    routes = {}
    for pair, scene in scenes.items():
        assert scene == generate(*pair)
        assert asdict(scene) == json.loads((folder / "scenes" / (scene.name+".json")).read_text("utf-8"))
        routes[pair] = astar(scene)
    with (folder / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {key(r): r for r in rows}
    if (set(records) != set(tasks) or len(rows) != len(tasks)
            or len({r["trace_id"] for r in rows}) != len(rows)):
        raise ValueError("Incomplete or duplicate runs. Run sensitivity first.")
    for task, row in records.items():
        pair = task[1:3]
        route = routes[pair]
        p = parameters(*task[-2:])
        assert json.loads(row["parameters_json"]) == p.dict()
        assert float(row["path_weight"]) == p.path_weight and row["path_cost_mode"] == p.path_cost_mode
        assert float(row["obstacle_weight"]) == p.obstacle_weight
        for field in ("seed", "success", "collision", "steps", "no_safe_steps", "over_100ms"):
            row[field] = int(row[field])
        for field in ("horizon_s", "path_length_m", "sim_time_s", "min_clearance_m", "goal_distance_m",
                      "decision_mean_ms", "decision_std_ms", "decision_p95_ms", "decision_max_ms",
                      "safe_fraction", "candidates_mean", "clear_mean", "safe_mean"):
            row[field] = float(row[field]) if row[field] else None
        verify_episode(folder, row, scenes[pair], route, p.dict())
        with np.load(folder / "traces" / (row["trace_id"] + ".npz")) as trace:
            counts, times = trace["candidate_counts"], trace["decision_ms"]
            applied = trace["applied"]
        assert counts.shape == (len(times), 3) and np.issubdtype(counts.dtype, np.integer)
        assert np.all(counts[:, 0] > 0) and (counts >= 0).all() and (np.diff(counts, axis=1) <= 0).all()
        assert row["no_safe_steps"] == np.count_nonzero(counts[:, 2] == 0)
        assert row["over_100ms"] == np.count_nonzero(times > 100)
        assert np.all(times >= 0)
        assert row["success"] in (0, 1) and row["collision"] in (0, 1)
        assert row["failure_reason"] in ("", "timeout", "timeout_stalled", "collision",
                                          "planning_budget", "decision_budget")
        assert row["success"] == int(not row["failure_reason"])
        assert row["steps"] <= 1200
        assert (row["failure_reason"] == "decision_budget") == bool(np.any(times > 1000))
        if len(times):
            np.testing.assert_allclose(
                [*counts.mean(axis=0), np.mean(counts[:, 2]/counts[:, 0]),
                 times.std(ddof=1) if len(times)>1 else 0., np.percentile(times, 95), times.max()],
                [row[f] for f in ("candidates_mean", "clear_mean", "safe_mean", "safe_fraction",
                                  "decision_std_ms", "decision_p95_ms", "decision_max_ms")])
        row["decisions"] = len(times)
        row["over_fraction"] = row["over_100ms"]/len(times) if len(times) else None
        v, omega = applied.T
        row["stationary_fraction"] = float(np.mean((v < .05) & (abs(omega) < .1))) if len(v) else None
        row["omega_tv"] = float(np.abs(np.diff(omega)).sum())
        row["length_ratio"] = row["path_length_m"]/LineString(route).length
        if row["method"] == "astar_dwa":
            errors = distance(points(row["xy"]), LineString(route))
            row["max_deviation_m"] = float(errors.max())
            row["errors"] = errors
        row["omega"] = omega
    return scenes, routes, records


def stats(values):
    values = [v for v in values if v is not None]
    return {**avg(values), "median": float(np.median(values)) if values else None}


def fixed_states(folder, scenes, records):
    """Compare velocity filtering at identical states, independent of target selection."""
    rows, groups = [], defaultdict(list)
    for (exp, kind, seed, method, mode, t), row in records.items():
        if exp != "horizon" or t != 3.:
            continue
        with np.load(folder / "traces" / (row["trace_id"]+".npz")) as trace:
            states = trace["states"][:-1]
            previous = np.vstack(([0., 0.], trace["applied"]))
            original = trace["candidate_counts"]
        # The route changes the target and score, never the window or safety filters.
        probes = [DWA(scenes[kind,seed], parameters(mode, h)) for h in HORIZONS]
        samples = []
        for i in range(0, len(states), round(1/DT)):
            for planner in probes:
                planner.decide(states[i], previous[i])
            counts = np.array([p.candidate_counts for p in probes])
            np.testing.assert_array_equal(counts[HORIZONS.index(3.)], original[i])
            assert np.all(counts[:,0]==counts[0,0]) and np.all(np.diff(counts[:,1:],axis=0)<=0)
            samples.append(counts[:,2]/counts[:,0])
            rows.append(dict(source=row["trace_id"], step=i, total=int(counts[0,0]),
                             **{f"safe_{h:g}s":int(n) for h,n in zip(HORIZONS,counts[:,2])}))
        if samples:
            groups[kind,method].append(np.mean(samples,axis=0))
    write_csv(rows,folder/"fixed_states.csv")
    return dict(n=len(rows), groups=[dict(scene=k,method=m, fractions=np.mean(v,axis=0).tolist())
                                     for (k,m),v in groups.items()])


def summarize(folder, records):
    metrics = []
    groups = defaultdict(lambda: defaultdict(dict))
    for (exp, scene, seed, method, mode, t), row in records.items():
        metrics.append({k: row.get(k) for k in (
            "trace_id", "experiment", "scene", "seed", "method", "mode", "horizon_s", "success",
            "failure_reason", "collision", "steps", "no_safe_steps", "decisions", "over_100ms",
            "stop_margin_m", *OUTCOMES, *DIAGNOSTICS)})
        if exp != "case":
            groups[exp, scene, method][mode if exp == "cost" else t][seed] = row
    write_csv(metrics, folder / "metrics.csv")
    summary, pairs, paired_rows = [], [], []
    for (exp, scene, method), variants in groups.items():
        levels = MODES if exp == "cost" else HORIZONS
        common = set.intersection(*({s for s,r in runs.items() if r["success"]} for runs in variants.values()))
        for variant in levels:
            runs = variants[variant]
            rows = list(runs.values())
            success = [r for r in rows if r["success"]]
            info = dict(experiment=exp, scene=scene, method=method, variant=variant)
            group = dict(**info, n=len(rows), successes=len(success), common_seeds=sorted(common),
                         collisions=sum(r["collision"] for r in rows),
                         stalled=sum(r["failure_reason"]=="timeout_stalled" for r in rows),
                         fallbacks=sum(r["no_safe_steps"] for r in rows),
                         decisions=sum(r["decisions"] for r in rows),
                         over_100ms=sum(r["over_100ms"] for r in rows))
            for k in OUTCOMES:
                group[k] = stats([r.get(k) for r in success])
                group["common_"+k] = stats([runs[s].get(k) for s in sorted(common)])
            for k in DIAGNOSTICS:
                group[k] = stats([r[k] for r in rows])
            summary.append(group)
            for control in (("none", "end") if exp == "cost" else (3.,)):
                if variant == control:
                    continue
                diffs = []
                for seed, row in sorted(runs.items()):
                    base = variants[control][seed]
                    both = int(row["success"] and base["success"])
                    delta = {k: row[k]-base[k] if both and k in row else None for k in OUTCOMES}
                    paired_rows.append(dict(**info, control=control, seed=seed, both=both,
                                            success_diff=row["success"]-base["success"], **delta))
                    if both:
                        diffs.append(delta)
                values = np.array([d["sim_time_s"] for d in diffs])
                matched = [s for s,r in sorted(runs.items()) if r["success"] and variants[control][s]["success"]]
                influence = {}
                if len(values)>1:
                    idx = int(np.argmax(abs(values-values.mean())))
                    influence = dict(seed=matched[idx], delta=float(values[idx]),
                                     without=float(np.delete(values,idx).mean()))
                pairs.append(dict(**info, control=control, n=len(diffs), faster=int(sum(values<0)),
                                  influence=influence, closer=sum((d["deviation_m"] or 0)<0 for d in diffs),
                                  tied=int(sum(values==0)), slower=int(sum(values>0)),
                                  **{k: stats([d[k] for d in diffs]) for k in OUTCOMES}))
    write_csv(paired_rows, folder / "paired.csv")
    rows = list(records.values())
    return dict(verified=len(rows), steps=sum(r["steps"] for r in rows),
                decisions=sum(r["decisions"] for r in rows), over_100ms=sum(r["over_100ms"] for r in rows),
                min_clearance_m=min(r["exact_clearance_m"] for r in rows),
                min_stop_m=min(r["stop_margin_m"] for r in rows if r["steps"]),
                below_margin=[r["trace_id"] for r in rows if r.get("stop_margin_m", 1) <= .07],
                fallbacks=sum(r["no_safe_steps"] for r in rows),
                collisions=sum(r["collision"] for r in rows),
                failures={r["trace_id"]: r["failure_reason"] for r in rows if not r["success"]},
                summary=summary, paired=pairs)
