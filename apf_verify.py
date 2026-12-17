"""Recompute outcomes with independent geometry and replay APF recovery events."""
import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box

from navlab.environment.worlds import ROOT, RADIUS, DT, generate, wrap
from navlab.evaluation.runner import write_csv
from navlab.methods import load_method
from apf_experiment import schedule


def replay(scene, name, params, states, applied, commands):
    planner, _ = load_method(name).build(scene, params, scene.seed)
    events = []
    mode, previous_target = "apf", None
    for i, state in enumerate(states[:-1]):
        old = applied[i-1] if i else np.zeros(2)
        v, w = planner.decide(state, old)
        assert max(abs(v-commands[i, 0]), abs(w-commands[i, 1])) < 1e-7, (name, scene.name, i)
        current = getattr(planner, "mode", "apf")
        target = getattr(planner, "target", None)
        if mode != current or (current == "virtual" and target != previous_target):
            events.append({"step": i, "time_s": round(i*DT, 3), "mode": current,
                           "xy": state[:2].tolist(), "target": list(target)})
        mode, previous_target = current, target
    return getattr(planner, "triggers", 0), events


def paired_results(rows, folder):
    """Pair by geometry, never by run order. Blank differences mean no common success."""
    maps = defaultdict(dict)
    for row in rows:
        if row["group"] in ("main", "extra"):
            maps[row["scene"], row["seed"]][row["method"]] = row
    pairs = []
    for (kind, seed), records in maps.items():
        for a, b in (("apf", "apf_escape"), ("apf", "apf_virtual"), ("apf_escape", "apf_virtual")):
            first, second = records[a], records[b]
            paired = dict(scene=kind, seed=seed, reference=a, comparison=b,
                          reference_success=first["success"], comparison_success=second["success"])
            common = first["success"] == second["success"] == "1"
            for col in ("sim_time_s", "path_length_m", "min_clearance_m"):
                paired["delta_"+col] = float(second[col])-float(first[col]) if common else ""
            with np.load(folder/"traces"/(first["trace_id"]+".npz")) as tr1, \
                    np.load(folder/"traces"/(second["trace_id"]+".npz")) as tr2:
                paired["same_states"] = int(np.array_equal(tr1["states"], tr2["states"]))
            pairs.append(paired)
    write_csv(pairs, folder/"pairs.csv")


def verify(folder):
    if not __debug__:
        raise RuntimeError("Do not disable assertions.")
    folder = Path(folder)
    with (folder/"episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    env = json.loads((folder/"environment.json").read_text())
    for rel, digest in env["code_sha256"].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == digest, rel
    jobs = list(schedule(rows[0]["group"] == "extra"))
    manifest = json.loads((folder/"design.json").read_text())
    assert len(rows) == len(jobs) == len(manifest) == len({r["trace_id"] for r in rows})
    events, details = {}, []
    groups = defaultdict(list)
    total_steps = 0
    for row, job, plan in zip(rows, jobs, manifest):
        group, kind, seed, name, params = job
        trace_id = row["trace_id"]
        assert (row["group"], row["scene"], int(row["seed"]), row["method"]) == job[:4]
        assert params.dict() == json.loads(row["parameters_json"])
        assert plan == dict(group=group, scene=kind, seed=seed, method=name, parameters=params.dict())
        scene = generate(kind, seed)
        assert json.loads((folder/"traces"/"scenes"/f"{scene.name}.json").read_text()) == asdict(scene)
        with np.load(folder/"traces"/f"{trace_id}.npz") as data:
            states, act = data["states"], data["actions"]
            applied, ms = data["applied"], data["decision_ms"]
            assert not data["global_path"].size
        n = int(row["steps"])
        total_steps += n
        assert n == len(states)-1 == len(act) == len(applied) == len(ms) <= 1200
        assert np.allclose(states[0], scene.start) and np.isfinite(states).all()
        assert np.isfinite(ms).all() and np.all(ms >= 0)
        assert (act[:, 0] >= -1e-9).all() and (act[:, 0] <= 1+1e-9).all()
        assert (np.abs(act[:, 1]) <= 1.5+1e-9).all()
        assert (np.abs(act-np.vstack(([0., 0.], applied[:-1]))) <= [0.1500001, 0.3000001]).all()
        assert np.allclose(act, applied, atol=1e-7, rtol=0)
        theta = states[:-1, 2]
        delta = DT * applied[:, :1] * np.column_stack((np.cos(theta), np.sin(theta)))
        xy = states[:, :2]
        assert np.allclose(np.diff(xy, axis=0), delta, atol=1e-8, rtol=0)
        assert np.allclose(wrap(np.diff(states[:, 2]) - DT*applied[:, 1]), 0., atol=1e-8)
        path = LineString(xy)
        clearance = min([xy.min(), 20-xy.max()] + [
            path.distance(box(x-w/2, y-h/2, x+w/2, y+h/2))
            for x, y, w, h in scene.rectangles]) - RADIUS
        # Runner samples 11 points per step. Its upper error bound is half a sample.
        assert -1e-8 <= float(row["min_clearance_m"])-clearance <= 0.0050001, trace_id
        assert (clearance <= 0) == bool(int(row["collision"])), trace_id
        distance = np.linalg.norm(xy-scene.goal[:2], axis=1)
        assert np.min(distance[:-1]) >= 0.3
        assert (distance[-1] < .3 and clearance > 0) == bool(int(row["success"]))
        if clearance > 0 and not int(row["success"]):
            assert n == 1200
            stalled = np.linalg.norm(xy[-100:]-xy[-1], axis=1).max() < .3
            assert row["failure_reason"] == ("timeout_stalled" if stalled else "timeout")
        for key, val in (("path_length_m", path.length), ("sim_time_s", n*DT),
                         ("decision_mean_ms", ms.mean()), ("goal_distance_m", distance[-1])):
            assert abs(float(row[key])-val) < 1e-7, (trace_id, key)
        triggers, changes = (replay(scene, name, params, states, applied, act)
                             if name.startswith("apf") else (0, []))
        events[trace_id] = changes
        details.append(dict(trace_id=trace_id, triggers=triggers,
                            first_recovery_s=changes[0]["time_s"] if changes else "",
                            exact_gap_m=clearance, p95_ms=float(np.percentile(ms, 95))))
        variant = name if group in ("main", "extra") else trace_id.split("__")[-1].rsplit("_s", 1)[0]
        groups[group, kind, variant].append((row, ms, triggers))
    summary = []
    for (group, kind, label), items in groups.items():
        ok = [r for r, _, _ in items if int(r["success"])]
        times = np.concatenate([ms for _, ms, _ in items])
        stats = dict(group=group, scene=kind, variant=label, n=len(items), success=len(ok),
                     collisions=sum(int(r["collision"]) for r, _, _ in items),
                     stalled=sum(r["failure_reason"] == "timeout_stalled" for r, _, _ in items),
                     triggered=sum(count > 0 for _, _, count in items),
                     mean_ms=times.mean(), p95_ms=np.percentile(times, 95), max_ms=times.max())
        for column in ("sim_time_s", "path_length_m", "min_clearance_m"):
            vals = [float(r[column]) for r in ok]
            stats[column+"_mean"] = np.mean(vals) if vals else ""
            stats[column+"_sd"] = np.std(vals, ddof=1) if len(vals) > 1 else ""
        summary.append(stats)
    paired_results(rows, folder)
    write_csv(details, folder/"diagnostics.csv")
    write_csv(summary, folder/"summary.csv")
    (folder/"events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    result = dict(passed=True, episodes=len(rows), steps=total_steps,
                  apf_replays=sum(r["method"].startswith("apf") for r in rows),
                  checks=["design, map and source hashes", "command, acceleration, differential motion",
                          "independent continuous clearance, outcomes, timing and length",
                          "APF commands reproduced by replay"])
    (folder/"verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
