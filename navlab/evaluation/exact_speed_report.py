"""Audit and summarize the paired speed study, retaining failures and all traces."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json

import numpy as np

from .runner import KINDS, write_csv


WINNER = "0.75/0.34/1.5/1024"
LABELS = ("pp", "paired", WINNER)
SETS = {"original": (1000, [17, 31, 47, 73, 101]), "unseen": (3000, [137, 211, 307])}
FIELDS = ("sim_time_s", "min_clearance_m", "angular_rms", "turn_tv", "path_length_m", "linear_rms")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(root):
    records, times = {}, {}
    for split, (start, seeds) in SETS.items():
        for seed in seeds:
            folder = root / f"trial{seed}"
            design = json.loads((folder / "design.json").read_text())
            assert design["seeds"] == [seed] and design["fixed_rrt"] is None
            assert design["maps"] == list(range(start, start+10))
            assert set(design["configs"]) == set(LABELS)
            rows = read(folder / "episodes.csv")
            assert len(rows) == 90, folder
            for r in rows:
                name, m, c = r["scene"], int(r["seed"]), r["config"]
                assert int(r["algorithm_seed"]) == int(r["rrt_seed"]) == seed
                assert name in KINDS and m in design["maps"] and c in LABELS
                params = json.loads(r["parameters_json"])
                if c == "pp":
                    assert params["cruise_speed"] == 1.
                else:
                    assert (params["profile"], params["footprint"], params["time_steps"]) == ("paired", "circle", 15)
                    values = tuple(params[f] for f in ("cruise_fraction", "paired_margin", "steering_accel", "batch_size"))
                    assert values == ((0., .32, 3., 512) if c == "paired" else (.75, .34, 1.5, 1024))
                key = split, seed, name, m
                group = records.setdefault(key, {})
                assert c not in group
                path = folder / f"s{seed}" / (r["trace_id"] + ".npz")
                r.update(split=split, trace=path.relative_to(root).as_posix())
                with np.load(path) as data:
                    if group:
                        np.testing.assert_array_equal(data["global_path"], group["_path"])
                    else:
                        group["_path"] = data["global_path"]
                    u = data["applied"]
                    assert int(r["steps"]) == len(u)
                    if len(u):
                        rms = np.sqrt(np.mean((np.diff(u[:, 1], prepend=0.) / .1)**2))
                        np.testing.assert_allclose(rms, float(r["angular_rms"]))
                    times[key, c] = data["decision_ms"]
                group[c] = r
    for group in records.values():
        del group["_path"]
        assert set(group) == set(LABELS)
    return records, times


def summarize(group, label):
    ok = [r for r in group if int(r["success"])]
    row = dict(config=label, trials=len(group), successes=len(ok),
               collisions=sum(int(r["collision"]) for r in group))
    if ok:
        for field in FIELDS:
            row["mean_" + field] = np.mean([float(r[field]) for r in ok])
        row["worst_gap_m"] = min(float(r["min_clearance_m"]) for r in ok)
    return row


def compare(records, keys, ref):
    both = [k for k in keys if int(records[k][ref]["success"]) and int(records[k][WINNER]["success"])]
    row = dict(reference=ref, trials=len(keys), both=len(both))
    if not both:
        return row
    for field in FIELDS:
        d = np.array([float(records[k][WINNER][field]) - float(records[k][ref][field]) for k in both])
        row["avg_" + field] = d.mean()
        row["median_" + field] = np.median(d)
        row["lower_" + field] = int((d < -1e-8).sum())
        row["higher_" + field] = int((d > 1e-8).sum())
        if field == "sim_time_s":
            row.update(within_03=int((abs(d) <= .300001).sum()), within_05=int((abs(d) <= .500001).sum()),
                       median_abs_s=np.median(abs(d)), worst_delay_s=d.max(), best_gain_s=-d.min())
        if field == "min_clearance_m":
            row.update(gap_loss_over_2cm=int((d < -.02).sum()), worst_delta_m=d.min())
    return row


def intervals(records, keys, ref):
    # Cluster by map, resampling maps within a scene class, keeping seed repeats together.
    rng = np.random.default_rng(2026)
    clusters = defaultdict(list)
    for k in keys:
        if int(records[k][ref]["success"]) and int(records[k][WINNER]["success"]):
            clusters[k[2:]].append([float(records[k][WINNER][f])-float(records[k][ref][f]) for f in FIELDS])
    draws = []
    for scene in KINDS:
        x = np.array([np.mean(v, axis=0) for (s, _), v in clusters.items() if s == scene])
        if len(x):
            draws.append(x[rng.integers(len(x), size=(5000, len(x)))].mean(axis=1))
    if draws:
        for field, bounds in zip(FIELDS, np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0).T):
            yield dict(reference=ref, metric=field, lower=bounds[0], upper=bounds[1])


def fixed_routes(root, records):
    fixed = root / "fixed"
    design = json.loads((fixed / "design.json").read_text())
    assert design["fixed_rrt"] == 17 and design["configs"] == [WINNER]
    rows = read(fixed / "episodes.csv")
    report = []
    for scene in KINDS:
        for m in design["maps"]:
            original = records["original", 17, scene, m][WINNER]
            grouped = [r for r in rows if r["scene"] == scene and int(r["seed"]) == m]
            assert sorted(int(r["algorithm_seed"]) for r in grouped) == sorted(design["seeds"])
            with np.load(root / original["trace"]) as data:
                path = data["global_path"]
            for r in grouped:
                assert r["config"] == WINNER and int(r["rrt_seed"]) == 17
                with np.load(fixed / ("s" + r["algorithm_seed"]) / (r["trace_id"] + ".npz")) as data:
                    np.testing.assert_array_equal(path, data["global_path"])
            grouped.append(original)
            ok = [r for r in grouped if int(r["success"])]
            stats = dict(scene=scene, map_seed=m, trials=len(grouped), successes=len(ok))
            for f in FIELDS:
                values = [float(r[f]) for r in ok]
                if values:
                    stats["range_" + f] = max(values) - min(values)
            report.append(stats)
    write_csv(report, root / "fixed_route_ranges.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    records, times = load(root)
    if (root / "fixed").exists():
        fixed_routes(root, records)
    write_csv([r for group in records.values() for r in group.values()], root / "episodes.csv")
    summary, pairs, bootstrap, details = [], [], [], []
    for key, group in records.items():
        split, s, scene, m = key
        d = dict(split=split, algorithm_seed=s, scene=scene, map_seed=m)
        for c, prefix in zip(LABELS, ("pp", "old", "new")):
            for field in ("success", "failure_reason", *FIELDS):
                d[f"{prefix}_{field}"] = group[c][field]
        details.append(d)
    for split, (_, seeds) in SETS.items():
        selected = [k for k in records if k[0] == split]
        for ref in LABELS[:2]:
            bootstrap.extend(dict(split=split, **r) for r in intervals(records, selected, ref))
        for category in ("all", *seeds, *KINDS):
            keys = [k for k in selected if category == "all" or category in k[1:3]]
            for c in LABELS:
                t = np.concatenate([times[k, c] for k in keys])
                stats = summarize([records[k][c] for k in keys], c)
                summary.append(dict(split=split, group=category, **stats, mean_ms=t.mean(),
                                    p95_ms=np.percentile(t, 95), steps=len(t), over100=int((t > 100).sum())))
            for ref in LABELS[:2]:
                pairs.append(dict(split=split, group=category, **compare(records, keys, ref)))
    for name, rows in [("summary", summary), ("comparisons", pairs), ("intervals", bootstrap), ("by_map", details)]:
        write_csv(rows, root / f"{name}.csv")
    tuning = []
    for folder in sorted(root.glob("tune?")):
        rows = read(folder / "episodes.csv")
        for c in sorted({r["config"] for r in rows}):
            tuning.append(dict(run=folder.name, **summarize([r for r in rows if r["config"] == c], c)))
    if tuning:
        write_csv(tuning, root / "tuning.csv")


if __name__ == "__main__":
    main()
