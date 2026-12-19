"""Summarize success, paired changes and control-cycle costs for the 30-map run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .point_cloud_benchmark import METHODS, POINT_METHODS
from .runner import KINDS, SEEDS, write_csv


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def decision_times(output, row):
    task = "main" if row["study"] == "main" else row["method"]
    if row.get("trace_file"):
        trace = output / row["trace_file"].replace("\\", "/")
    else:
        trace = output / "traces" / f"{row['scene']}_{row['seed']}" / task / f"{row['trace_id']}.npz"
    with np.load(trace) as data:
        times = data["decision_ms"]
        cached = int(row.get("cached_failure_steps") or 0)
        return times[:len(times) - cached]


def summarise(output, rows, label, method):
    successful = [row for row in rows if row["success"] == "1"]
    times = np.concatenate([decision_times(output, row) for row in rows])
    return dict(group=label, method=method, episodes=len(rows), successes=len(successful),
                collisions=sum(int(row["collision"]) for row in rows),
                serial_retries=sum(row.get("timing_run") == "serial_retry" for row in rows),
                decision_budget_failures=sum(row["failure_reason"] == "decision_budget" for row in rows),
                stalled=sum(row["failure_reason"] == "timeout_stalled" for row in rows),
                mean_success_time_s=mean_field(successful, "sim_time_s"),
                mean_success_length_m=mean_field(successful, "path_length_m"),
                mean_success_clearance_m=mean_field(successful, "min_clearance_m"),
                decision_count=len(times), decision_mean_ms=float(times.mean()) if len(times) else "",
                decision_p95_ms=float(np.percentile(times, 95)) if len(times) else "",
                decision_over_100_pct=float(np.mean(times > 100) * 100) if len(times) else "")


def mean_field(rows, key):
    return float(np.mean([float(row[key]) for row in rows])) if rows else ""


def compare(main, method, baseline, kind):
    kinds = KINDS if kind == "all" else (kind,)
    rows = []
    for label in kinds:
        for seed in SEEDS:
            left, right = (main[label, str(seed), name] for name in (method, baseline))
            success, baseline_success = (row["success"] == "1" for row in (left, right))
            row = dict(scene=label, seed=seed, candidate=method, baseline=baseline,
                       candidate_success=int(success), baseline_success=int(baseline_success))
            if success and baseline_success:
                row.update({f"delta_{field}": float(left[field]) - float(right[field])
                            for field in ("sim_time_s", "path_length_m", "min_clearance_m")})
            rows.append(row)
    both = [row for row in rows if row["candidate_success"] and row["baseline_success"]]
    delta = np.array([row["delta_sim_time_s"] for row in both])
    summary = dict(scene=kind, candidate=method, baseline=baseline, both_success=len(both),
                   candidate_only=sum(a["candidate_success"] > a["baseline_success"] for a in rows),
                   baseline_only=sum(a["candidate_success"] < a["baseline_success"] for a in rows),
                   faster=int(np.sum(delta < -1e-8)), ties=int(np.sum(np.abs(delta) <= 1e-8)),
                   slower=int(np.sum(delta > 1e-8)))
    for field in ("sim_time_s", "path_length_m", "min_clearance_m"):
        key = f"delta_{field}"
        summary[f"median_{key}"] = float(np.median([row[key] for row in both])) if both else ""
    return rows, summary


def draw(output, latency, pairs):
    labels = {"neupan": "NeuPAN", "exact_mppi": "EXACT-MPPI", "rrt_connect": "Pure Pursuit", "dwa": "DWA"}
    colors = {"neupan": "#b53a23", "dwa": "#2779a7", "rrt_connect": "#248468", "exact_mppi": "#684787"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    references = ("neupan", "rrt_connect", "dwa")
    axes[0].axhline(0, color="0.6", lw=1, zorder=0)
    for index, method in enumerate(references):
        deltas = [row["delta_sim_time_s"] for row in pairs if row["baseline"] == method
                  and "delta_sim_time_s" in row]
        if deltas:
            spread = np.linspace(-0.12, 0.12, len(deltas))
            axes[0].scatter(index + spread, deltas, s=18, color=colors[method], alpha=0.8)
            axes[0].hlines(np.median(deltas), index - 0.25, index + 0.25, color=colors[method], lw=3)
    axes[0].set_xticks(range(len(references)), [labels[name] for name in references])
    axes[0].set(ylabel="EXACT-MPPI minus baseline (s)", title="Travel time on maps both completed")
    overall = [next(row for row in latency if row["method"] == name and row["group"] == "all")
               for name in METHODS]
    axes[1].barh([labels[row["method"]] for row in overall], [row["decision_p95_ms"] for row in overall],
                 color=[colors[row["method"]] for row in overall])
    axes[1].axvline(100, color="0.4", ls="--", label="100 ms control cycle")
    axes[1].set(xscale="log", xlabel="Decision P95 (ms, log scale)",
                title=f"Control cost across {overall[0]['episodes']} paired maps")
    axes[1].legend(loc="lower right", frameon=False)
    fig.savefig(output / "performance.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    rows = read_rows(output / "episodes.csv")
    main = {(row["scene"], row["seed"], row["method"]): row for row in rows if row["study"] == "main"}
    direct = {(row["seed"], row["method"]): row for row in rows if row["study"] == "u_direct"}
    if len(rows) != 140 or len(main) != 120 or len(direct) != 20:
        parser.error("expected 120 distinct main and 20 distinct direct-reference episodes")

    summary, pairs, comparisons, guide = [], [], [], []
    for kind in (*KINDS, "all"):
        for method in METHODS:
            matching = [row for row in main.values() if row["method"] == method
                        and (kind == "all" or row["scene"] == kind)]
            summary.append(summarise(output, matching, kind, method))
        for baseline in ("neupan", "rrt_connect", "dwa"):
            detail, aggregate = compare(main, "exact_mppi", baseline, kind)
            comparisons.append(aggregate)
            if kind == "all":
                pairs.extend(detail)
    for method in POINT_METHODS:
        matching = [row for row in direct.values() if row["method"] == method]
        summary.append(summarise(output, matching, "u_direct", method))
        for seed in SEEDS:
            straight, route = direct[str(seed), method], main["u_shape", str(seed), method]
            guide.append(dict(seed=seed, method=method, direct_success=straight["success"],
                              direct_outcome=straight["failure_reason"] or "success",
                              guided_success=route["success"], guided_outcome=route["failure_reason"] or "success"))
    write_csv(summary, output / "summary.csv")
    write_csv(pairs, output / "paired_maps.csv")
    write_csv(comparisons, output / "paired_summary.csv")
    write_csv(guide, output / "u_shape_guidance.csv")
    serial_cases = [(kind, str(seed)) for kind in KINDS for seed in SEEDS
                    if all(main[kind, str(seed), method].get("timing_run") in {"serial", "serial_retry"}
                           for method in METHODS)]
    latency = []
    for kind in (*KINDS, "all"):
        for method in METHODS:
            serial = [main[scene, seed, method] for scene, seed in serial_cases
                      if kind == "all" or kind == scene]
            if serial:
                latency.append(summarise(output, serial, kind, method))
    if latency:
        write_csv(latency, output / "serial_latency.csv")
    draw(output, latency or summary, pairs)


if __name__ == "__main__":
    main()
