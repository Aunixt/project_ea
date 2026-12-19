"""Run the fixed three-map point-cloud planner comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .runner import KINDS, run, write_csv
from ..environment.worlds import generate
from ..methods import load_method


COLORS = {"neupan": "#b53a23", "dwa": "#2779a7", "rrt_connect": "#248468", "exact_mppi": "#684787"}


def evaluate(scene, method, traces, parameters=None, *, shared_route=None):
    row = run(scene, method, parameters, traces, algorithm_seed=17, shared_route=shared_route)
    with np.load(traces / f"{row['trace_id']}.npz") as trace:
        states = trace["states"]
        path = trace["global_path"]
        decision = trace["decision_ms"]
        row["decision_p95_ms"] = float(np.percentile(decision, 95)) if decision.size else ""
        row["decision_over_100ms"] = int(np.sum(decision > 100))
        tail = states[-101:, :2]
        row["last_10s_travel_m"] = float(np.linalg.norm(np.diff(tail, axis=0), axis=1).sum())
        if method in {"neupan", "exact_mppi"}:
            command = trace["actions"]
            previous = np.vstack([np.zeros(2), trace["applied"]])[:len(command)]
            for velocity in (command, trace["applied"]):
                assert np.all(velocity >= np.array([0., -1.5]) - 1e-8)
                assert np.all(velocity <= np.array([1., 1.5]) + 1e-8)
            assert np.all(np.abs(command - previous) <= np.array([0.15, 0.3]) + 1e-8)
    outcome = row["failure_reason"] or "success"
    print(f"{scene.kind:8} {row['trace_id']:40} {outcome:16} {row['decision_mean_ms']:.2f} ms/step", flush=True)
    return row, states, path


def draw_scene(ax, scene, title):
    for x, y, width, height in scene.rectangles:
        ax.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                               facecolor="0.85", edgecolor="0.5", zorder=0))
    ax.scatter(*scene.start[:2], color="black", s=20, zorder=4)
    ax.scatter(*scene.goal[:2], color="black", marker="*", s=75, zorder=4)
    ax.set(xlim=(0, 20), ylim=(0, 20), aspect="equal", title=title, xlabel="x (m)", ylabel="y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False)


def draw_run(ax, row, states):
    method = row["method"]
    outcome = row["failure_reason"] or "success"
    ax.plot(*states[:, :2].T, color=COLORS[method], label=f"{method} ({outcome})")


def guidance_comparison(output, primary):
    scene = generate("u_shape", 1000)
    traces = output / "traces"
    result = {
        ("direct", "neupan"): primary["neupan"],
        ("rrt", "exact_mppi"): primary["exact_mppi"],
    }
    for guidance, method in (("rrt", "neupan"), ("direct", "exact_mppi")):
        parameters = load_method(method).Parameters(guidance=guidance)
        result[guidance, method] = evaluate(scene, method, traces, parameters)
    guide = primary["rrt_connect"][2]
    np.testing.assert_array_equal(result["rrt", "neupan"][2], guide)
    np.testing.assert_array_equal(result["rrt", "exact_mppi"][2], guide)

    fig, axes = plt.subplots(1, 2, figsize=(9, 5.0), layout="constrained")
    rows = []
    for guidance, ax in zip(("direct", "rrt"), axes):
        route = np.array([scene.start[:2], scene.goal[:2]]) if guidance == "direct" else guide
        ax.plot(*route.T, color="0.32", ls="--", lw=1, label="Input reference")
        for method in ("neupan", "exact_mppi"):
            row, states, _ = result[guidance, method]
            draw_run(ax, row, states)
            rows.append({**row, "guidance": guidance})
        draw_scene(ax, scene, "Direct goal reference" if guidance == "direct" else "Same RRT-Connect guide")
    write_csv(rows, output / "u_shape_guidance.csv")
    fig.savefig(output / "u_shape_guidance.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exact-mppi", action="store_true", help="Include EXACT-MPPI and the U-shape guidance study")
    args = parser.parse_args()
    methods = ("neupan", "dwa", "rrt_connect")
    if args.exact_mppi:
        methods += ("exact_mppi",)
    for method in methods:
        load_method(method)
    args.output.mkdir(parents=True, exist_ok=False)
    traces = args.output / "traces"
    rows = []
    u_shape = {}
    fig, axes = plt.subplots(1, len(KINDS), figsize=(13, 4.7), layout="constrained")
    for index, (kind, ax) in enumerate(zip(KINDS, axes)):
        scene = generate(kind, 1000)
        for method in methods[index:] + methods[:index]:
            row, states, path = evaluate(scene, method, traces)
            draw_run(ax, row, states)
            if kind == "u_shape":
                u_shape[method] = row, states, path
            rows.append(row)
            write_csv(rows, args.output / "episodes.csv")
        draw_scene(ax, scene, kind.replace("_", " "))
    fig.savefig(args.output / "trajectories.png", dpi=160)
    plt.close(fig)
    if args.exact_mppi:
        guidance_comparison(args.output, u_shape)


if __name__ == "__main__":
    main()
