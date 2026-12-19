"""Paired assignment-A benchmark for two point-cloud controllers and baselines."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import site
from time import perf_counter

import numpy as np

from .neupan_smoke import evaluate
from .runner import KINDS, SEEDS, SharedRoute, write_csv
from ..environment.worlds import generate
from ..methods import PlanningFailure, load_method


METHODS = ("neupan", "exact_mppi", "rrt_connect", "dwa")
POINT_METHODS = METHODS[:2]


def init_worker(extra_site, cpu_queue):
    if extra_site:
        site.addsitedir(extra_site)
    if cpu_queue is None:
        return
    cores = cpu_queue.get()
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        mask = sum(1 << core for core in cores)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, cores)


def available_cores():
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = (
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
        )
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), process_mask, system_mask):
            raise ctypes.WinError(ctypes.get_last_error())
        return [i for i in range(process_mask.value.bit_length()) if process_mask.value & (1 << i)]
    return sorted(os.sched_getaffinity(0))


def prepare_route(scene):
    plugin = load_method("rrt_connect")
    start = perf_counter()
    try:
        path = plugin.rrt_connect(scene, plugin.Parameters(), seed=17)
    except PlanningFailure:
        path = None
    return SharedRoute(path, (perf_counter() - start) * 1000)


def run_task(output, kind, seed, direct_method, timing_run=None):
    scene = generate(kind, seed)
    traces = output / "traces" / scene.name / (direct_method or "main")
    rows = []
    if direct_method:
        overrides = {"reuse_stationary_failure": True} if direct_method == "exact_mppi" else {}
        params = load_method(direct_method).Parameters(guidance="direct", **overrides)
        row, _, _ = evaluate(scene, direct_method, traces, params)
        rows.append({**row, "study": "u_direct", "guidance": "direct"})
    else:
        route = prepare_route(scene)
        index = (seed - SEEDS[0] + KINDS.index(kind)) % len(METHODS)
        for method in METHODS[index:] + METHODS[:index]:
            params = load_method(method).Parameters(guidance="rrt") if method in POINT_METHODS else None
            shared = route if method != "dwa" else None
            row, _, path = evaluate(scene, method, traces, params, shared_route=shared)
            if shared is not None and route.path is not None:
                np.testing.assert_array_equal(path, route.path)
            rows.append({**row, "study": "main", "guidance": "rrt" if shared else "none"})

    if timing_run is not None:
        for row in rows:
            row["timing_run"] = timing_run
    write_csv(rows, case_csv(output, kind, seed, direct_method))
    return rows


def case_csv(output, kind, seed, direct_method):
    return output / "shards" / f"{kind}_{seed}__{direct_method or 'main'}.csv"


def prior_u_direct_run(output, row, traces):
    """Reuse the initial seed-1000 serial run when every input still matches."""
    if (row["study"], row["method"], row["seed"]) != ("u_direct", "neupan", "1000"):
        return None
    prior = output.parent / "point_cloud_smoke_1000"
    scene = "u_shape_1000"
    previous_scene = prior / "traces" / "scenes" / f"{scene}.json"
    current_scene = output / "traces" / scene / "neupan" / "scenes" / f"{scene}.json"
    previous_results = prior / "u_shape_guidance.csv"
    previous_trace = prior / "traces" / f"{row['trace_id']}.npz"
    inputs = (previous_scene, current_scene, previous_results, previous_trace)
    if not all(path.is_file() for path in inputs):
        return None
    if json.loads(previous_scene.read_text(encoding="utf-8")) != json.loads(current_scene.read_text(encoding="utf-8")):
        return None
    with previous_results.open(encoding="utf-8-sig", newline="") as handle:
        matching = next((a for a in csv.DictReader(handle) if a["trace_id"] == row["trace_id"]), None)
    if matching is None or matching["failure_reason"] == "decision_budget":
        return None
    if any(matching[key] != row[key] for key in ("parameters_json", "model_sha256", "algorithm_seed")):
        return None
    traces.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(previous_trace, traces / previous_trace.name)
    return matching


def retry_budgets(output, extra_site):
    """Repeat only wall-clock cutoffs with no other controllers running."""
    init_worker(extra_site, None)
    episodes = output / "episodes.csv"
    original = output / "episodes_before_retry.csv"
    if not original.exists():
        shutil.copyfile(episodes, original)
    with episodes.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 140:
        raise ValueError("serial recovery requires all 140 first-pass episodes")
    routes = {(row["scene"], row["seed"]): row for row in rows if row["method"] == "rrt_connect"}
    for index, row in enumerate(rows):
        if row["failure_reason"] != "decision_budget" or row.get("timing_run") == "serial_retry":
            continue
        scene = generate(row["scene"], int(row["seed"]))
        method, guidance = row["method"], row["guidance"]
        route = None
        if guidance == "rrt":
            baseline = routes[row["scene"], row["seed"]]
            baseline_trace = output / "traces" / scene.name / "main" / f"{baseline['trace_id']}.npz"
            with np.load(baseline_trace) as data:
                path = data["global_path"]
            route = SharedRoute(path if len(path) else None, float(baseline["shared_rrt_planning_ms"]))
        params = None
        if method in POINT_METHODS:
            options = {"reuse_stationary_failure": True} if method == "exact_mppi" and guidance == "direct" else {}
            params = load_method(method).Parameters(guidance=guidance, **options)
        traces = output / "serial_retry" / scene.name / method
        attempt = prior_u_direct_run(output, row, traces)
        timing_run = "prior_serial"
        if attempt is None:
            attempt, _, path = evaluate(scene, method, traces, params, shared_route=route)
            if route is not None and route.path is not None:
                np.testing.assert_array_equal(path, route.path)
            timing_run = "serial_retry"
        rows[index] = {**attempt, "guidance": guidance, "study": row["study"], "timing_run": timing_run,
                       "trace_file": (traces / f"{attempt['trace_id']}.npz").relative_to(output).as_posix()}
        write_csv(rows, episodes)


def check_pursuit_cruise_speed(output):
    """Control for the nominal cruise speed on all 30 saved RRT routes."""
    plugin = load_method("rrt_connect")
    parameters = replace(plugin.Parameters(), cruise_speed=1.0)
    rows = []
    for kind in KINDS:
        for seed in SEEDS:
            scene = generate(kind, seed)
            reference = output / "traces" / scene.name / "main" / f"{scene.name}__rrt_connect__s17.npz"
            with np.load(reference) as data:
                path = data["global_path"]
            route = SharedRoute(path if len(path) else None, 0.0)
            traces = output / "pursuit_speed_check" / scene.name
            row, _, saved_path = evaluate(scene, "rrt_connect", traces, parameters, shared_route=route)
            np.testing.assert_array_equal(saved_path, path)
            rows.append(row)
    write_csv(rows, output / "pursuit_cruise_1ms.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cpus-per-job", type=int, default=2)
    parser.add_argument("--extra-site", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--serial-check", action="store_true", help="Repeat the four main methods on seed 1000")
    parser.add_argument("--retry-budgets", action="store_true", help="Repeat existing decision cutoffs serially")
    parser.add_argument("--pursuit-speed-check", action="store_true", help="Test Pure Pursuit with cruise speed 1 m/s")
    args = parser.parse_args()
    extra_site = str(args.extra_site.resolve()) if args.extra_site else None
    output = args.output.resolve()
    if args.retry_budgets:
        retry_budgets(output, extra_site)
        return
    if args.pursuit_speed_check:
        check_pursuit_cruise_speed(output)
        return
    if args.jobs < 1 or args.cpus_per_job < 0:
        parser.error("--jobs must be positive and --cpus-per-job must be nonnegative")
    if args.serial_check and args.jobs != 1:
        parser.error("--serial-check requires one worker")

    cpu_groups = []
    ctx = multiprocessing.get_context("spawn")
    cpu_queue = None
    if args.jobs > 1 and args.cpus_per_job:
        cores = available_cores()
        if args.jobs * args.cpus_per_job > len(cores):
            parser.error(f"requested more than the {len(cores)} available logical CPUs")
        cpu_queue = ctx.Queue()
        for i in range(args.jobs):
            group = cores[i * args.cpus_per_job:(i + 1) * args.cpus_per_job]
            cpu_groups.append(group)
            cpu_queue.put(group)

    output.mkdir(parents=True, exist_ok=args.resume)
    design = dict(map_seeds=SEEDS, algorithm_seed=17, methods=METHODS, u_direct=POINT_METHODS,
                  jobs=args.jobs, cpu_groups=cpu_groups, python=os.sys.version)
    if args.serial_check:
        design.update(map_seeds=[SEEDS[0]], u_direct=[])
    design_path = output / "design.json"
    if args.resume and design_path.exists():
        previous_design = json.loads(design_path.read_text(encoding="utf-8"))
        new_design = json.loads(json.dumps(design))
        if any(previous_design[key] != new_design[key] for key in new_design if key not in {"jobs", "cpu_groups"}):
            parser.error("resume requires the original maps, algorithms and Python environment")
    else:
        design_path.write_text(json.dumps(design, indent=2), encoding="utf-8")

    # Alternate main and direct cases so that the longest episodes start early.
    tasks = []
    for seed in SEEDS:
        tasks.extend([(kind, seed, None) for kind in KINDS])
        if args.serial_check:
            break
        tasks.extend([("u_shape", seed, method) for method in POINT_METHODS])
    rows, pending = [], []
    for task in tasks:
        shard = case_csv(output, *task)
        if args.resume and shard.is_file():
            with shard.open(encoding="utf-8-sig", newline="") as handle:
                rows.extend(csv.DictReader(handle))
        else:
            pending.append(task)
    if args.resume and pending:
        with (output / "resumes.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(completed_episodes=len(rows), jobs=args.jobs, cpu_groups=cpu_groups)) + "\n")
    if args.jobs == 1:
        pending.sort(key=lambda task: task[2] is not None)

    with ProcessPoolExecutor(args.jobs, mp_context=ctx, initializer=init_worker,
                             initargs=(extra_site, cpu_queue)) as pool:
        mode = "serial" if args.jobs == 1 else "parallel"
        futures = [pool.submit(run_task, output, *task, mode) for task in pending]
        for future in as_completed(futures):
            rows.extend(future.result())
            ordered = sorted(rows, key=lambda row: (row["study"], row["scene"], int(row["seed"]), row["method"]))
            write_csv(ordered, output / "episodes.csv")
            target = len(KINDS) * len(METHODS) if args.serial_check else 140
            print(f"Saved {len(rows)}/{target} episodes", flush=True)


if __name__ == "__main__":
    main()
