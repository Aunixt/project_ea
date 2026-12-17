"""Paired planning-only budget sweep. No simulator or tracking outcomes here."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from navlab.evaluation.p1_sampling import check_path
from navlab.evaluation.runner import write_csv
from navlab.methods.rrt_adaptive import Parameters
from .p2 import replay_search
from .p2_cases import blocks
from .verify_p1 import records


def evaluate():
    rng = np.random.default_rng(1802)
    for suite, scene, _, seed in blocks():
        if suite not in ("double", "triple", "jitter"):
            continue
        for budget in (200, 500, 1000, 5000):
            params = Parameters(max_iterations=budget)
            for method in rng.permutation(["rrt_adaptive", "rrt_guided"]).tolist():
                path, stats = replay_search(scene, params, seed, method)
                length, gap = check_path(scene, path, params.path_margin) if len(path) else ("", "")
                yield dict(suite=suite, scene=scene.name, seed=seed, budget=budget, method=method,
                           success=int(bool(len(path))), length_m=length, clearance_m=gap, **stats)


def sweep(folder, verify_only):
    file = folder/"budgets.csv"
    if not verify_only and file.exists():
        raise FileExistsError(file)
    rows = list(evaluate())
    if verify_only:
        for expected, saved in zip(rows, records(file), strict=True):
            for key, value in expected.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(value, float(saved[key]), rtol=0, atol=1e-8)
                elif str(value) != saved[key]:
                    raise ValueError((expected, saved))
    else:
        write_csv(rows, file)
    counts = Counter((r["budget"], r["suite"], r["method"]) for r in rows if r["success"])
    print(len(rows), "planning trials")
    for budget in (200, 500, 1000, 5000):
        for suite in ("double", "triple", "jitter"):
            print(budget, suite, *(counts[budget, suite, m] for m in ("rrt_adaptive", "rrt_guided")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    sweep(args.directory, args.verify_only)
