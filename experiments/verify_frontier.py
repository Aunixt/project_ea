"""Verify archived scan-only experiments offline, without JAX or a GPU."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .frontier_audit import audit, require
from .frontier_report import report, table
from .frontier_twins import evaluate


def verify(directory, work, deep=False, course=False, replay=None):
    roots = []
    for line in (directory/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        checksum, name = line.split("  ")
        path = directory/name
        require(path.resolve().is_relative_to(directory.resolve()), "unexpected archive location")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == checksum, name)
        root = work/path.stem
        with ZipFile(path) as z:
            require(all((work/f).resolve().is_relative_to(root.resolve()) for f in z.namelist()),
                    "unexpected member")
            z.extractall(work)
        roots.append(root)
        if deep or course:
            saved = table(root/"audit.csv")
            match = course and any(int(r["course_matched"]) for r in saved)
            audit(root, replay=deep, course=match)
            checked = table(root/"audit.csv")
            require(len(saved) == len(checked), "audit length")
            for a, b in zip(saved, checked):
                for key in ("policy", "trace_id", "routes_checked", "edges_checked"):
                    require(a[key] == b[key], f"{name} {key}")
                require(abs(float(a["continuous_gap_m"]) - float(b["continuous_gap_m"])) < 1.e-8,
                        "continuous clearance")
                if deep:
                    require(a["scans_replayed"] == b["scans_replayed"], "scan count")
                if match:
                    require(a["course_matched"] == b["course_matched"], "course trace")
            if (root/"twins.csv").exists():
                twins = table(root/"twins.csv")
                evaluate(root)
                require(table(root/"twins.csv") == twins, "fork comparison")
            with ZipFile(path) as z:
                z.extract(f"{root.name}/audit.csv", work)
    report(roots, work/"checked", archive=False)
    for name in ("summary.csv", "episodes.csv", "maps.csv"):
        old, new = table(directory/name), table(work/"checked"/name)
        require(len(old) == len(new), name)
        for a, b in zip(old, new):
            require(a.keys() == b.keys(), name)
            for key in a:
                if a[key] != b[key]:
                    require(abs(float(a[key])-float(b[key])) < 1.e-7, f"{name} {key}")
    if (directory/"latency.csv").exists():
        records = table(directory/"latency.csv")
        with np.load(directory/"serial_ms.npz") as timings:
            require(len(timings.files) == len(records), "repeat trials")
            for i, r in enumerate(records):
                values = timings[f"trial_{i}"]
                require(int(r["decisions"]) == len(values), "repeat steps")
                require(int(r["serial_over100"]) == sum(values > 100), "repeat overshoots")
                np.testing.assert_allclose([float(r[k]) for k in
                                            ("serial_mean_ms", "serial_p95_ms", "serial_max_ms")],
                                           [values.mean(), np.percentile(values, 95), values.max()])
    if (directory/"twins.csv").exists():
        require(table(directory/"twins.csv") == table(work/"lidar_forks"/"twins.csv"), "twins table")
    if (directory/"gate_driving.csv").exists():
        from .frontier_gate_probe import verify as verify_gates
        verify_gates(directory, deep=deep)
    print(f"Verified {len(roots)} archives and three tables")
    if replay:
        from .frontier_replay import render
        gates = directory/"gate_traces.zip"
        render(roots, replay, "all", gates if gates.exists() else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, nargs="?", default=Path("results/frontier_20261224"))
    cli.add_argument("--deep", action="store_true", help="Regenerate scans, check route and motion logs")
    cli.add_argument("--match-course", action="store_true", help="Compare with course traces from the Git archive or release ZIP")
    cli.add_argument("--replay", type=Path, help="Regenerate the standalone paired replay from archives")
    args = cli.parse_args()
    with TemporaryDirectory() as scratch:
        verify(args.directory, Path(scratch), args.deep, args.match_course, args.replay)
