"""Validate submitted data from an extracted project. Keeps published tables read-only."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
COURSE = ROOT / "output/course_final"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_tables(a, b):
    left, right = rows(a), rows(b)
    require(len(left) == len(right), f"Row count differs: {a.name}")
    for n, (before, after) in enumerate(zip(left, right), 1):
        require(before.keys() == after.keys(), f"Different fields: {a.name}")
        for key, expected in before.items():
            value = after[key]
            if value != expected:
                try:
                    same = math.isclose(float(value), float(expected), rel_tol=1e-9, abs_tol=1e-8)
                except ValueError:
                    same = False
                require(same, f"{a.name}, row {n}, column {key}: {expected!r} vs {value!r}")


def check_base(restore=False):
    import course_audit as audit
    published = COURSE / "data"
    with ZipFile(COURSE / "reproduction/source.zip") as z:
        require(z.testzip() is None, "Damaged source archive")
        hashes = json.loads((published/"code.json").read_text(encoding="utf-8"))
        for name, expected in hashes.items():
            require(sha256(z.read(name.replace("\\", "/"))).hexdigest() == expected, name)
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        trace = dest / "raw"
        with ZipFile(COURSE / "原始轨迹与场景.zip") as z:
            names = z.namelist()
            require(len(names) == len(set(names)) and sum(k.endswith("/row.json") for k in names) == 920,
                    "Expected 920 distinct trials")
            for name in names:
                require((trace / name).resolve().is_relative_to(trace.resolve()), name)
            z.extractall(trace)
        old = audit.raw, audit.data
        try:
            audit.raw, audit.data = trace, dest
            checked = audit.audit()
            require(len(checked) == 920, "Missing trials")
            for name in ("episodes.csv", "summary.csv", "failures.csv"):
                check_tables(published/name, dest/name)
        finally:
            audit.raw, audit.data = old
        if restore:
            target = COURSE / "raw"
            require(not target.is_symlink(), "Use a real directory for raw/")
            for name in names:
                path = target/name
                require(path.resolve().is_relative_to(target.resolve()), name)
                if path.exists() and not name.endswith("/"):
                    require(path.read_bytes() == (trace/name).read_bytes(), f"Different local trace: {name}")
            for name in names:
                path = target/name
                if not name.endswith("/") and not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as f:
                        f.write((trace/name).read_bytes())
    print("Verified source and independent trajectory audit for all 920 trials.", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--restore", action="store_true", help="Also restore the 920 raw trials for replotting")
    cli.add_argument("--deep", action="store_true", help="Reconstruct every laser observation and guide")
    args = cli.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from the project directory")
    require(__debug__, "Run Python without -O so all physical checks are enabled")
    check_base(args.restore)
    for study, count in (("frontier_20261224", 870), ("cross_20261225", 1010)):
        require(len(rows(ROOT/"results"/study/"episodes.csv")) == count, study)
    options = ["--deep"] if args.deep else []
    for module, extra in (("verify_frontier", ["--match-course"]),
                          ("verify_cross", ["--workers", "3"] if args.deep else [])):
        subprocess.run([sys.executable, "-m", "experiments." + module, *options, *extra],
                       cwd=ROOT, check=True)
    print("All three studies verified. Doorway probes are checked separately.")


if __name__ == "__main__":
    main()
