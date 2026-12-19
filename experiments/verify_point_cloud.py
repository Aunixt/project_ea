"""Verify the published static-navigation archive using only the standard library."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/point_cloud"
MODEL = ROOT / "navlab/methods/neupan/model/circle_r020_16gon.pth"
MODEL_SHA = "56081498abaa767e5c0a786d87ec892339d8477a3a0afafbb42636193246b84b"
COUNTS = {"static30": 200, "optimization": 564, "speed": 900}


def check_episodes(group, archive):
    folder = {"speed": "exact_speed_multi", "static30": "assignment_static30_paired"}[group]
    table = DATA / group / "episodes.csv"
    if table.read_bytes() != archive.read(f"{folder}/episodes.csv"):
        raise ValueError(f"{group}: published episodes differ from the archive")
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if group == "speed":
        triples = Counter((r["scene"], r["seed"], r["algorithm_seed"]) for r in rows)
        if len(triples) != 240 or set(triples.values()) != {3}:
            raise ValueError("Missing paired speed trials")
        if any(r["success"] != "1" or r["collision"] != "0" for r in rows):
            raise ValueError("Unexpected failure in the speed benchmark")
    elif Counter(r["study"] for r in rows) != {"main": 120, "u_direct": 20}:
        raise ValueError("Missing static trials")
    for row in rows:
        trace = row.get("trace") or row.get("trace_file")
        if not trace:
            task = "main" if row["study"] == "main" else row["method"]
            trace = f"traces/{row['scene']}_{row['seed']}/{task}/{row['trace_id']}.npz"
        archive.getinfo(folder + "/" + trace.replace("\\", "/"))
        if row["method"] == "neupan" and row["model_sha256"] != MODEL_SHA:
            raise ValueError(f"Unexpected checkpoint for {trace}")
    print(f"{group}: {len(rows)} episode references verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="restore runs to a new directory")
    dest = parser.parse_args().extract
    hashes = json.loads((DATA / "sha256.json").read_text(encoding="utf-8"))
    files = {DATA / name: digest for name, digest in hashes.items()}
    files[MODEL] = MODEL_SHA
    for path, expected in files.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")
    print(f"Verified {len(files)} SHA-256 checksums including the DUNE checkpoint")
    for group, count in COUNTS.items():
        with ZipFile(DATA / group / "traces.zip") as archive:
            if archive.testzip() or sum(n.endswith(".npz") for n in archive.namelist()) != count:
                raise ValueError(f"Invalid {group} archive")
            if group != "optimization":
                check_episodes(group, archive)
            print(f"{group}: {count} NPZ files")
    if dest:
        dest.mkdir(exist_ok=False, parents=True)
        for group in COUNTS:
            with ZipFile(DATA / group / "traces.zip") as archive:
                archive.extractall(dest)
        print(f"Restored runs under {dest}")


if __name__ == "__main__":
    main()
