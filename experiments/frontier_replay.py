"""Package real paired trajectories as a standalone offline replay (Edge or Chrome)."""
import argparse
import base64
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def packed(z, row):
    data = dict(states=np.round(z["states"], 4).tolist(),
                length=round(float(row["path_length_m"]), 3),
                gap=round(float(row["min_clearance_m"]), 3),
                reason=row["failure_reason"],
                timing=round(float(row["p95_ms"]), 2) if row["p95_ms"] else None)
    if row["policy"] == "known":
        data["path"] = z["global_path"].tolist()
    else:
        # Row-major in screen coordinates. Compress each trial separately so
        # the browser only needs to decode the selected trial.
        data["routes"] = [
            dict(t=int(t), reason=str(reason), target=bool(terminal), edge=front.tolist(),
                 path=np.round(z[f"route_{t}"], 4).tolist())
            for t, reason, terminal, front in zip(z["route_ticks"], z["route_reasons"],
                                                 z["route_terminal"], z["frontiers"])]
        data["n"] = len(z["first_seen"])
        for key in ("first_seen", "first_hit"):
            matrix = z[key].T[::-1, :].astype("<i2")
            data[key] = base64.b64encode(matrix.tobytes()).decode()
    return data


def collect(roots, policy):
    records = []
    index = {}
    for root in roots:
        meta = json.loads((root/"design.json").read_text(encoding="utf8"))
        with (root/"episodes.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        by_id = {(r["scene"], int(r["seed"]), int(r["algorithm_seed"]), r["policy"]): r
                 for r in rows}
        for kind, map_id in meta["maps"]:
            for seed in meta["seeds"]:
                key = (kind, map_id, seed, meta["range_m"])
                for method in meta["policies"]:
                    if method != "known" and policy not in ("all", method):
                        continue
                    methods = index.setdefault(key, {})
                    if method in methods:
                        raise ValueError(f"Duplicate {method} for {key}")
                    methods[method] = (root/method, by_id[kind, map_id, seed, method], meta["suite"])
    for (kind, map_id, seed, radius), methods in index.items():
        for choice in sorted(set(methods)-{"known"}, key=lambda p: (p != "wide", p)):
            case = {}
            for method, name in [("known", "known"), (choice, "online")]:
                folder, row, suite = methods[method]
                scene = json.loads((folder/f"scenes/{kind}_{map_id}.json").read_text(encoding="utf8"))
                if case.setdefault("scene", scene) != scene:
                    raise ValueError(f"Unpaired map {kind}_{map_id}")
                with np.load(folder/(row["trace_id"]+".npz")) as z:
                    case[name] = packed(z, row)
            b = json.dumps(case, separators=(",", ":")).encode()
            records.append(dict(kind=kind, map=map_id, seed=seed, range=radius, policy=choice,
                                suite=methods["known"][2], data=base64.b64encode(
                                    gzip.compress(b, compresslevel=6, mtime=0)).decode()))
    return records


def gate_cases(path):
    """Include the rejected full-map paths and the 120 s timeouts too."""
    with ZipFile(path) as archive:
        records = csv.DictReader(io.StringIO(archive.read("driving.csv").decode("utf-8-sig")))
        groups = {}
        for row in records:
            key = int(row["seed"]), int(row["algorithm_seed"])
            label = row["variant"]
            scene = json.loads(archive.read(f"{label}/scenes/narrow_{key[0]}.json"))
            data = groups.setdefault(key, {"scene": scene, "width": row["gap_m"]})
            if scene != data["scene"]:
                raise ValueError("Unpaired gate")
            with np.load(io.BytesIO(archive.read(f"{label}/{row['trace_id']}.npz"))) as z:
                data[label] = packed(z, dict(row, policy=label))
        for (index, seed), data in groups.items():
            for label in ("grid10", "grid05"):
                case = dict(scene=data["scene"], known=data["known"], online=data[label])
                b = json.dumps(case, separators=(",", ":")).encode()
                yield dict(kind="narrow", map=index, seed=seed, range=6, policy=label,
                           suite="gate", width=data["width"], data=base64.b64encode(
                               gzip.compress(b, compresslevel=6, mtime=0)).decode())


def render(roots, output, policy, gates=None):
    template = Path(__file__).with_name("frontier_replay.html").read_text(encoding="utf8")
    cases = collect(roots, policy)
    if gates:
        cases.extend(gate_cases(gates))
    raw = json.dumps(cases, separators=(",", ":")).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*CASES*/[]", raw), encoding="utf8")
    print(output, len(cases), "pairs", output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--policy", default="wide")
    parser.add_argument("--gates", type=Path, help="Optional gate_traces.zip")
    args = parser.parse_args()
    render(args.roots, args.output, args.policy, args.gates)
