"""Package real paired trajectories as a standalone offline replay (Edge or Chrome)."""
import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def packed(z, row):
    data = dict(states=np.round(z["states"], 4).tolist(),
                length=round(float(row["path_length_m"]), 3),
                gap=round(float(row["min_clearance_m"]), 3),
                reason=row["failure_reason"], timing=round(float(row["p95_ms"]), 2))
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
    for root in roots:
        meta = json.loads((root/"design.json").read_text(encoding="utf8"))
        with (root/"episodes.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = {(r["scene"], int(r["seed"]), int(r["algorithm_seed"]), r["policy"]): r
                    for r in csv.DictReader(f)}
        for kind, index in meta["maps"]:
            for seed in meta["seeds"]:
                scene = json.loads((root/f"known/scenes/{kind}_{index}.json").read_text(encoding="utf8"))
                case = {"scene": scene}
                for method, name in [("known", "known"), (policy, "online")]:
                    row = rows[kind, index, seed, method]
                    with np.load(root/method/(row["trace_id"]+".npz")) as z:
                        case[name] = packed(z, row)
                b = json.dumps(case, separators=(",", ":")).encode()
                records.append(dict(kind=kind, map=index, seed=seed, range=meta["range_m"],
                                    suite=meta["suite"], data=base64.b64encode(
                                        gzip.compress(b, compresslevel=6, mtime=0)).decode()))
    return records


def render(roots, output, policy):
    template = Path(__file__).with_name("frontier_replay.html").read_text(encoding="utf8")
    cases = collect(roots, policy)
    raw = json.dumps(cases, separators=(",", ":")).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*CASES*/[]", raw), encoding="utf8")
    print(output, len(cases), "pairs", output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--policy", default="wide")
    args = parser.parse_args()
    render(args.roots, args.output, args.policy)
