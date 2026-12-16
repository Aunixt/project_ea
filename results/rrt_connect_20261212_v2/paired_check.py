"""Replay the two archived controllers on 30 additional maps, alternating order."""
import json
from pathlib import Path
import sys

from results.rrt_connect_20261202_v2.source.navlab import runner as before
from results.rrt_connect_20261212_v2.source.navlab import runner as after
from results.rrt_connect_20261212_v2.source.navlab.third_experiment import summarize, verify_trace


def main(folder):
    folder.mkdir(parents=True, exist_ok=False)
    methods = [("before", before), ("after", after)]
    records = {name: [] for name, _ in methods}
    scenes = [after.generate(kind, seed) for kind in after.KINDS for seed in range(2000, 2010)]
    for i, scene in enumerate(scenes):
        for name, runner in (methods if i % 2 == 0 else methods[::-1]):
            directory = folder/name
            row = runner.run(scene, "rrt_connect", runner.RRTParameters(), directory,
                             algorithm_seed=3)
            records[name].append(row)
            runner.write_csv(records[name], directory/"episodes.csv")
            verify_trace(scene, row, directory/(row["trace_id"]+".npz"))
        print(f"[{i+1}/{len(scenes)}] {scene.name} checked", flush=True)

    # Only the 'all' summary is independent of the original experiment's seed list.
    report = {"map_seeds": list(range(2000, 2010)), "algorithm_seed": 3,
              "episodes_checked": sum(map(len, records.values())),
              "before": summarize(records["before"])["all"],
              "after": summarize(records["after"])["all"]}
    (folder/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
