"""Rebuild the DWA study summary and figures directly from verified traces."""
import csv
import json
from collections import defaultdict

import numpy as np
from shapely import LineString, box, distance, linestrings, points, union_all

from .reporting import SCENES, avg, fmt
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from .verification import check_dwa
from .worlds import DT, GOAL_TOLERANCE, RADIUS, Scene, astar


def replay_stops(states, applied, parameters, obstacles):
    """Independently brake from each recorded command, then measure swept clearance."""
    current = states[:-1].copy()
    velocity = applied.copy()
    samples = [current[:, :2].copy()]
    decrement = DT * np.array([parameters["linear_acceleration"], parameters["angular_acceleration"]])
    while np.any(velocity[:, 0] > 0) or len(samples) == 1:
        yaw = current[:, 2]
        direction = np.column_stack([np.cos(yaw), np.sin(yaw)])
        current[:, :2] += DT * velocity[:, :1] * direction
        current[:, 2] += DT * velocity[:, 1]
        samples.append(current[:, :2].copy())
        velocity = np.sign(velocity) * np.maximum(0., np.abs(velocity) - decrement)
    paths = linestrings(np.stack(samples, axis=1))
    return float(np.min(distance(paths, obstacles)) - RADIUS)


def verify_episode(folder, row, scene, expected_route, parameters):
    with np.load(folder / "traces" / (row["trace_id"] + ".npz")) as trace:
        states, actions = trace["states"], trace["actions"]
        applied, times = trace["applied"], trace["decision_ms"]
        route = trace["global_path"]
    n = row["steps"]
    assert states.shape == (n + 1, 3) and actions.shape == applied.shape == (n, 2)
    assert len(times) == n + int(row["failure_reason"] == "decision_budget")
    assert np.isfinite(times).all() and np.isfinite(states).all()
    np.testing.assert_allclose(states[0], scene.start)
    np.testing.assert_allclose(actions, applied, atol=1e-7)
    assert np.all((actions[:, 0] >= -1e-8) & (actions[:, 0] <= 1 + 1e-8))
    assert np.all(np.abs(actions[:, 1]) <= 1.5 + 1e-8)
    changes = np.diff(np.vstack(([0., 0.], actions)), axis=0)
    assert np.all(np.abs(changes) <= np.array([.15, .3]) + 1e-7)
    xy = states[:, :2]
    theta = states[:-1, 2]
    delta = DT * applied[:, :1] * np.column_stack((np.cos(theta), np.sin(theta)))
    np.testing.assert_allclose(np.diff(xy, axis=0), delta, atol=1e-8)
    angle_error = np.diff(states[:, 2]) - DT * applied[:, 1]
    np.testing.assert_allclose(np.exp(1j * angle_error), 1., atol=1e-8)
    goal_distance = np.linalg.norm(xy[-1] - scene.goal[:2])
    length = np.linalg.norm(delta, axis=1).sum()
    np.testing.assert_allclose(
        [length, goal_distance, n * DT, times.mean() if len(times) else 0.],
        [row["path_length_m"], row["goal_distance_m"], row["sim_time_s"], row["decision_mean_ms"]],
        atol=1e-8,
    )
    row["turn_rad"] = float(DT * np.abs(applied[:, 1]).sum())
    assert bool(row["success"]) == (goal_distance < GOAL_TOLERANCE and not row["collision"])
    assert bool(row["collision"]) == (row["failure_reason"] == "collision")
    if not row["success"]:
        assert row["failure_reason"]
    if row["failure_reason"].startswith("timeout"):
        assert n == 1200
        stalled = np.max(np.linalg.norm(xy[-100:] - xy[-1], axis=1)) < .3
        assert stalled == (row["failure_reason"] == "timeout_stalled")
    # Check the entire swept path independently of the simulator's point samples.
    line = LineString(xy) if n else points(xy[0])
    walls = [box(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in scene.rectangles]
    obstacles = union_all(walls + [box(0, 0, 20, 20).boundary])
    exact_clearance = line.distance(obstacles) - RADIUS
    row["exact_clearance_m"] = float(exact_clearance)
    if n:
        row["stop_margin_m"] = replay_stops(states, applied, parameters, obstacles)
    if not row["collision"]:
        assert exact_clearance > 0
    assert abs(exact_clearance - row["min_clearance_m"]) <= .005001
    if row["method"] == "astar_dwa":
        np.testing.assert_array_equal(route, expected_route)
        row["deviation_m"] = float(distance(points(xy), LineString(route)).mean())
    else:
        assert route.size == 0
    row["xy"] = xy


def read_results(folder, tasks):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    scenes = {(s["kind"], s["seed"]): Scene(**s) for s in manifest["scenes"]}
    routes = {key: astar(scene) for key, scene in scenes.items()}
    with (folder / "episodes.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    records = {}
    for row in rows:
        for field in ("seed", "success", "collision", "steps", "no_safe_steps"):
            row[field] = int(row[field])
        for field in ("path_weight", "path_length_m", "sim_time_s", "min_clearance_m",
                      "goal_distance_m", "decision_mean_ms", "global_planning_ms"):
            row[field] = float(row[field])
        key = row["scene"], row["seed"], row["method"], row["path_weight"]
        if key in records:
            raise ValueError(f"Duplicate result: {key}")
        scene = scenes[key[:2]]
        parameters = dict(manifest["default_parameters"], path_weight=row["path_weight"])
        if json.loads(row["parameters_json"]) != parameters:
            raise ValueError(f"Unexpected parameters: {key}")
        verify_episode(folder, row, scene, routes[key[:2]], parameters)
        records[key] = row
    if set(records) != set(tasks) or set(records) != set(map(tuple, manifest["tasks"])):
        raise ValueError("Incomplete or unexpected experiment matrix. Run dwa-study first.")
    assert len({row["trace_id"] for row in rows}) == len(rows)
    return scenes, routes, records


def summarize(records):
    groups = defaultdict(list)
    for (kind, seed, method, weight), row in records.items():
        groups[kind, method, weight].append(row)
    summary, pairs = [], []
    for (kind, method, weight), rows in sorted(groups.items()):
        successes = [r for r in rows if r["success"]]
        group = dict(scene=kind, method=method, weight=weight, n=len(rows), successes=len(successes),
                     collisions=sum(r["collision"] for r in rows),
                     fallbacks=sum(r["no_safe_steps"] for r in rows))
        for metric in ("sim_time_s", "path_length_m", "min_clearance_m", "deviation_m"):
            group[metric] = avg([r[metric] for r in successes if metric in r])
        for metric in ("decision_mean_ms", "global_planning_ms"):
            group[metric] = avg([r[metric] for r in rows])
        summary.append(group)
        if weight == 0:
            continue
        diffs = []
        for row in sorted(rows, key=lambda r: r["seed"]):
            control = records[kind, row["seed"], method, 0.]
            if row["success"] and control["success"]:
                delta = {metric: row[metric] - control[metric] for metric in
                         ("sim_time_s", "path_length_m", "min_clearance_m", "deviation_m")}
                diffs.append(dict(seed=row["seed"], **delta))
        pairs.append(dict(scene=kind, weight=weight, n=len(diffs), differences=diffs))
    return summary, pairs


def plot(folder, scenes, routes, records, pairs, weight):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.3), layout="constrained",
                             gridspec_kw={"height_ratios": [1.6, 1]})
    colors = ["#b84129", "#386aa1", "#007960"]
    for col, kind in enumerate(("u_shape", "random")):
        paired = next(p for p in pairs if p["scene"] == kind and p["weight"] == weight)
        diffs = paired["differences"]
        # Fixed U example and largest time increase on the random maps.
        seed = 1000 if kind == "u_shape" or not diffs else max(diffs, key=lambda d: d["sim_time_s"])["seed"]
        scene = scenes[kind, seed]
        ax = axes[0, col]
        for x, y, w, h in scene.rectangles:
            ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, color="#475362"))
        ax.plot(*routes[kind, seed].T, "--", color="#929da7", lw=1.5, label="A* 路线")
        variants = [("dwa", 0., "基础 DWA"), ("astar_dwa", 0., "路点引导"),
                    ("astar_dwa", weight, f"路点引导 + 偏离项 {weight:g}")]
        for (method, w, name), color in zip(variants, colors):
            row = records[kind, seed, method, w]
            xy = row["xy"]
            outcome = f"{row['sim_time_s']:.1f} s" if row["success"] else "未到达"
            ax.plot(*xy.T, lw=1.9, color=color, label=f"{name}  {outcome}")
            if not row["success"]:
                ax.scatter(*xy[-1], marker="x", color=color, s=45, zorder=5)
        ax.scatter(*scene.start[:2], marker="o", facecolor="white", edgecolor="#243143", zorder=6)
        ax.scatter(*scene.goal[:2], marker="*", color="#d89718", s=95, zorder=6)
        ax.set(xlim=(0, 20), ylim=(0, 20), xlabel="x / m", ylabel="y / m",
               title=f"{SCENES[kind]}   ·   seed {seed}")
        ax.set_aspect("equal")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, fontsize=8, frameon=False)
        ax = axes[1, col]
        values = [d["sim_time_s"] for d in diffs]
        labels = [str(d["seed"]) for d in diffs]
        ax.bar(labels, values, width=.68, color=[colors[2] if x < 0 else colors[0] for x in values])
        ax.axhline(0, color="#303b49", lw=.8)
        ax.set(xlabel="地图种子", ylabel="完成时间差 / s",
               title=f"{SCENES[kind]}   ·   加入偏离项后用时的变化")
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


def paired_findings(pairs, records, weight):
    lines = ["## 结果解读", ""]
    for pair in pairs:
        if pair["weight"] != weight or not pair["n"]:
            continue
        kind = pair["scene"]
        differences = pair["differences"]
        times = [d["sim_time_s"] for d in differences]
        clearance_change = np.mean([d["min_clearance_m"] for d in differences])
        lines.append(
            f"**{SCENES[kind]}。** {len(times)} 对成功样本中有 {sum(t < 0 for t in times)} 对用时缩短。"
            f"时间差均值为 {np.mean(times):+.2f} s，中位数为 {np.median(times):+.2f} s，"
            f"最小净距平均变化 {100 * clearance_change:+.1f} cm。"
        )
        if kind == "random":
            seed = max(differences, key=lambda d: d["sim_time_s"])["seed"]
            base = records[kind, seed, "astar_dwa", 0.]
            test = records[kind, seed, "astar_dwa", weight]
            lines.append(
                f"时间差最大的地图为 {seed}。加入偏离项后，累计绝对转角由 {base['turn_rad']:.2f} rad "
                f"变为 {test['turn_rad']:.2f} rad，路程由 {base['path_length_m']:.2f} m "
                f"变为 {test['path_length_m']:.2f} m。"
            )
        lines.append("")
    lines.extend([
        "代价项只约束 3 秒预测终点到前方路径的距离。机器人每次仅执行第一步，因此该项对整条实际轨迹的平均偏离没有单调性保证。"
        "时间、净距和偏离要结合起来判断。每类地图只有 10 个实例，且种子曾用于旧版评测。",
        "",
        "后续可在新种子上对照终点偏离与沿预测轨迹逐点平均偏离，固定前视距离和制动规则，同时统计累计绝对转角与超时次数，检验绕圈现象能否缓解。",
        "",
    ])
    return lines


def build(folder, tasks, weight):
    check_dwa()
    scenes, routes, records = read_results(folder, tasks)
    summary, pairs = summarize(records)
    plot(folder, scenes, routes, records, pairs, weight)
    failures = [{"id": row["trace_id"], "reason": row["failure_reason"]} for row in records.values()
                if not row["success"]]
    stops = {r["trace_id"]: r["stop_margin_m"] for r in records.values() if r["steps"]}
    count = sum(row["steps"] for row in records.values())
    minimum_stop = min(stops.values())
    data = dict(verified=len(records), summary=summary, paired=pairs, failures=failures,
                stop_checks=count, minimum_stop_clearance_m=minimum_stop, stop_clearance_by_run=stops)
    (folder / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# DWA 导航实验", "",
        f"共 {len(records)} 次 IR-SIM 仿真。三类场景各 10 张地图，种子 1000–1009。每幅地图先用 A* 检查可达性。"
        "基础 DWA 直接追踪终点。引导组在同一条 A* 路线上选取可见路点，并用不同权重惩罚预测终点到前方折线的距离。", "",
        f"主对照权重为 {weight:g} m⁻¹，依据预实验选定。U 形场景另测 0.15 和 0.4 m⁻¹。"
        "每步预测 3 s，执行 0.1 s。候选还须通过执行一步后按加速度限制刹停的扫掠净距检查。", "",
        *paired_findings(pairs, records, weight),
        "## 各场景结果", "",
        "| 场景 | 方法 | 到达 | 碰撞 | 完成时间 / s | 路程 / m | 最小净距 / m | 平均偏离 / m | 决策 / ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in summary:
        name = "基础 DWA" if g["method"] == "dwa" else f"路点引导 λ={g['weight']:g}"
        cells = [SCENES[g["scene"]], name, f"{g['successes']}/{g['n']}", str(g["collisions"])]
        for key in ("sim_time_s", "path_length_m", "min_clearance_m", "deviation_m", "decision_mean_ms"):
            cells.append(fmt(g[key], 3 if key.endswith("_m") else 2) if g[key]["n"] else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "表中为地图间均值 ± 样本标准差。时间、路程、净距及偏离仅统计成功样本。"
                  "偏离按各时刻机器人中心到整条 A* 折线的最短距离取平均。决策耗时覆盖全部地图，先在每次运行内求均值。"
                  "初始化 A* 耗时单列在 CSV 中。", "",
                  "## 同图配对差值", "",
                  "各项均为加偏离项减去仅用路点引导的结果，仅纳入双方均成功的地图。负时间差表示加偏离项后更快。", "",
                  "| 场景 | λ / m⁻¹ | 配对数 | 更快 / 持平 / 更慢 | 时间差 / s | 路程差 / m | 净距差 / m | 偏离差 / m |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for pair in pairs:
        diffs = pair["differences"]
        times = np.array([d["sim_time_s"] for d in diffs])
        counts = f"{sum(times < 0)} / {sum(times == 0)} / {sum(times > 0)}"
        cells = [SCENES[pair["scene"]], str(pair["weight"]), str(len(diffs)), counts]
        for key in ("sim_time_s", "path_length_m", "min_clearance_m", "deviation_m"):
            cells.append(fmt(avg([d[key] for d in diffs]), 3) if diffs else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "![两类场景的实际轨迹与逐图时间差](comparison.png)", "",
                  "左图固定展示 U 形地图 1000。右图选取随机障碍中配对时间差最大的案例。"
                  "圆点为起点，星号为终点，叉号表示未到达时的最终位置。两幅柱状图独立设定纵轴范围。", "",
                  "## 数据复核", "",
                  f"逐次核对了 {len(records)} 份轨迹的速度、加速度、位姿更新、路径长度、耗时、到达状态和连续几何净距。"
                  f"共 {len(failures)} 次未到达，触发最大制动回退 {sum(g['fallbacks'] for g in summary)} 步。"
                  f"对 {count:,} 条实际指令逐步回放执行一次后立即制动的过程，"
                  f"用 Shapely 对制动折线求得的全局最小净距为 {minimum_stop*100:.2f} cm。"
                  "逐图差值及失败清单见 [summary.json](summary.json)，完整记录见 [episodes.csv](episodes.csv)。", ""])
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Verified {len(records)} runs. Report: {folder / 'report.md'}")
