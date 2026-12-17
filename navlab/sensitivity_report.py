"""Generate the experiment report only after checking the recorded episodes."""
import json

from .reporting import SCENES, fmt
from .sensitivity import HORIZONS, MODES
from .sensitivity_analysis import fixed_states, read, summarize
from .sensitivity_case import case_study
from .sensitivity_plots import LABEL, name, plot
from .verification import check_dwa


def table(lines, headers, rows):
    lines.extend(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    for row in rows:
        assert len(row) == len(headers)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def stat(group, key, digits=2, *, scale=1, value="mean"):
    x = group[key][value]
    return "—" if x is None else f"{x*scale:.{digits}f}"


def pair_table(lines, data, exp):
    cost = exp=="cost"
    lines += ["### 同图配对", "",
              "差值为当前组减去参照组。仅比较双方都到达的地图，快、平、慢按仿真步数统计。"
              "时间差同时给出均值与中位数，便于判断少数长时间绕行对均值的影响。", ""]
    rows = []
    for p in data["paired"]:
        if p["experiment"] != exp or (cost and p["variant"]=="none"):
            continue
        group = SCENES[p["scene"]] if cost else name(p["scene"],p["method"])
        comparison = (f'{LABEL[p["variant"]]} − {LABEL[p["control"]]}' if cost
                      else f'{p["variant"]:g} − 3 s')
        rows.append([group, comparison, p["n"], f'{p["faster"]} / {p["tied"]} / {p["slower"]}',
                     stat(p,"sim_time_s"), stat(p,"sim_time_s",value="median"), stat(p,"path_length_m"),
                     stat(p,"exact_clearance_m",3), stat(p,"deviation_m",3) if cost else stat(p,"turn_rad")])
    table(lines, ["场景","对照","对数","快 / 平 / 慢","时间差 / s","中位差 / s","路程差 / m",
                  "净距差 / m","偏离差 / m" if cost else "转角差 / rad"], rows)


def cost_section(lines, data):
    groups = [g for g in data["summary"] if g["experiment"]=="cost"]
    lines += ["## 一、路径偏离代价形式", "",
              "随机障碍和 U 形各 10 张地图，种子 2000–2009。固定同图 A* 路线、2.5 m 可见路点前视、"
              "3 s 预测和 0.1 s 控制周期。四种设置在每张地图上各跑一次，随种子轮换顺序，共 80 次。", "",
              "对每条候选轨迹，取未来 30 个采样点到同一段前方 A* 折线的最短距离 dᵢ。"
              "折线从已推进的路径索引开始，延伸到覆盖前视距离加最大预测行程的线段。"
              "原得分 0.6H + 0.4D + 0.35S 减去 λC。仅路点组 λ = 0，其余 λ = 0.05 m⁻¹，"
              "C 分别取 d₃₀、各 dᵢ 的算术平均值或最大值。相同权重下三种代价的典型幅度可能不同。", "",
              "下表按实际执行轨迹测量。偏离取所有记录位置（含初始位置）到完整 A* 折线的距离，"
              "先在单次运行内求均值和最大值，再跨地图平均。路程比为实际路程除以 A* 折线长度，"
              "可因切角及提前进入目标圆而小于 1。转角为 Σ|ω|Δt，角速度总变差为 Σ|ωᵢ−ωᵢ₋₁|。", ""]
    table(lines, ["场景","代价","到达","时间 / s","路程 / m","路程比","净距 / m","偏离 / m",
                  "最大偏离 / m","转角 / rad","总变差 / (rad/s)","决策 / ms"],
          [[SCENES[g["scene"]], LABEL[g["variant"]], f'{g["successes"]}/{g["n"]}', fmt(g["sim_time_s"]),
            stat(g,"path_length_m"),stat(g,"length_ratio",3),stat(g,"exact_clearance_m",3),
            stat(g,"deviation_m",3),stat(g,"max_deviation_m",3),stat(g,"turn_rad"),
            stat(g,"omega_tv"),stat(g,"decision_mean_ms")] for g in groups])
    for scene in ("random","u_shape"):
        subset = [g for g in groups if g["scene"]==scene]
        n = len(subset[0]["common_seeds"])
        if n:
            nearest = min(subset, key=lambda g:g["common_deviation_m"]["mean"])
            fastest = min(subset, key=lambda g:g["common_sim_time_s"]["mean"])
            lines += [f'**{SCENES[scene]}**　四组均到达的 {n} 张地图中，'
                      f'平均偏离最小的是{LABEL[nearest["variant"]]}组（{stat(nearest,"common_deviation_m",3)} m），'
                      f'平均用时最短的是{LABEL[fastest["variant"]]}组（{stat(fastest,"common_sim_time_s")} s）。', ""]
    lines += ["![同一地图上四种偏离代价的配对比较](cost.png)", ""]
    pair_table(lines, data, "cost")
    lines += ["### 单张地图对平均值的影响", "",
              "以终点代价为参照，逐次移去一张地图，找出使平均时间差变化最大的样本。"
              "这项事后检查只用于判断均值是否稳健，所有样本都保留在主结果中。", ""]
    for p in data["paired"]:
        if p["control"] != "end" or p["variant"] not in ("mean","max") or not p["influence"]:
            continue
        x = p["influence"]
        lines += [f'- {SCENES[p["scene"]]}中，{LABEL[p["variant"]]}组在 {p["closer"]}/{p["n"]} 张地图上的'
                  f'实际平均偏离更小。时间差均值为 {stat(p,"sim_time_s")} s，其中 {x["seed"]} 号地图'
                  f'相差 {x["delta"]:+.2f} s。去掉该图后平均时间差为 {x["without"]:+.2f} s。']
    lines.append("")


def case_section(lines, records, case):
    lines += ["### 单独复现随机地图 1009", "",
              "上一轮终点代价在这张地图上出现绕圈。用相同四种设置重跑，以下 4 次只作故障分析，不计入新地图汇总。", ""]
    rows = []
    for m in MODES:
        r = records["case","random",1009,"astar_dwa",m,3.]
        rows.append([LABEL[m],r["failure_reason"] or "到达",r["sim_time_s"],
                     *[f"{r[k]:.3f}" for k in ("path_length_m","deviation_m","max_deviation_m","turn_rad","omega_tv")]])
    table(lines, ["代价","结果","耗时 / s","路程 / m","偏离 / m","最大偏离 / m","转角 / rad","总变差 / (rad/s)"], rows)
    lines += ["![地图 1009 的轨迹、偏离与实际角速度](case_1009.png)", ""]
    if case:
        lines += [f'仅路点组与终点组首次选出不同指令的时刻为 {case["t_s"]:.1f} s。'
                  f'在该共同状态下，对相同的 {case["candidates"]} 个安全候选重新评分。'
                  "每行给出一种规则选出的动作，后四列为该动作在各规则下的得分。按列比较，"
                  "同一列中得分越高越好。均值和最大值两行是同状态下的离线判断。"
                  "单次分歧能说明排序如何改变，不能单凭这一步解释后续全部绕行。", ""]
        table(lines, ["选取规则","v / (m/s)","ω / (rad/s)","曲率 / m⁻¹","仅路点分","终点分","均值分","最大值分"],
              [[LABEL[m],f'{r["v"]:.3f}',f'{r["omega"]:.3f}',
                "—" if r["curvature"] is None else f'{r["curvature"]:.3f}',
                *[f'{r["scores"][k]:.6f}' for k in MODES]] for m,r in case["choices"].items()])


def horizon_section(lines, data):
    groups = [g for g in data["summary"] if g["experiment"]=="horizon"]
    lines += ["## 二、预测时域敏感性", "",
              "对随机障碍、U 形和狭窄通道各 10 张新地图（种子 3000–3009），基础 DWA 分别预测 "
              "0.5、1、2、3、5 s，即 5、10、20、30、50 步，共 150 次。相同 U 形地图再加跑 50 次 A* "
              "路点引导（λ = 0）。五档时域保持采样、权重及控制周期一致，执行一步后的制动一直模拟到平移停止。"
              "改变时域同时影响航向评分和预测碰撞筛选。不同组实际经过的状态也会改变，安全候选占比不能单独解释成时域的直接作用。", "",
              "安全候选占比为每步通过预测和制动检查的候选数除以采样数，再逐次、逐图取均值。"
              "近静止指 v < 0.05 m/s 且 |ω| < 0.1 rad/s。停滞指达到 120 s 时最后 100 个位置与末位置相距均小于 0.3 m。"
              "P95 先在每次仿真内计算，再跨地图求均值。", ""]
    table(lines, ["场景","T / s","到达","停滞","回退步","时间 / s","路程 / m","净距 / m","安全 %","近静止 %",
                  "决策 / ms","P95 / ms"],
          [[name(g["scene"],g["method"]),f'{g["variant"]:g}',f'{g["successes"]}/{g["n"]}',g["stalled"],
            g["fallbacks"],fmt(g["sim_time_s"]) if g["successes"] else "—",stat(g,"path_length_m"),
            stat(g,"exact_clearance_m",3),stat(g,"safe_fraction",1,scale=100),
            stat(g,"stationary_fraction",1,scale=100),stat(g,"decision_mean_ms"),stat(g,"decision_p95_ms")]
           for g in groups])
    lines += ["![时域对到达、可选速度、近静止和耗时的影响](horizon.png)", "",
              "![不同预测时域的实际轨迹](horizon_examples.png)", "",
              "随机地图选取按种子排序第一张各时域到达结果不一致的地图，其他场景固定展示首张。"
              "叉号标记未到达时的末位置，虚线是引导组使用的路线。曲线重叠时可结合上表判断。", ""]
    pair_table(lines, data, "horizon")
    indexed = {(g["scene"], g["method"], g["variant"]):g for g in groups}
    u = indexed["u_shape","dwa",3.]
    guided = [indexed["u_shape","astar_dwa",h] for h in HORIZONS]
    success = "、".join(str(indexed["random","dwa",h]["successes"]) for h in HORIZONS)
    lines += ["### 如何理解时域的作用", "",
              f"随机障碍中，基础 DWA 在五档时域下分别到达 {success} 张地图。"
              "成功集合随时域变化，比较完成时间时应先看配对数。"
              "狭窄通道的起终点基本正对门洞，这组结果主要反映直行通过单个门洞的表现。", "",
              f'U 形障碍需要先朝远离目标的方向退出开口。3 s 基础组平均有 {stat(u,"safe_fraction",1,scale=100)}% '
              f'的候选通过检查，近静止时间却占 {stat(u,"stationary_fraction",1,scale=100)}%。'
              f'五档时域合计，基础组到达 {sum(indexed["u_shape","dwa",h]["successes"] for h in HORIZONS)}/50 次，'
              f'仅加入 A* 路点后到达 {sum(g["successes"] for g in guided)}/50 次。'
              "这组对照说明，追踪哪个局部目标对脱困很重要。"
              "在本实验范围内，单纯延长恒速预测无法替代全局引导。", "",
              "下一步可在新的随机地图上交叉测试路点引导下的时域和偏离代价，"
              "检查短时域是否仍能缓解绕圈，并分别记录最小净距和决策成本。"
              "当前时域实验中引导组的偏离权重为零，不能直接推断两项改动组合后的效果。", ""]
    fixed = data["fixed_states"]
    lines += ["### 补充对照：在相同位姿和速度下改变时域", "",
              f'从 3 s 组每张地图的实际轨迹中，从起点开始每隔 1 s 取样，共 {fixed["n"]:,} 个状态。'
              "保持位姿、上一步实际速度及障碍相同，离线重算五档时域的候选筛选，不执行新动作。"
              "每个状态下都核对了 3 s 档与原记录的一致性。下表为安全候选百分比，先在单图内平均再跨图平均。", ""]
    table(lines, ["轨迹来源", *[f"{h:g} s" for h in HORIZONS]],
          [[name(r["scene"],r["method"]), *[f"{v*100:.1f}" for v in r["fractions"]]] for r in fixed["groups"]])
    lines += ["固定状态下，较长预测包含较短预测的全部采样点，制动检验也一致。"
              "逐状态检查确认，延长时域时安全候选数从未增加。闭环运行中的比例还取决于机器人进入哪些位置、"
              "以多快的速度行驶以及停留多久。速度为零的候选也可能通过检查，因此安全候选多并不保证能向目标推进。"
              "这些离线重算没有计入仿真次数、成功率或计时结果。", ""]


def build(folder):
    check_dwa()
    scenes, routes, records = read(folder)
    data = summarize(folder, records)
    data["fixed_states"] = fixed_states(folder,scenes,records)
    data["case"] = case_study(folder,scenes["random",1009],routes["random",1009],records)
    plot(folder, scenes, routes, records, data["summary"])
    (folder/"summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    lines = ["# DWA 路径偏离代价与预测时域实验", "",
             "两组实验使用独立种子。到达要求距目标小于 0.3 m 且无碰撞。时间为仿真时间，"
             "决策耗时为本机实测，不含渲染和初始化 A*。完成时间、路程、偏离、转角与最小净距仅汇总到达的运行，"
             "其余诊断覆盖全部运行。表内 ± 为地图间样本标准差。每类仅 10 张静态地图，结果用于比较本配置。", ""]
    cost_section(lines,data)
    case_section(lines,records,data["case"])
    horizon_section(lines,data)
    lines += ["## 三、复核与数据", "",
              f'逐一核对 {data["verified"]} 次运行的场景、参数、动作、速度与加速度约束、位姿积分、'
              f'到达判据、候选计数和计时。共 {data["collisions"]} 次碰撞，{len(data["failures"])} 次未到达，'
              f'无安全候选时共执行 {data["fallbacks"]} 步最大制动。', "",
              f'用 Shapely 独立测量连续折线的最小净距，实际轨迹最小值为 {100*data["min_clearance_m"]:.3f} cm。'
              f'对 {data["steps"]:,} 条指令分别回放执行一步后立即制动的轨迹，最小净距为 {100*data["min_stop_m"]:.3f} cm，'
              f'有 {len(data["below_margin"])} 次运行的制动净距不超过 7 cm。'
              f'{data["decisions"]:,} 次决策中 {data["over_100ms"]} 次超过 100 ms 控制周期。'
              "这些测量只覆盖记录的动作和本机负载。", "",
              "[实验配置](manifest.json) · [原始结果](episodes.csv) · [逐次复算指标](metrics.csv) · "
              "[逐图差值](paired.csv) · [固定状态筛选](fixed_states.csv) · [统计量、失败清单与候选评分](summary.json)", ""]
    (folder/"report.md").write_text("\n".join(lines),"utf-8")
    print(f'Verified {len(records)} episodes. Report: {folder / "report.md"}')
