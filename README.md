# 选题 A：移动机器人避障导航

> [四人协作指南](CONTRIBUTING.md)  |  `run.py compare --methods dwa astar_dwa --output results/runs/check01`

这是按课程选题 A 做的可运行起步工程。使用 **IR-SIM 2.12.1** 驱动差速机器人，比较自行实现的基础 DWA 与 A* 路线引导 DWA。

第三种方法 **RRT-Connect + Pure Pursuit** 于 2026-12-12 完成优化。原 30 张地图共 90 次仿真全部到达，零碰撞，平均完成时间从 26.81 秒降至 25.49 秒。另用 30 张新地图做配对复核，结果见文末“第三种方法”。既有 100 次 DWA 实验单独保留。

已经在本机搭建独立环境并完成 100 次正式运行：三类场景各 10 个实例、两种方法，以及同一组 10 个狭窄通道实例上的三档避障权重实验。中档结果复用主实验，故总计 100 次。失败和超时均保存。

## RRT 拓展实验（2026-12-17）

[P4 自适应等待与独立测试](results/p4_20261217/README.md)使用 `rrt_cost` 比较继续等待和换路的预计耗时。用 `rrt_online` 复现固定阈值策略。建议以 `rrt_cached` 演示自适应决策，它会在停车位置和障碍预测不变时复用绕行路线。

```powershell
python run.py demo --scene door_detour --method rrt_cached --seed 9100 --algorithm-seed 17 --show-path --speed 4
python run.py demo --scene door_reopen --method rrt_cost --seed 9101 --wait-seconds 1.5 --max-wait 7 --switch-penalty 0.8 --output results/runs/cost_demo01
python run.py compare --suite doors --methods rrt_online rrt_cost --algorithm-seed 17 --replan-iterations 650 --output results/runs/cost_pair01
```

### 命令行调参

`demo` 和 `compare` 均支持下列控制器选项。批量比较时只传所选方法都支持的参数，配置会写入 `episodes.csv` 的 `parameters_json`。单次演示可用 `--output` 指定新目录保留 CSV 和轨迹，省略则沿用 `results/demo`，同名轨迹会更新。

| 用途 | 参数与 rrt_cost 默认值 |
|---|---|
| RRT 搜索 | `--max-iterations 5000`、`--step-size 0.7`、`--goal-bias 0.1`、`--passage-bias 0.15`、`--path-margin 0.22` |
| 预测余量 | `--buffer-rate 0.12`（米/秒） |
| 在线重规划 | `--wait-seconds 1`、`--stall-seconds 3`、`--retry-seconds 2`、`--replan-iterations 650` |
| 成本决策 | `--max-wait 7`、`--route-speed 0.85`（估计行驶速度）、`--switch-penalty 0.6`（秒） |
| 演示窗口 | `--show-path` 叠加当前全局路线，`--speed N` 每 N 个控制步渲染一次。两者均自动打开窗口，不改变仿真步长，实际播放倍速受机器性能影响 |

完整选项见 `python run.py --help`。对照实验使用固定地图集，`--seed` 仅用于单次演示。若需要比较两种算法在各自默认阈值下的表现，请省略 `--wait-seconds`。

[P3 动态堵门与在线重规划](results/p3_20261217/README.md)使用 `rrt_online`。短暂停靠时减速等待，持续堵门或跟踪停滞时从当前位置重算路线。新增的 `doors` 测试集独立于原有 `dynamic` 测试集。

```powershell
python run.py demo --scene door_detour --method rrt_online --seed 9100 --algorithm-seed 17 --show
python run.py compare --suite doors --methods rrt_guarded rrt_online --algorithm-seed 17 --output results/runs/doors_check
```

[P2 连续窄门与预测避障](results/p2_20261217/README.md)记录 270 个闭环回合和 600 次规划。静态连续窄门可选 `rrt_guided`，动态场景可选 `rrt_guarded`。两种方法分别验证全局搜索与局部避障，保留 P1 方法做对照。

[P1 算法设计、对照结果、图表和复现命令](results/p1_20261217/README.md)。主实验包含 4,200 次采样规划和 570 个闭环回合，另有 60 个双门追加回合。原版 `rrt_connect` 保持可用。

| 命令行方法 | 适用场景 |
|---|---|
| `rrt_cached` | 自适应决策，复用仍有效的绕行路线 |
| `rrt_cost` | 估计动态占道时间，比较等待和可行绕行路线的成本 |
| `rrt_online` | 动态堵门等待、停滞检测、在线 RRT-Connect 重规划与预测 DWA |
| `rrt_guided` | 检查窄门入口可见性，记住已穿过的门，复用出口连接双向树 |
| `rrt_guarded` | 在预测 DWA 中随时间增加动态净距余量 |
| `rrt_adaptive` | 配对窄门引导、失败反馈和自适应 Pure Pursuit 限速 |
| `rrt_dwa` | RRT 路线引导基础 DWA，默认忽略移动障碍物 |
| `rrt_predictive` | 同样的 RRT 路线与 DWA，增加匀速预测和侧向避让 |

```powershell
.\.venv\Scripts\python.exe run.py demo --scene narrow --method rrt_guided --seed 8000 --algorithm-seed 31
.\.venv\Scripts\python.exe run.py demo --scene head_on --method rrt_guarded --seed 3002 --algorithm-seed 17
.\.venv\Scripts\python.exe run.py compare --suite dynamic --methods rrt_predictive rrt_guarded --output results/runs/rrt_dynamic02
```

## 协作开发

每种算法在 `navlab/methods/<名称>/` 内维护，`__init__.py` 是接入入口。地图与运动规则在 `navlab/environment/`，统一运行、验证和报告在 `navlab/evaluation/`。详见[接入步骤与动态测试](CONTRIBUTING.md)。

```powershell
.\.venv\Scripts\python.exe run.py demo --scene crossing --method dwa --seed 3002
.\.venv\Scripts\python.exe run.py compare --suite dynamic --methods dwa astar_dwa --output results/runs/dynamic01
```

动态测试含横穿、迎面、追赶各 5 个实例。基础控制器保留静态决策逻辑，动态场景预期会出现碰撞。RRT 分支可用 `rrt_predictive` 试验预测避障。静态结果和原报告仍使用原来的地图与算法。

## 先看什么

- `output/report.html`：说人话的完整报告，图片内嵌，可直接用浏览器打开。
- `output/report.pdf`：排版后的报告。
- `output/u_shape_comparison.gif`：两种方法在同一 U 形障碍里的轨迹回放，统一仿真时钟、3 倍速；30 至 120 秒的静止段明确标注并省略。
- `results/episodes.csv`：100 次正式实验的逐次数据。
- `results/summary.json`：按场景汇总和双方成功实例的配对比较。
- `results/verification.json`：独立检查结果。

报告是环境搭建和实验记录，含 AI 辅助内容。成员贡献需按实际工作填写，小组理解与复核后再组织最终提交材料。

## 当前电脑直接运行

在 PowerShell 中：

```powershell
Set-Location 'D:\project_ea'
.\.venv\Scripts\python.exe run.py demo --scene u_shape --method astar_dwa
.\.venv\Scripts\python.exe run.py demo --scene u_shape --method dwa
.\.venv\Scripts\python.exe run.py verify
```

默认无窗口运行，演示轨迹另存于 `results/demo`，不会修改正式评测 CSV。观看现有动画请打开 `output/u_shape_comparison.gif`。

如果希望打开实时 IR-SIM 窗口：

```powershell
.\.venv\Scripts\python.exe run.py demo --scene random --seed 1000 --method astar_dwa --show
```

实时演示使用 Matplotlib 的交互窗口，当前后端为 Agg 时尝试切换至 TkAgg。最后一帧停留 1 秒后自动关闭并输出结果。去掉 `--show` 可无窗口运行。

## 在新电脑安装

建议使用官方 Windows CPython 3.13；本机使用 `D:\Anaconda\python.exe` 创建独立 `.venv`，不是 PATH 中排在最前的 MSYS Python。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py demo
```

`requirements-lock.txt` 固定全部实际安装版本。最低功能依赖列在 `requirements.txt`。无需 GPU 或模型 API。

## 重新评测与生成报告

```powershell
.\.venv\Scripts\python.exe run.py pilot
```

预实验仅用种子 11、12、13，输出 `results/pilot`。正式测试用种子 1000 至 1009。

`evaluate` 为防止覆盖现有结果，发现 `results/episodes.csv` 会直接报错。重新全量运行时先归档现有产物，例如：

```powershell
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
New-Item -ItemType Directory -Path "archive\$runStamp" -Force
Move-Item -LiteralPath '.\results' -Destination "archive\$runStamp\results"
Move-Item -LiteralPath '.\output' -Destination "archive\$runStamp\output"
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py report
```

此操作只移动工作区内明确指定的结果目录。源码和场景保留。已跑完时，直接执行 `report` 即可重新生成图表、PDF、HTML 与 GIF；不会重跑控制器。

## 方法和约束

共同输入为机器人真实位姿、最终目标、完整静态障碍几何，均属于题目 A 允许的输入。输出 `[v, omega]`，单位为米/秒、弧度/秒。

场地 20 × 20 米；机器人半径 0.2 米；控制周期 0.1 秒；`0 <= v <= 1`，`abs(omega) <= 1.5`；加速度限制为 1.5 米/秒²和 3 弧度/秒²。小于 0.3 米且未碰撞为成功；碰撞或到 120 秒结束。停滞不会提前截断，运行至同一时间上限再标记 `timeout_stalled`。

DWA 在当前速度和加速度许可的动态窗口内采样，预测未来 2 秒的轨迹。先排除不安全及不满足保守制动净距的轨迹，再按目标距离、朝向、障碍净距、速度和转向代价选取动作。无安全候选时执行动态窗口内的最大制动。A* 引导版本复用完全相同的局部控制器，只将当前追踪目标替换为全局路线上的可见中间目标。

安全候选的代价为 `2.5*d_goal + 0.6*abs(heading_error) + obstacle_weight/(clearance+0.15) + 0.35*(1-v) + 0.05*abs(omega)`。其中 `d_goal` 是两秒预测终点到当前追踪目标的距离，`clearance` 是预测轨迹各采样点的最小机器人边缘净距。权重和所有其他参数在 `Parameters` 中明列。

A* 为 0.2 米栅格、八邻域、禁止斜穿障碍角点。占据栅格考虑机器人半径、额外 0.1 米净距及半格对角线；生成后的折线路径另做连续净距检查。生成所有场景时会检查可达性，但只有引导版将该路线作为控制输入。

每步决策有统一 1000 毫秒硬上限，初始化规划有统一 5000 毫秒上限。该预算并不是 10 Hz 硬实时保证；实测决策耗时见数据。计时剔除渲染，A* 一次规划耗时单列。

## 实验文件

| 文件 | 含义 |
| --- | --- |
| `scenes/*.yaml` | 直接交给 IR-SIM 的场景 |
| `scenes/*.json` | 场景几何、起终点、种子 |
| `results/test_manifest.json` | 正式测试的 30 张地图和可行路径长度 |
| `results/frozen_parameters.json` | 正式评测开始前固定的参数 |
| `results/environment.json` | Python/平台版本、CPU、源码哈希、预算和种子 |
| `results/episodes.csv` | 逐次运行结果和完整参数 |
| `results/traces/*.npz` | 每一步位姿、指令、实际速度、决策耗时和全局路线 |
| `results/pilot/` | 单独的预实验记录，不混入正式结果 |

NPZ 可以用 `numpy.load` 读取，`states` 为 `[x,y,theta]`，包含初始状态；`actions` 和 `applied` 为 `[v,omega]`。`decision_ms` 与每步决策对应。所有坐标和长度以米计、角度以弧度计。

成功样本的长度和完成时间单独统计，并同时报告成功次数。决策耗时包含所有结果。跨地图汇总使用样本标准差；确定性控制器在同一输入下不重复刷成功率。计时仅作为本机参考，未做重复计时实验。

## 代码位置

- `navlab/environment/worlds.py`：三类地图、净距、A*、IR-SIM 场景配置。
- `navlab/methods/dwa/planner.py`：自写 DWA、动态窗口、轨迹评价、路线引导。
- `navlab/evaluation/runner.py`：统一运行、终止判定、计时、CSV 和轨迹记录。
- `navlab/evaluation/verification.py`：独立几何和仿真接口检查、完整结果核对。
- `navlab/evaluation/reporting.py`：从原始结果生成图表、动画和报告。
- `SOURCES.md`：开源来源、版本、复用文件和 AI 辅助范围。

目前只覆盖静态矩形地图、准确位姿和已知地图；单个窄门也不能代表所有狭窄环境。尚需成员贡献说明、课堂展示和带讲解的最终演示视频。

## 第三种方法：RRT-Connect + Pure Pursuit

算法通过 [独立模块](navlab/methods/rrt_connect/__init__.py) 接入。可运行 `python run.py compare --methods dwa rrt_connect --algorithm-seed 0 --output results/runs/dwa_rrt_01` 在同样的 30 张地图上做一次对比。APF 由对应同学独立接入，当前分支不含 APF 实现。

仓库保留下面两个 `_v2` 正式实验的源码快照、逐次 CSV、轨迹和复核脚本。早期中断记录、试跑和首轮优化目录仅在原开发机归档。下列历史结果与源码快照对应，重构后复跑请使用新目录。

任务计划中列出的课程两种方法是 APF 与 DWA。新增方法使用双向随机树搜索全局路径，再用几何路径跟踪器输出差速指令，不依赖 APF、DWA 或 A*。其中 RRT-Connect 是路径规划器；Pure Pursuit 将几何路径变成随时间执行的运动。它不是直接求解完整动力学轨迹的优化器。

### 直接运行

```powershell
# 无窗口单场景演示；--seed 是地图种子，--algorithm-seed 是采样规划种子
.\.venv\Scripts\python.exe run.py demo --scene u_shape --seed 1000 --method rrt_connect --algorithm-seed 0

# 复核优化后的 90 份轨迹、参数和源码快照
.\.venv\Scripts\python.exe run.py verify-third --output results/rrt_connect_20261212_v2

# 单元及集成测试，包含无路可达、重复性、制动、转向和跟踪回归
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 新跑一批 30 张地图 × 3 个规划种子；自动新建带时间戳的目录
.\.venv\Scripts\python.exe run.py evaluate-third --repetitions 3
```

也可用 `--output results/my_rrt_run` 指定新的评测目录；已有目录会直接拒绝，保留旧实验。在 `demo` 命令末尾添加 `--show` 即可打开实时窗口。新增实现使用现有依赖。

### 算法与约束

1. 圆形机器人的半径是 `0.2 m`，规划要求机器人边缘净距大于 `0.22 m`。直接计算整条线段与矩形、场地边界的最小距离关系，覆盖矩形圆角附近的擦碰。能直达时直接返回起终点。
2. 从起点、终点交替扩展两棵树，最大步长 `0.7 m`。节点按连续数组存放，按距离平方找最近节点。另一棵树朝固定目标连续生长时，只在第一步搜索最近节点。
3. 若起终点允许，先用最多 10% 的迭代预算多留一个控制周期的行驶距离，默认 `0.08 m`。若仍未连通，就保留已有树，按 `0.22 m` 的规划净距继续搜索。在两矩形形成的窄缝中，若两侧余量不足 `0.08 m`，就在中线上取入口、中央和出口作候选点。有候选点时，非目标采样中有 `15%` 的概率选择这类点，`passage_bias=0` 可关闭。总预算仍为 5000 次外层迭代。
4. 连接后先跳过中间可省略的路点，再正反各走一遍，在转角两侧寻找更短的连接。每条新捷径都要通过额外净距检查，窄处可沿用原树边。该方法不保证全局最短。
5. 在前方两倍前瞻距离内投影到折线，沿弧长向前 `0.5 m` 取目标。视线受阻时以 `0.05 m` 为步长缩短前瞻。以 `kappa = 2*sin(alpha)/distance` 和 `omega = v*kappa` 跟踪，随目标距离和航向误差减速，大角度误差时先转向。
6. 每次执行前检查本步及后续制动至停下的全部平移线段，要求边缘净距大于 `0.04 m`。原地转动不改变圆盘占用范围。若无可见目标或制动预测不安全，就按加速度限制制动并计数。

巡航速度仍为 `0.8 m/s`，`0 <= v <= 1 m/s`，`|omega| <= 1.5 rad/s`，加速度上限 `1.5 m/s²` 和 `3 rad/s²`，`dt=0.1 s`。距目标小于 `0.3 m` 且无碰撞为成功，120 秒超时。初始化和单步预算分别为 5000 ms 和 1000 ms，超预算后终止。预算检查不能保证硬实时。

实现见 `navlab/methods/rrt_connect/planner.py`、`navlab/methods/rrt_connect/tracker.py` 和 `navlab/environment/swept_disc.py`。仿真接入和轨迹复核分别在 `navlab/evaluation/runner.py`、`navlab/evaluation/third_experiment.py`。测试见 `tests/test_rrt_connect.py` 和 `tests/test_swept_disc.py`。

### 优化前后对照（2026-12-12）

用 `results/rrt_connect_20261202_v2/source/` 的源码重跑原版，再用当前版本重跑同一组 30 张地图。每张图的规划种子均为 0、1、2。两版均为 90/90 到达、0 碰撞。下表按实际行驶轨迹计算，箭头左侧是原版，右侧是优化版。

| 场景 | 平均行驶距离（m） | 平均仿真完成时间（s） | 整组最小边缘净距（m） |
| --- | ---: | ---: | ---: |
| 随机障碍 | 24.500 → 24.067 | 31.52 → 30.60 | 0.212 → 0.278 |
| U 形障碍 | 20.435 → 18.720 | 28.92 → 25.98 | 0.250 → 0.276 |
| 狭窄通道 | 15.722 → 15.707 | 20.00 → 19.90 | 0.278 → 0.278 |
| 全部 | 20.219 → 19.498 | 26.81 → 25.49 | 0.212 → 0.276 |

90 对结果中，85 次更快，2 次持平，3 次更慢，最多多用 1.0 秒。U 形的 30 次都更快。狭窄通道都能直达，0.1 秒的差别仅为一个控制周期。整组最小净距提高，但逐次比较时，有 45 条轨迹的最小净距低于原版。

首轮优化的记录保留在 `results/rrt_connect_20261212/`。当时两处急弯使整组最小净距降到 0.177 m，随后加入优先搜索宽裕路线的步骤。上表是改进后的回归结果，完整记录在 `results/rrt_connect_20261212_v2/`，其中 `before_episodes.csv` 和 `episodes.csv` 可以按 `trace_id` 配对。19 项测试均通过，包含两种方向的偏置窄门和 900 组独立几何对照。

**新地图复核。** 冻结最终版本后，另取三类场景各 10 张新地图，地图种子 `2000..2009`，规划种子固定为 `3`，逐图交替两版的运行顺序。两版各 30/30 到达、0 碰撞。优化版 27 次更快、1 次持平、2 次更慢，最大用时增幅为 2.5 秒。共 60 份轨迹均通过独立几何、运动学、动作约束和指标复核。

| 新地图上的指标 | 原版 | 优化版 |
| --- | ---: | ---: |
| 平均行驶距离 | 19.703 m | 19.236 m |
| 平均仿真完成时间 | 26.03 s | 25.13 s |
| 整组最小边缘净距 | 0.230 m | 0.261 m |
| 平均初始化耗时 | 50.277 ms | 5.422 ms |
| 单步决策耗时（各次均值的平均） | 0.691 ms | 0.070 ms |

计算耗时受本机负载影响，表中使用交替运行的数据。结果与复核脚本位于 `results/rrt_connect_20261212_v2/holdout/` 和 `results/rrt_connect_20261212_v2/paired_check.py`。在项目根目录用两份源码快照重跑时，请使用新目录。

```powershell
.\.venv\Scripts\python.exe -B -m results.rrt_connect_20261212_v2.paired_check tmp/rrt_pair_repeat
```

### 原版本机验证结果（2026-12-02）

场景为三类各 10 张，地图种子 `1000..1009`；每张使用规划种子 `0,1,2`。全部结果位于 `results/rrt_connect_20261202_v2/`。

| 场景 | 到达 / 运行次数 | 碰撞 | 平均路径长度 | 平均完成时间 | 最小机器人边缘净空 |
| --- | --- | --- | --- | --- | --- |
| 随机障碍 | 30/30 | 0 | 24.500 m | 31.52 s | 0.212 m |
| U 形障碍 | 30/30 | 0 | 20.435 m | 28.92 s | 0.250 m |
| 狭窄通道 | 30/30 | 0 | 15.722 m | 20.00 s | 0.278 m |

按每次运行的决策均值再取平均约 `0.338 ms`，最大单步 `4.329 ms`；平均初始化约 `23.976 ms`，最大 `133.580 ms`。计时仅代表本次本机执行。样本标准差、逐地图成功次数见 `summary.json`。

- `episodes.csv`：90 次逐次结果与参数，失败字段保留。
- `traces/*.npz`：每步位姿、请求指令、实际执行指令、决策耗时及全局路径；每次运行对应一份。
- `manifest.json`、`scenes.json`、`source/`：运行命令、参数、依赖版本、场景快照、源码快照及 SHA256。
- `verification.json`：独立 Shapely 连续折线碰撞校验、动作约束、运动学、终止及指标一致性检查，90 次全部通过。
- `trajectories.png`：三类场景各取地图种子 1000、规划种子 0，叠加规划路径与实际轨迹。

12 项单元及集成测试全部通过。旧实验的 `run.py verify` 也通过：200 个独立几何检查、30 张地图可行性、IR-SIM 接口与碰撞检查、原 100 份轨迹/CSV 一致性。

### 适用范围与实验记录

这是已知完整静态矩形地图、准确位姿、圆形差速机器人的实现。没有动态障碍预测、在线重规划或全局最优性保证；路径存在不保证有限次随机搜索和跟踪必然成功。几何规划后的运动学可执行性通过本次实际仿真检查，不能直接推广到汽车等无法原地旋转的模型。

本次先在开发地图种子 11/12/13 上运行，随后批量测试发现“直接追踪远路点导致转弯偏离、制动停滞”。初版运行因 Windows 文件替换权限错误中断，已保存的 21 份轨迹及 CSV/临时 CSV 原样保留在 `results/rrt_connect_20261202/`；其状态说明见该目录的 `run_status.json`。修复跟踪方式并增加回归测试、文件短暂占用重试后，新建 `v2` 目录重跑全部 90 次。

因此这批地图已用于定位修复问题，v2 属于修复后的回归验证，不是从未见过的独立测试集。90 次也不等于 90 张地图；狭窄场景均可直连，不消耗采样随机数，三个规划种子的重复结果不能当作三份独立证据。本轮未重跑 APF/DWA 对照，不据此声称优于课程两种算法。原报告仍描述旧 DWA 实验，不自动混入本次结果。
