# 选题 A：移动机器人避障导航

这是按课程选题 A 做的可运行起步工程。使用 **IR-SIM 2.12.1** 驱动差速机器人，比较自行实现的基础 DWA 与 A* 路线引导 DWA。

仓库随附此次重写前的 100 次正式运行记录，覆盖三类场景各 10 个实例、两种方法，以及同一组 10 个狭窄通道实例上的三档避障权重实验。中档结果复用主实验。各次运行的参数、失败和超时均保存在结果中。

## DWA 路径偏离与预测时域实验

先看[实验报告](results/dwa_sensitivity/report.md)、[绕圈案例](results/dwa_sensitivity/case_1009.png)和[时域曲线](results/dwa_sensitivity/horizon.png)。在项目根目录运行以下命令。

```powershell
python run.py demo --scene random --seed 1009 --method astar_dwa --path-weight 0.05 --path-cost mean --show
python run.py demo --scene u_shape --seed 3000 --method dwa --horizon 5
python run.py sensitivity-report
python run.py sensitivity --output results/dwa_repeat
```

- `--path-cost end|mean|max` 指定预测终点、全程均值或全程最大偏离，需配合正权重和 A* 引导。默认仍为终点形式、零权重。演示时可用 `--horizon` 设置 0.1 s 的正整数倍，默认 3 s。演示结果写入 `results/demo/`。
- `sensitivity-report` 从已有轨迹重新验证并生成统计表、图和报告，包括固定状态的候选回放。使用普通 Python 运行，勿用关闭断言的 `-O`。
- `sensitivity` 启动或续跑仿真，然后生成报告。默认目录为 `results/dwa_sensitivity/`。续跑时比对版本、源文件哈希、参数与地图，若要独立复现实验可像上面一样指定新目录。各报告命令也接受 `--output` 指向相应数据目录。

共 284 次 IR-SIM 运行。路径代价组 80 次（种子 2000–2009），预测时域组 200 次（种子 3000–3009，含 50 次 A* 引导的 U 形对照），另有 4 次复现旧地图 1009。时域组的 A* 仅路点引导不加偏离项。两组分别控制变量，不能据此推出某种代价与某个时域的最佳组合。

实验调度见 `navlab/sensitivity.py`，数据复核和配对统计见 `sensitivity_analysis.py`，首次动作分歧回放见 `sensitivity_case.py`，作图和报告见 `sensitivity_plots.py` 与 `sensitivity_report.py`。新 NPZ 中 `candidate_counts` 每行依次为采样总数、通过恒速预测检查的数量、再通过制动检查的数量。逐次诊断见 [metrics.csv](results/dwa_sensitivity/metrics.csv)，配对结果见 [paired.csv](results/dwa_sensitivity/paired.csv)。若双方并未同时成功，保留到达差异，留空时间和距离等差值。

## 上一轮 DWA 对照实验

`dwa-report` 核查和汇总原来的 90 次实验。原目录保留旧版代码哈希，当前代码重新仿真请指定独立目录。

```powershell
python run.py demo --scene u_shape --seed 1000 --method astar_dwa --path-weight 0.05
python run.py dwa-study --output results/dwa_study_repeat
python run.py dwa-report
```

共 90 次运行。基础 DWA 在三类地图各跑 10 次。U 形障碍上用相同 A* 路线对照偏离权重 0、0.05、0.15 和 0.4，随机障碍上对照 0 和 0.05。各方法使用同一组地图和运动限制。0.05 依据种子 11、12、13 上的预实验选定。基础版对应 `--method dwa`，仅路点引导对应 `--method astar_dwa`，默认偏离权重为 0。

查看[本轮实验报告](results/dwa_study/report.md)、[逐次指标](results/dwa_study/episodes.csv)和[逐图配对差值](results/dwa_study/summary.json)。`manifest.json` 记录版本、地图、参数和运行顺序。该目录的 `traces/` 内含逐步状态、动作和路线。

## 原有评测产物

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
$env:MPLBACKEND = 'TkAgg'
.\.venv\Scripts\python.exe run.py demo --scene random --seed 1000 --method astar_dwa --show
Remove-Item Env:\MPLBACKEND
```

实时窗口需要 Python 带有 Tk。已完成的批量实验和动画生成使用 Agg，不依赖桌面窗口。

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

DWA 在动态窗口内采样可达速度，用与仿真器一致的前向欧拉法预测未来 3 秒的轨迹。先检查恒速预测各点净距，再对每个候选执行一步，模拟线速度和角速度按各自加速度上限减至零的过程。对于长度为 L 的制动线段，端点净距为 d₀、d₁，沿段净距至少为 (d₀ + d₁ − L)/2。每段下界都要超过 0.07 m。无安全候选时执行动态窗口内的最大制动。

A* 引导版追踪路线上的可见中间目标。偏离权重 λ 大于零时，从三项得分中扣除 λ 乘以预测轨迹的偏离代价。代价可取末点偏离、各点偏离的均值或最大值。每个点的偏离为到前方局部折线的最短距离。局部范围沿路径从当前进度延伸至最大预测行程加前视距离所在的线段。计算点到线段的投影时将投影参数限制在 [0, 1]。

安全候选按 `heading_weight*H + obstacle_weight*D + speed_weight*S` 取最高分。`H` 对预测各步的航向误差取平均后映射到 `[0, 1]`，预测轨迹进入目标半径时记满分。`D` 在最小净距达到 0.5 米时饱和，`S` 为候选线速度与本轮最快安全线速度之比。权重和预测参数见 `Parameters`。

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

- `navlab/worlds.py`：三类地图、净距、A*、IR-SIM 场景配置。
- `navlab/planners.py`：自写 DWA、动态窗口、轨迹评价、路线引导。
- `navlab/runner.py`：统一运行、终止判定、计时、CSV 和轨迹记录。
- `navlab/verification.py`：独立几何和仿真接口检查、完整结果核对。
- `navlab/reporting.py`：从原始结果生成图表、动画和报告。
- `SOURCES.md`：开源来源、版本、复用文件和 AI 辅助范围。

目前只覆盖静态矩形地图、准确位姿和已知地图；单个窄门也不能代表所有狭窄环境。尚需成员贡献说明、课堂展示和带讲解的最终演示视频。
