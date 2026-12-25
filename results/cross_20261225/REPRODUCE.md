# 点云交叉实验复现

在仓库根目录使用 PowerShell 和 Python 3.12。脚本都接收输出路径。完整批次要求新的子目录，避免混入上次数据。

## 1. 直接查看已经跑过的数据

装好仓库基础依赖即可核对归档和生成回放，无需 JAX、上游仓库、网络或显卡。

```powershell
python -m experiments.verify_cross --replay results/runs/cross-replay.html
python -m experiments.verify_cross --deep --workers 3
```

第一条命令检查 15 个原始归档的 SHA-256、试验组合、统计表、初始引导一致性、课题组回归记录和计时数据，在本地生成单文件 HTML。用新版 Edge 或 Chrome 打开。左、右侧可独立选组合，拖动共用时间轴，勾选“叠加真值”检查墙后情况。推荐看随机 42002、64007 和窄门 42003。第二条命令另做逐步复核，重建每次扫描与地图、检查每段引导、运动学与真值净距，并复算冻结地图的两种求解结果。复算不比较耗时。

## 2. 环境与单图入口

环境沿用[前一版点云实验](../frontier_20261224/REPRODUCE.md)和[EXACT-MPPI 说明](../point_cloud/README.md)。仅跑 DWA 和 APF 可以用基础环境。完整实验需 EXACT-MPPI 上游提交 `fcd3989eecb2f26e113dfe81ec192895301e558e` 和本仓库的圆形车体补丁。已有环境和已打补丁的代码可以跳过第一段。

```powershell
git -c core.autocrlf=false clone --no-checkout https://github.com/caseypen/EXACT-mppi.git ../EXACT-mppi
git -C ../EXACT-mppi -c core.autocrlf=false checkout --detach fcd3989eecb2f26e113dfe81ec192895301e558e
git -C ../EXACT-mppi -c core.autocrlf=false apply (Resolve-Path navlab/methods/exact_mppi/circle.patch).Path
py -3.12 -m venv tmp/pc-exact
./tmp/pc-exact/Scripts/python.exe -m pip install -r navlab/methods/exact_mppi/requirements.txt
```

```powershell
$py = './tmp/pc-exact/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path ../EXACT-mppi/EXACT_MPPI_core).Path
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -m unittest discover -s tests -q
& $py run.py demo --method lidar_cross --route-search astar --local-control dwa --dwa-horizon 1.5 --scene random --seed 42002 --algorithm-seed 17 --output results/runs/one-dwa
& $py run.py demo --method lidar_cross --route-search rrt --local-control mppi --scene u_shape --seed 42000 --algorithm-seed 17 --output results/runs/one-mppi
& $py run.py demo --method lidar_cross --route-search rrt --local-control apf --apf-profile slow --scene narrow --seed 42003 --algorithm-seed 17 --output results/runs/one-apf
```

记录环境为 Windows、Python 3.12.16、IR-SIM 2.12.1、NumPy 2.5.5、SciPy 1.18.1、Shapely 2.2.0、JAX 0.12.1 CPU。每批的 `design.json` 含版本、源文件摘要、运行条件和完整地图清单。不同硬件或数值库可能改变浮点末位，进而改变闭环轨迹。

## 3. 从三张图到完整对照

以下三行先跑每类首图的四组主对照，共 12 次。

```powershell
& $py -m experiments.lidar_cross results/runs/my-smoke --suite smoke
& $py -m experiments.cross_audit results/runs/my-smoke --previous results/frontier_20261224/raw
& $py -m experiments.cross_replay results/runs/my-smoke.html results/runs/my-smoke
```

完整协议写在 [cross_suite.py](../../experiments/cross_suite.py)。一键按批次运行、重建扫描并核对上一版 RRT＋EXACT-MPPI 的轨迹。可用 `--only course` 仅跑种子 17 的主实验，或在 `--only` 后写多个批次名。已跑完的批次仅需检查时使用 `--audit-only`。统计与出图命令需要相应批次已齐全。

```powershell
$src = 'results/runs/my-cross'
$dest = 'results/runs/my-report'
& $py -m experiments.cross_suite $src --previous results/frontier_20261224/raw
& $py -m experiments.cross_report $dest --source $src --archive
& $py -m experiments.cross_snapshots "$src/cross_course" "$dest/snapshots.csv"
& $py -m experiments.cross_twins "$dest/twins.csv"
& $py -m experiments.cross_figures $src $dest
& $py -m experiments.cross_latency $src results/runs/my-serial $dest
```

| 批次（目录前缀为 `cross_`） | 地图和方法 | 回合 |
|---|---|---:|
| course、repeat31、repeat73 | 各 30 图 × 4 主组合，算法种子依次为 17、31、73 | 360 |
| forces | 30 图 × 直接 DWA、直接 APF、沿墙、停滞切换、两种全程引导 APF | 180 |
| short、shortrepeat | 30 图 × 两种短窗 DWA，另补 RRT 短窗种子 31、73 | 120 |
| weight、both | 原随机 10 图 × 两种规划器，分别只加路径项、同时改短窗和路径项 | 40 |
| slow | 30 图 × 两种引导的近障减速 APF | 60 |
| holdout、holdshort、holdslow | 10 张额外随机图 × 6 个基础组合和 4 个改进组合 | 100 |
| stress、stressshort、stressslow | 深 U、交错三门、盲巷各 5 图 × 同样 10 个组合 | 150 |
| **合计** | **55 张不同地图，包含确定性复跑** | **1,010** |

每批按地图轮换方法执行顺序。未单独标出的批次使用算法种子 17。原图编号为 42000–42009，额外随机图为 64000–64009，压力图为 65000–65004。额外图在上一轮 RRT＋EXACT-MPPI 工作中已使用，本轮用来检查参数迁移，不应宣传为从未看过的测试集。压力图的生成器会用真值检查场景有解，生成的路径不进入导航。

## 4. 对照组和诊断

已归档的 `reference.csv` 直接来自小组 `experiment/course-final`。若要重新验证这些旧实现，需要本地 Git 对象 `f18e3dc655a9f3bcf7a28392bcd1d01ba80499f8`，缺少时先执行 `git fetch origin experiment/course-final`。本步骤保留组员的全图输入与原算法种子，不和点云批次混计。

```powershell
& $py -m experiments.cross_baseline results/runs/my-known --ids (42000..42009)
Copy-Item -LiteralPath results/runs/my-known/reference.csv,results/runs/my-known/matched.csv -Destination $dest
& $py -m experiments.verify_cross --directory $dest --replay results/runs/my-cross.html
```

- [cross_baseline.py](../../experiments/cross_baseline.py) 从旧提交读 150 条记录，逐条重跑并比较 `states`、`applied` 和 `global_path`。普通离线核验只读取保存的回归结果。
- [cross_snapshots.py](../../experiments/cross_snapshots.py) 取种子 17 的主实验实际发布过的路线，按观测栅格、起点和终点去重。每个查询以种子 17 单独启动求解器，交替先后顺序，计时不含地图融合、候选点排名与仿真。导出的直连标志由基础膨胀网格判定。
- [cross_twins.py](../../experiments/cross_twins.py) 固定输入里程计轨迹，在 `fork_top` 和 `fork_middle` 上观察隐藏出口被看见前的行为。两车的输出未用于推进里程计，不算导航成功回合。
- [cross_latency.py](../../experiments/cross_latency.py) 在其余批次结束后，先预热一次 JAX，再单进程重跑每类首图的 10 个组合，要求状态、实际动作、观测历史和引导发布时间都一致。保留每步耗时，预热开销不计入这项补充测量。主实验的准备和初始规划时间在原始表中另列。

## 5. 读表约定

- `summary.csv` 的 `cohort=course` 合并三种算法种子，含四个主组合和 RRT 短窗对照。`s17` 含原图全部单种子对照。`s31`、`s73` 仅列对应种子。`holdout` 和 `stress` 单列。每个组合有合计行和分场景行，不能把这些行相加。
- `time_s`、`length_m`、`mean_gap_m` 与 `angular_rms` 仅计成功回合。`worst_gap_m`、碰撞和计时包括失败回合。净距取整条轨迹折线到障碍与边界的最小距离再减 0.2 m。角加速度均方根由每步实际角速度差除以 0.1 s 后平方取平均再开方，初始角速度为 0。
- `pairs.csv` 按场景、地图编号、算法种子配对，差值为左减右。连续指标只取两侧都成功的回合，另列只有一侧成功的数量。`maps.csv` 通过状态与执行动作摘要统计每张图有多少条不同轨迹。
- `episodes.csv` 可按 `batch` 和 `trace_id` 在原始 ZIP 中定位 NPZ。包含首次看见/命中栅格的时刻、逐步位姿与控制、引导折线、发布时间、触发原因、建图和搜索耗时。批次里还有参数 JSON 和场景真值。计时统计使用所有控制步合并后的分位数，P95 表示约 95% 的步骤用时不超过该值。
