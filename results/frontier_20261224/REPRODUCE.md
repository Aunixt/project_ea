# 复现点云导航实验

在小组仓库根目录使用 PowerShell 和 Python 3.12。已有课程版 EXACT-MPPI 环境时，只需激活该环境并确认 `PYTHONPATH`、`circle.patch` 与下方一致。全部实验在本地 CPU 完成，无需远程显卡，不需要训练。

## 只查看结果

使用仓库基础环境即可核对 ZIP 的 SHA-256、重算统计表并生成完全离线的回放。需要 NumPy、SciPy、Shapely 和仓库基础依赖。生成的 HTML 自带数据，可在新版 Edge 或 Chrome 中直接打开，选择地图、种子和点云策略。浏览器不会访问服务器。

```powershell
python -m experiments.verify_frontier --replay results/runs/frontier-replay.html
python -m experiments.verify_frontier --deep
```

`--deep` 逐步重建扫描记录、通行判据、整段净距、命令限制和隐藏出口对照。若本地有课程答辩归档提交 `f18e3dc655a9f3bcf7a28392bcd1d01ba80499f8`，还可加 `--match-course` 逐项比对 90 条全图基线。上述命令解压到临时目录，原始归档不变。回放提供 540 组主实验配对和 24 组极窄门配对，每一组都把一个点云策略与对应的全图记录并排显示，同一个全图回合可能被多次使用。

## 配置仿真环境

已有对应代码与补丁时跳过克隆和补丁步骤。完整后端配置沿用[课程点云复现说明](../point_cloud/README.md)。示例中的 `py -3.12` 可换成已安装的 Python 3.12 可执行文件路径。

```powershell
git -c core.autocrlf=false clone --no-checkout https://github.com/caseypen/EXACT-mppi.git ../EXACT-mppi
git -C ../EXACT-mppi -c core.autocrlf=false checkout --detach fcd3989eecb2f26e113dfe81ec192895301e558e
git -C ../EXACT-mppi -c core.autocrlf=false apply (Resolve-Path navlab/methods/exact_mppi/circle.patch).Path
py -3.12 -m venv tmp/pc-exact
$py = './tmp/pc-exact/Scripts/python.exe'
& $py -m pip install -r navlab/methods/exact_mppi/requirements.txt
$env:PYTHONPATH = (Resolve-Path ../EXACT-mppi/EXACT_MPPI_core).Path
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -m unittest discover -s tests -p test_frontier_mppi.py -v
```

## 先跑一张

```powershell
& $py run.py demo --method frontier_mppi --scene random --seed 42001 --algorithm-seed 17 --output results/runs/frontier_demo
& $py -m experiments.lidar_frontier results/runs/frontier_one --suite random --first 42001 --count 1 --seeds 17 --policies known basic wide
& $py -m experiments.frontier_replay results/runs/one.html results/runs/frontier_one --policy all
```

单个 demo 可加 `--show --show-path` 在本机显示在线参考线。IR-SIM 的显示界面会画全场矩形供人查看，规划器没有收到这张图。要看逐步观测过程请用回放。可用 `--cell 0.05` 切换到 5 cm 栅格，或加 `--range-m 2 --policy steady` 试短量程配置。每批实验输出目录必须为新目录。若已有同名记录，请换一个父目录并保留各批次的子目录名称。

## 重跑配对实验

每批默认使用算法种子 17、31、73，地图编号和场景类型写入 `design.json`。每组内轮换方法顺序。脚本依次执行即可，注意为完整实验预留时间。

```powershell
$base = 'results/runs/reproduction'
& $py -m experiments.lidar_frontier "$base/lidar_original" --policies known basic wide
& $py -m experiments.lidar_frontier "$base/lidar_holdout" --suite holdout
& $py -m experiments.lidar_frontier "$base/lidar_u" --suite u_shape --first 42000
& $py -m experiments.lidar_frontier "$base/lidar_narrow" --suite narrow --first 42000
& $py -m experiments.lidar_frontier "$base/lidar_stress" --suite stress
& $py -m experiments.lidar_frontier "$base/lidar_lookahead" --suite detour --first 65000 --count 5 --policies lookahead
& $py -m experiments.lidar_frontier "$base/lidar_blind" --suite detour --first 66000 --count 10 --policies known wide lookahead
& $py -m experiments.lidar_frontier "$base/lidar_forks" --suite forks --policies known wide lookahead
& $py -m experiments.lidar_frontier "$base/lidar_4m" --range-m 4
& $py -m experiments.lidar_frontier "$base/lidar_2m" --range-m 2
& $py -m experiments.lidar_frontier "$base/lidar_steady" --range-m 2 --policies steady
& $py -m experiments.lidar_frontier "$base/lidar_short" --suite random --first 68000 --count 10 --range-m 2 --policies known wide steady
& $py -m experiments.lidar_frontier "$base/lidar_short_walls" --suite random --first 68000 --count 10 --range-m 2 --policies lookahead
```

## 检查和归档

```powershell
$names = 'lidar_original lidar_holdout lidar_u lidar_narrow lidar_stress lidar_lookahead lidar_blind lidar_forks lidar_4m lidar_2m lidar_steady lidar_short'.Split(' ')
$dirs = $names | ForEach-Object { Join-Path $base $_ }
& $py -m experiments.frontier_twins "$base/lidar_forks"
& $py -m experiments.frontier_audit @dirs
# Optional if the course archive commit exists locally
& $py -m experiments.frontier_audit "$base/lidar_original" "$base/lidar_u" "$base/lidar_narrow" --match-course
& $py -m experiments.frontier_report "$base/report" @dirs --archive
& $py -m experiments.frontier_replay "$base/report/replay.html" @dirs --policy all
& $py -m experiments.frontier_figures $base "$base/report"
& $py -m experiments.frontier_latency "$base/timing" @dirs
```

最后一条命令单进程复测原图种子 17 的全图和默认点云两组，以及其他批次中任一步超过 100 ms 的回合。它检查实测轨迹是否逐点一致，计时只供分析。新机器可能触发不同的慢步，也可能因数值库差异生成不完全相同的浮点轨迹。图中案例固定使用当前归档的地图和决策时刻，绘制中文需安装微软雅黑或 Noto Sans CJK SC。不要用新机器的计时覆盖历史数据。

## 额外的极窄门诊断

这组单独保存，使用 0.7、0.8、1.0、1.2 m 的居中门和同一组算法种子。只想验证单帧线段通行判据时，省略 `--drive` 及其路径，即可在基础环境中检查 520 个条件。完整复现命令还会执行 36 个 IR-SIM 回合，保留规划失败和卡住的轨迹。输出文件与主表分开。

```powershell
& $py -m experiments.frontier_gate_probe "$base/report/gate_probe.csv" --drive "$base/extra_doors"
& $py -m experiments.verify_frontier "$base/report" --replay "$base/report/full-replay.html"
```

## 数据来源

- 原始压缩包按批次保存参数、环境版本、源码文件摘要、场景 JSON/YAML、每回合 CSV 和每步 NPZ。检查索引见 [SHA256SUMS](SHA256SUMS)。同一张图有多个点云策略时 `trace_id` 可能相同，唯一键使用 `run + policy + trace_id`。
- [汇总表](summary.csv)中 `success_time_s` 和 `success_length_m` 只统计成功回合，净距按整条轨迹复核。P95 合并组内所有决策后取第 95 百分位。转向指标先在每回合按实测角速度差分求角加速度均方根，再跨回合取平均。正的 `mean_delta_s` 表示比相同地图、算法种子和量程的全图方法慢。单独追加的策略批次使用先前批次的全图基线，汇总表对它们留空差值。
- 代码按阶段提交。`b999895` 固定初版和默认版，`8f6ef21` 加入墙体绕行估计，`50160fa` 加入同起点隐藏出口，`07e44be` 加入航向偏好。部分批次在提交前启动，`design.json` 中的 `revision` 记录当时 HEAD。实际运行内容以同文件的 `sources` 为准。原图、留出随机图、U 形、窄门和首批压力图的相关源码摘要一致。
