# 作业 A · NeuPAN 与 EXACT-MPPI 静态导航

在仓库根目录使用 Python 3.12。只核验归档时无需上游源码、显卡或第三方库。

```bash
python -m experiments.verify_point_cloud
```

预期通过 31 项 SHA-256 校验，检查 140 和 720 条正式回合记录的轨迹引用，以及三个 ZIP 共 1664 份 NPZ。该总数还包含试跑、重试、调参和消融，不能当作独立测试样本数。

## 如何读结果

- [三类场景各 10 图](../../navlab/methods/exact_mppi/STATIC30.md)使用相同的 RRT-Connect 路径，NeuPAN、初版 EXACT-MPPI 和 Pure Pursuit 均为 30/30，独立 DWA 为 17/30。U 形改用直线参考后两个点云方法均为 0/10。绕出 U 形的关键是全局引导。见[逐回合记录](static30/episodes.csv)和[直线参考对照](static30/u_shape_guidance.csv)。
- [几何、采样与设备消融](../../navlab/methods/exact_mppi/OPTIMIZATION.md)记录外包十六边形改为圆形距离、加入预测速度约束及配对采样的影响。见[设备对比](optimization/device_comparison.csv)和[汇总](optimization/summary.csv)。
- [多种子验证](../../navlab/methods/exact_mppi/SPEED.md)使用原 30 张图 × 5 个种子和新 30 张图 × 3 个种子，每组共享同一条 RRT 路径。共 720/720 到达，无碰撞。见[逐图对照](speed/by_map.csv)、[分组汇总](speed/summary.csv)和[区间估计](speed/intervals.csv)。

| 同路径控制器 | 回合 | 平均通行时间（秒） | 原图 / 新图单步 P95（毫秒） |
|---|---:|---:|---:|
| Pure Pursuit，巡航 1 m/s | 240 | 20.61 | 0.10 / 0.09 |
| EXACT-MPPI 旧配对版 | 240 | 22.03 | 5.22 / 5.20 |
| EXACT-MPPI 提速配对版 | 240 | 20.69 | 6.36 / 6.26 |

提速版相对满速 Pure Pursuit 在 225/240 组的角加速度均方根更低，217/240 组的最小净距更大。原图 U 形平均仍慢 0.362 秒。通行时间按仿真步数计算，单步耗时受设备影响，JAX 预编译和全局规划另计。重视转向平稳性可展示提速版，算力有限时优先选满速 Pure Pursuit。

![按种子比较通行时间、转向和净距](speed/by_seed.png)

## 从归档重算

在已安装小组基础依赖的环境中执行。解压目标必须是新目录。汇总脚本只改动解压副本，保留原始归档。

```bash
python -m experiments.verify_point_cloud --extract results/runs/point_replay
python -m navlab.evaluation.point_cloud_report results/runs/point_replay/assignment_static30_paired
python -m navlab.evaluation.exact_speed_report results/runs/point_replay/exact_speed_multi
python -m navlab.evaluation.exact_speed_plot results/runs/point_replay/exact_speed_multi
```

每个子目录提供可直接查看的 CSV 和图，`traces.zip` 保留完整运行目录。静态组含两批试跑和 `assignment_static30_paired`，后者保留超预算初跑、串行重试及 1 m/s 复核。优化组含 `circle_cpu`、`circle_cruise_cpu` 和 `exact_optimized`。提速组的 `exact_speed_multi` 中，`trial*` 为主结果，`fixed` 固定全局路径，`tune*` 为调参，后二者不计入主表。

## 从源码运行

以下 PowerShell 命令从小组仓库根目录执行。新建同级上游检出，已有同名目录时使用干净副本，避免覆盖原来的工作。每种方法各用一个独立环境，可只执行所需的一段。上游版本与许可见 [SOURCES.md](../../SOURCES.md)。两份补丁各应用一次。

### EXACT-MPPI 提速版

```powershell
git -c core.autocrlf=false clone --no-checkout https://github.com/caseypen/EXACT-mppi.git ../EXACT-mppi
git -C ../EXACT-mppi -c core.autocrlf=false checkout --detach fcd3989eecb2f26e113dfe81ec192895301e558e
git -C ../EXACT-mppi -c core.autocrlf=false apply (Resolve-Path navlab/methods/exact_mppi/circle.patch).Path
py -3.12 -m venv tmp/pc-exact
$exact = './tmp/pc-exact/Scripts/python.exe'
& $exact -m pip install -r navlab/methods/exact_mppi/requirements.txt
$env:PYTHONPATH = (Resolve-Path ../EXACT-mppi/EXACT_MPPI_core).Path
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $exact -m unittest discover -s tests -p test_exact_circle.py -v
& $exact run.py demo --scene u_shape --seed 1000 --algorithm-seed 17 --method exact_mppi --profile paired --footprint circle --time-steps 15 --batch-size 1024 --cruise-fraction 0.75 --paired-margin 0.34 --steering-accel 1.5 --output results/runs/speed_demo
& $exact -m navlab.evaluation.exact_speed results/runs/speed_check --maps 1000 --seeds 17 --configs pp paired 0.75/0.34/1.5/1024
```

最后一条命令运行 3 类场景 × 3 种控制器。完整 720 回合及固定路径对照见 [SPEED.md](../../navlab/methods/exact_mppi/SPEED.md)。省略提速参数会使用早期配置。

### NeuPAN

```powershell
git -c core.autocrlf=false clone --no-checkout https://github.com/hanruihua/NeuPAN.git ../NeuPAN
git -C ../NeuPAN -c core.autocrlf=false checkout --detach d225c3862654ade30ccd19455997f615a689a670
git -C ../NeuPAN -c core.autocrlf=false apply (Resolve-Path navlab/methods/neupan/robot.patch).Path
py -3.12 -m venv tmp/pc-neupan
$neu = './tmp/pc-neupan/Scripts/python.exe'
& $neu -m pip install -r navlab/methods/neupan/requirements.txt
$env:PYTHONPATH = (Resolve-Path ../NeuPAN).Path
$env:MPLBACKEND = 'Agg'
& $neu -m unittest discover -s tests -p test_neupan.py -v
& $neu run.py demo --method neupan --scene narrow --seed 1000 --output results/runs/neupan_narrow
```

仓库已包含 DUNE 权重。[NeuPAN 说明](../../navlab/methods/neupan/README.md)给出三图试跑和可选重训步骤。两个插件仅支持静态地图。场地 20 × 20 米，圆车半径 0.2 米，前进速度 0–1 m/s，角速度上限 1.5 rad/s，周期 0.1 秒，单步速度变化分别不超过 0.15 m/s 和 0.30 rad/s，最长 120 秒。

### 联合对照与测试

NeuPAN 与 JAX 所需的 SciPy 版本不同。保留独立环境，历史联合评测由 NeuPAN 环境启动，使用 `--extra-site` 追加 JAX 依赖，优先加载 NeuPAN 环境内的包。此组合仅用于复现实验，升级依赖后需重新验证。见[三图联合试跑](../../navlab/methods/exact_mppi/README.md)和 [30 图对照](../../navlab/methods/exact_mppi/STATIC30.md)。

```powershell
$env:PYTHONPATH = "$(Resolve-Path ../NeuPAN);$(Resolve-Path ../EXACT-mppi/EXACT_MPPI_core)"
& $neu -c 'import site,unittest; site.addsitedir("tmp/pc-exact/Lib/site-packages"); unittest.main(module=None,argv=["unittest","discover","-s","tests","-v"])'
& $exact run.py verify
```

`run.py verify` 检查公共几何、仿真和既有基础记录。点云归档单独使用本页开头的校验命令。仿真输出写入新的 `results/runs/` 子目录，不覆盖正式结果。
