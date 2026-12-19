# 作业 A 三类地图的配对实验

随机、U 形、窄门各使用种子 1000–1009，RRT-Connect 统一用种子 17。每图只搜索一条 RRT 路径，三个引导控制器逐点共享这条路径。DWA 使用原有局部控制入口。U 形另测两种点云控制器的直线参考，共 140 个回合。终止条件沿用共享评测器。

先按[安装说明](../../../results/point_cloud/README.md)准备两个独立环境及已打补丁的上游源码。

```powershell
$env:PYTHONPATH = "$(Resolve-Path ../NeuPAN);$(Resolve-Path ../EXACT-mppi/EXACT_MPPI_core)"
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$python = './tmp/pc-neupan/Scripts/python.exe'
$extra = 'tmp/pc-exact/Lib/site-packages'
$output = 'results/runs/assignment_static30_paired'
& $python -m navlab.evaluation.point_cloud_benchmark $output --jobs 2 --cpus-per-job 0 --extra-site $extra
& $python -m navlab.evaluation.point_cloud_benchmark $output --retry-budgets --extra-site $extra
& $python -m navlab.evaluation.point_cloud_report $output
```

运行中按地图保存明细。`--resume --jobs 1` 可保留已完成的回合并串行续跑。批量采集若因单步超过 1000 毫秒终止，`--retry-budgets` 在没有其他控制器并行运行时复跑该回合，并保留初跑记录。`serial_latency.csv` 只统计四种方法都在串行条件下完成评测的地图，JAX 初次编译、共享路径搜索和逐步决策分别记录。

直线组的 EXACT-MPPI 在静态、零速、位姿、路径进度和优化器复位状态均不变时复用已求得的失败输出。仿真仍逐步运行至上限。种子 1000 已与上一轮无复用的 1200 步记录核对，位姿、指令和实际速度的数组完全一致。复用步骤不纳入控制器求解耗时汇总。有引导组逐步实际求解。

`summary.csv` 按场景统计成功、碰撞、成功回合的路程与用时，以及全部实际求解的平均耗时、P95 和超 100 毫秒比例。`paired_summary.csv` 比较同一张图上的差异，通行时间、长度和净距差只在双方都到达时计算，同时统计仅一方到达的地图。`u_shape_guidance.csv` 记录每张 U 形图上两种参考路径的结局。

## 主对照结果

EXACT-MPPI 与 Pure Pursuit 在同一 RRT 路径上均完成 30/30，DWA 完成 17/30。与 Pure Pursuit 配对比较，EXACT-MPPI 在 28 张图上更快，1 张持平、1 张更慢。通行时间差中位数为 −1.60 秒，路径长度差中位数为 +0.026 米，最小净距差中位数为 −0.065 米。随机障碍、U 形和窄门的通行时间差中位数分别为 −3.10、−0.85 和 −1.70 秒。

在四种方法都串行运行的 15 张图上，EXACT-MPPI 平均每步耗时 202.14 毫秒，P95 为 234.77 毫秒，有 94.03% 的实际决策超过 100 毫秒。Pure Pursuit 平均为 0.16 毫秒，P95 为 0.23 毫秒。这些数字剔除一次性全局规划和 JAX 预编译，计入各自运行每步所需的点云生成和求解。仿真通行时间用固定 0.1 秒步长计算。

| 场景 | EXACT-MPPI + RRT | NeuPAN + RRT | Pure Pursuit + RRT | DWA |
| --- | ---: | ---: | ---: | ---: |
| 随机障碍 | 10/10 | 10/10 | 10/10 | 7/10 |
| U 形 | 10/10 | 10/10 | 10/10 | 0/10 |
| 窄门 | 10/10 | 10/10 | 10/10 | 10/10 |

140 个最终回合均无碰撞，也没有因计算预算被提前终止的回合。与 NeuPAN 同路径配对时，EXACT-MPPI 在 29/30 张图上更快，通行时间差中位数为 −2.45 秒，路程差中位数为 −0.54 米，最小净距差中位数为 −0.205 米。与 DWA 同时到达的 17 张图上，EXACT-MPPI 仅 3 张更快、2 张持平，通行时间差中位数为 +0.20 秒。

U 形中，两种点云方法用直线参考均为 0/10 到达，全部无碰撞停滞至 120 秒。改用相同的 RRT 引导后，两种方法均为 10/10 到达，Pure Pursuit 也完成 10/10。图上能否脱困随参考路径改变。

## Pure Pursuit 巡航速度复核

主对照采用仓库默认的 0.8 米/秒巡航速度。为检验提速是否取决于这个默认值，保留同一条 RRT 路径和原有制动检查，将 Pure Pursuit 的巡航速度调到作业上限 1.0 米/秒，其他设置保持一致。

```powershell
& $python -m navlab.evaluation.point_cloud_benchmark $output --pursuit-speed-check
```

调整后的 Pure Pursuit 在 30 张图上全部到达、零碰撞、仿真通行时间全部短于 EXACT-MPPI，配对中位数快 2.85 秒。它的最小净距配对中位数还大 0.065 米。补跑数据见 `pursuit_cruise_1ms.csv`。在当前静态圆车场景和 CPU 控制周期内，Pure Pursuit 提供了更合适的通行效率、净距与计算开销组合。
