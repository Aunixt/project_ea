# EXACT-MPPI 静态导航复现

最新的 [满速候选与多种子对照](SPEED.md) 包含新版配置、原 30 张图和另 30 张新图的验证，以及固定路线仅改变控制器种子的补充测试。

后续测试见 [30 图配对对照](STATIC30.md) 和 [圆形距离、速度约束与 CPU/GPU 消融](OPTIMIZATION.md)。本页的三图数据保留初始配置。

插件调用作者的 EXACT-MPPI `fcd3989`，从官方 Map 3 读取控制器设置。作业 A 使用 IR-SIM 的 0.2 米圆形差速机器人，预测器使用半径 0.2 米圆的外包十六边形，与 NeuPAN 的规划几何一致。控制周期和预测步长均为 0.1 秒。线速度范围为 0–1 米/秒，角速度范围为 ±1.5 弧度/秒，相邻指令相对上一步实际速度的变化分别不超过 0.15 米/秒和 0.3 弧度/秒。

从作者的大车设置调整为 30 步预测、128 条并行采样轨迹、最多 180 个障碍点，并按缩短的路径采样间距调整路径项前视点。速度采样标准差为 0.45 米/秒和 0.8 弧度/秒。只允许前进的车辆启用前向路径朝向代价，目标距离代价从剩余参考路径小于 1 米时开始，终点不要求特定朝向。保留官方的障碍代价权重和避障距离参数。两个点云方法使用同一份 360°、240 束、6 米量程模拟 LiDAR。DWA 和 RRT-Connect 保持原有地图输入。

## 复现入口

先按[安装说明](../../../results/point_cloud/README.md)准备两个独立环境及已打补丁的上游源码。

```powershell
$env:PYTHONPATH = "$(Resolve-Path ../NeuPAN);$(Resolve-Path ../EXACT-mppi/EXACT_MPPI_core)"
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
./tmp/pc-neupan/Scripts/python.exe -c 'import runpy,site; site.addsitedir("tmp/pc-exact/Lib/site-packages"); runpy.run_module("navlab.evaluation.neupan_smoke",run_name="__main__")' results/runs/point_cloud_smoke --exact-mppi
```

主对照固定地图种子 1000 和算法种子 17。NeuPAN 用直线目标参考，EXACT-MPPI 用 RRT-Connect 引导。U 形额外交换两者的参考路径，使两个控制器分别使用同一直线与同一条 RRT-Connect 路径。文件 `u_shape_guidance.csv` 记录四个组合；脚本还验证两个引导组合传入的全局路径坐标与 RRT-Connect 基线完全相同。各控制器仍用自己的路径跟踪和决策方式。

每回合开始前用固定维度的人工数据预编译 JAX 求解器，随后恢复优化器初值和算法种子。预编译时间记为 `backend_setup_ms`，一次性全局规划单列。逐步决策耗时包含点云生成、坐标转换、求解和执行限幅。

## 三张地图的主对照

表中给出到达所需仿真时间。三张地图共 12 个回合，均未发生碰撞。

| 场景 | EXACT-MPPI + RRT | NeuPAN 直线参考 | DWA | RRT-Connect + Pure Pursuit |
| --- | ---: | ---: | ---: | ---: |
| 随机障碍 | 26.3 秒 | 33.5 秒 | 27.1 秒 | 29.0 秒 |
| U 形 | 24.8 秒 | 120 秒停滞 | 120 秒停滞 | 25.2 秒 |
| 窄门 | 18.2 秒 | 20.8 秒 | 18.0 秒 | 19.9 秒 |

EXACT-MPPI 在随机图的路径最短（22.71 米），最小净距也最小（0.158 米）。窄门上 DWA 稍快，最小净距也更大（0.534 米对 0.342 米）。EXACT-MPPI 加引导的三个回合平均每步约 133–134 毫秒，P95 约 147–149 毫秒，三个回合的每一步均超过 100 毫秒控制周期。初次编译另计。因而表里的通行时间体现仿真运动效率，不能直接换算成实机完成时间。

## U 形引导对照

| 控制器 | 直线参考 | 同一条 RRT 引导 | 引导组路程 | 引导组最小净距 |
| --- | --- | --- | ---: | ---: |
| EXACT-MPPI | 120 秒无碰撞停滞 | 24.8 秒到达 | 18.31 米 | 0.265 米 |
| NeuPAN | 120 秒无碰撞停滞 | 25.6 秒到达 | 19.00 米 | 0.443 米 |

EXACT-MPPI 的直线组最终距目标 5.89 米，最后 10 秒未移动。1200 步中有 1102 步求解器未返回有效轨迹，实际车体全程无碰撞。两个控制器只在有引导时到达，说明这张图的脱困依赖给出绕出开口的参考路径。固定引导后，EXACT-MPPI 比 NeuPAN 快 0.8 秒、少走 0.69 米，但最小净距更小，平均每步计算也更久（134.0 对 122.4 毫秒）。同一路径用 RRT-Connect 自带的 Pure Pursuit 跟踪需 25.2 秒，决策平均约 0.09 毫秒。单地图与单规划种子的结果只能说明这次对照中的差异。

[EXACT-MPPI 论文](https://arxiv.org/abs/2605.29663) · [上游代码](https://github.com/caseypen/EXACT-mppi)
