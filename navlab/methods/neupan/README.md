# NeuPAN 静态避障复现

先按[归档与安装说明](../../../results/point_cloud/README.md)准备 NeuPAN 源码、补丁与 Python 3.12 依赖。IR-SIM 使用半径 0.2 米的圆，NeuPAN 使用该圆的外包正十六边形。插件默认加载本目录的 [DUNE 权重](model/circle_r020_16gon.pth)，见[训练记录](model/training_summary.json)。各轮评测复用同一份权重，NRMP 使用上游优化器。

在小组仓库根目录运行，每次给出新输出目录。

```powershell
$env:PYTHONPATH = (Resolve-Path ../NeuPAN).Path
$env:MPLBACKEND = 'Agg'
$python = './tmp/pc-neupan/Scripts/python.exe'
& $python run.py demo --method neupan --scene narrow --seed 1000 --output results/runs/neupan_narrow
& $python -m navlab.evaluation.neupan_smoke results/runs/neupan_smoke_1000
```

如需重训 DUNE，使用 `& $python -m navlab.methods.neupan.train_circle --output results/runs/retrain`。默认种子 0，8000 个几何样本，1200 轮。新权重和训练记录写在指定目录，默认评测权重保持不变。不同软件、硬件下训练结果可能有浮点差异。

试跑使用 `random`、`u_shape`、`narrow` 各一张地图，地图种子均为 1000，RRT 规划种子为 17。输出包含 `episodes.csv`、轨迹和轨迹对比图。环境、碰撞判定和终止条件使用小组公共运行器。

NeuPAN 按已知静态矩形和场界模拟 360°、240 束、6 米量程的无噪声扫描，以逐束第一次命中位置生成世界系点云。控制器只用扫描及目标生成的直线参考，每次决策计入射线求交和求解时间。DWA 和 RRT-Connect 使用公共地图几何，RRT-Connect 还生成全局路径。这是各方法按当前输入和规划方式运行的系统对照。要分离局部控制机制，需要另做相同局部观测及相同参考路径的实验。

共享运行器的单步硬上限为 1000 毫秒，控制周期为 100 毫秒。输出另记每步耗时的 95 分位数和超过 100 毫秒的步数。每回合记录权重的 SHA-256，仅 NeuPAN 启用单线程 PyTorch CPU 推理。

论文为 [NeuPAN: Direct Point Robot Navigation With End-to-End Model-Based Learning](https://ieeexplore.ieee.org/abstract/document/10938329/)，上游实现见 [NeuPAN 仓库](https://github.com/hanruihua/NeuPAN)。

## 三张共享地图的结果

单机 CPU 串行试跑。9 个回合均无碰撞。路程、通行时间只对成功回合列出。决策耗时包含 NeuPAN 扫描生成，RRT 的一次性全局规划另计。

| 场景 | 方法 | 结果 | 通行时间（秒） | 路程（米） | 最小净距（米） | 平均决策耗时（毫秒） | P95（毫秒） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 随机障碍 | NeuPAN | 到达 | 33.5 | 25.09 | 0.435 | 130.88 | 171.65 |
| 随机障碍 | DWA | 到达 | 27.1 | 23.22 | 0.181 | 1.76 | 2.95 |
| 随机障碍 | RRT-Connect | 到达 | 29.0 | 22.79 | 0.260 | 0.12 | 0.23 |
| U 形 | NeuPAN | 停滞超时 | — | — | 0.453 | 138.80 | 170.52 |
| U 形 | DWA | 停滞超时 | — | — | 0.261 | 0.67 | 1.20 |
| U 形 | RRT-Connect | 到达 | 25.2 | 18.16 | 0.280 | 0.08 | 0.12 |
| 窄门 | NeuPAN | 到达 | 20.8 | 15.79 | 0.495 | 99.33 | 116.51 |
| 窄门 | DWA | 到达 | 18.0 | 15.71 | 0.534 | 0.58 | 1.03 |
| 窄门 | RRT-Connect | 到达 | 19.9 | 15.71 | 0.449 | 0.09 | 0.16 |

- 随机图上，NeuPAN 留出的最小净距最大，同时通行距离和时间也最大。窄门三种方法都能通过，DWA 用时最短、最小净距最大。这张图的门宽约 1.50 米，机器人直径为 0.40 米。
- U 形障碍的封闭端挡在起点与目标之间。NeuPAN 最后 10 秒只移动约 0.000034 米，结束时距目标 5.97 米。它的近障急停没有触发，运行器记录为停滞超时。RRT-Connect 的全局路径引导机器人先向开口走，再从外侧绕行。轨迹支持对当前局部参考的诊断，单张图无法分解 DUNE、优化器和参考路径各自的影响。
- NeuPAN 在随机、U 形、窄门分别有 334/335、1200/1200、122/208 步超过 100 毫秒。DWA 与 RRT-Connect 在本批次均未超过 100 毫秒。这是本机测时，早先单独重复随机图时约 98 毫秒/步，因此应结合尾部耗时和控制周期看待。

在这批固定案例中，NeuPAN 体现出的收益是随机障碍图上更大的最小净距，整体尚无清晰优势。论文主要评估由原始点云到控制的形状感知避障。小组任务目前采用理想几何、圆形车体和静态地图，实验覆盖的是该方法在这种设定下的表现。
