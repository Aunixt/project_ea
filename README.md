# 移动机器人避障导航

四组导航算法共用 IR-SIM 差速机器人、地图与评测接口。默认无窗口运行。建议先用 `astar_dwa` 体验静态绕障，再用 `rrt_cached` 观察动态堵门时的等待和绕行。

## 课程实验与报告

[第三小组研究报告（PDF）](output/course_final/项目研究报告.pdf) 共 8 页正文、1 页贡献和来源附录。`d036511` 的 11 种方法、920 个统一评测回合独立保存。两批激光扩展分别收录 870 个探索与全图对照回合、36 个极窄门测试，以及 1,010 个规划器与控制器交叉回合。多批复用地图与部分轨迹，不能直接相加计算到达率。

本分支提供合并后的工程、测试、实验脚本和报告。切换到 `experiment/course-final` 可查看数据、演示视频及两组原始归档，在该分支运行 `python course_check.py` 可从轨迹独立复核结果。

## 快速开始

在仓库根目录打开 PowerShell，使用 Python 3.13。

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py run.py demo --scene u_shape --seed 1000 --method astar_dwa
& $py run.py demo --scene door_detour --seed 9100 --algorithm-seed 17 --method rrt_cached --show-path --speed 4
```

`--show` 打开仿真窗口。`--show-path` 显示全局路线，`--speed 4` 每四步绘制一次。无图形环境时去掉这三个选项。完整参数见 `run.py --help`。

## 算法选择

| 方法 | 用途 |
| --- | --- |
| `dwa`、`astar_dwa` | 共用带制动检查的动态窗口法，默认预测 3 秒。后者增加 A* 引导，可选路径偏离代价 |
| `apf`、`apf_escape`、`apf_virtual` | 经典人工势场法、沿墙脱困、虚拟目标点引导 |
| `rrt_connect`、`rrt_guided` | 双向采样规划与纯追踪，后者增加窄门引导和自适应限速 |
| `rrt_online`、`rrt_cached` | 动态避障与在线重规划，后者比较等待和绕行成本并复用候选路径 |
| `neupan`、`exact_mppi` | 静态点云导航，需按[独立环境说明](POINT_CLOUD.md)安装 |
| `frontier_mppi` | 用当前激光和历史扫描建立栅格，RRT-Connect 寻找探索路线，EXACT-MPPI 控制 |
| `lidar_cross` | 在同一观测接口下交叉选择 A*、RRT 和 DWA、APF、EXACT-MPPI |

只有 `rrt_online` 与 `rrt_cached` 使用移动障碍物的当前位置和速度预测短期冲突，决定避让、等待或重新规划。它们复用 DWA 的采样与制动检查，并额外对移动障碍评分，默认预测 2 秒。

独立 DWA、APF 系列、`rrt_connect` 和 `rrt_guided` 可以在动态场景运行，但决策不考虑移动障碍物。仿真器仍会判定碰撞。NeuPAN 和 EXACT-MPPI 的当前接入版本仅接受静态地图。

## 未知静态地图的激光导航

算法知道边界、位姿与目标，障碍布局由每步扫描获得。以下第一例仅需基础环境，第二例还需 [EXACT-MPPI](POINT_CLOUD.md)。默认不显示窗口，添加 `--show --show-path` 可查看实时引导。请为每次对照指定空目录。

```powershell
& $py run.py demo --method lidar_cross --route-search astar --local-control dwa --dwa-horizon 1.5 --scene random --seed 42002 --algorithm-seed 17 --output results/runs/scan-demo
& $py run.py demo --method frontier_mppi --scene random --seed 42001 --algorithm-seed 17 --output results/runs/frontier-demo
```

参数和控制接口见 [frontier_mppi](navlab/methods/frontier_mppi/README.md) 与 [lidar_cross](navlab/methods/lidar_cross/README.md)。全图 DWA 使用 `--horizon`，激光 DWA 使用 `--dwa-horizon`。在新环境运行所有点云测试前，需要同时准备两套后端并配置导入路径。

## 演示与比较

```powershell
& $py run.py demo --scene random --seed 1009 --method astar_dwa --path-weight 0.05 --path-cost mean --horizon 3
& $py run.py compare --suite static --methods astar_dwa apf_virtual rrt_guided --output results/runs/static01
& $py run.py compare --suite doors --methods rrt_online rrt_cached --algorithm-seed 17 --output results/runs/doors01
```

| 测试集 | 场景 | 地图种子 |
| --- | --- | --- |
| `static`（默认） | 随机障碍 `random`、U 形 `u_shape`、窄门 `narrow` | 每类 1000–1009 |
| `dynamic` | 横穿 `crossing`、迎面 `head_on`、追赶 `overtaking` | 每类 3000–3004 |
| `doors` | 堵门等待、绕行、重开与封闭 | 每类 9100–9104 |

单次演示默认写到 `results/demo/`，同名轨迹会更新。指定 `--output` 可另存到新目录。`results/` 和 `output/` 默认不提交。

## 测试

```powershell
& $py -m unittest discover -s tests -v
& $py run.py verify
```

基础环境可执行 `python run.py verify`。完整单元测试请先在 Python 3.12 下配置 NeuPAN、EXACT-MPPI、Torch 和 JAX。

## 基线与验证

| 命令 | 用途 |
| --- | --- |
| `run.py pilot` | 用地图种子 11、12、13 做 6 次预实验，默认写入 `results/runs/pilot/`。 |
| `run.py evaluate` | 运行 DWA 有无 A* 引导的 60 次静态对照，再对 10 张窄门地图补做两个权重水平，共 100 次。默认写入 `results/runs/baseline/`。 |
| `run.py verify` | 检查几何、地图可行性、差速运动和碰撞。若存在默认基线，另核对其 100 条记录和轨迹。 |

`compare`、`pilot`、`evaluate` 使用新目录，重复运行请用 `--output` 换目录。要复核某次自定义基线，可依次执行下面两条命令。`verify --output` 只接受 `evaluate` 生成的完整基线。

```powershell
& $py run.py evaluate --output results/runs/baseline02
& $py run.py verify --output results/runs/baseline02
```

批量结果包括 `episodes.csv`、`traces/*.npz` 和 `traces/scenes/`。轨迹包含位姿、请求与实际速度、决策耗时和全局路径。各回合按场景、地图种子和算法配对。运行产生的数据默认留在本地，需要共享的正式数据请单独归档。

## 代码与来源

[算法目录](navlab/methods/) · [协作接口](CONTRIBUTING.md) · [来源与许可](SOURCES.md)

历史实验和专项脚本保留在 [DWA](https://github.com/Aunixt/project_ea/tree/DWA)、[APF](https://github.com/Aunixt/project_ea/tree/APF)、[RRT](https://github.com/Aunixt/project_ea/tree/feature/rrt-connect) 和 [点云](https://github.com/Aunixt/project_ea/tree/feature/neupan) 分支。
