# 四人协作与算法接入

从最新的 `main` 创建任务分支。已有分支先提交本地修改，再执行 `git fetch origin` 和 `git merge origin/main`。合并请求中写明修改范围、复现命令与测试结果。涉及公共接口时，请使用该接口的同学一起复核。

| 负责内容 | 建议修改范围 |
| --- | --- |
| DWA | `navlab/methods/dwa/` 的 `planner.py`、`parameters.py`。A* 引导版在 `astar_dwa/` 复用同一控制器。 |
| APF | `navlab/methods/apf/` 和 `tests/test_apf.py`。 |
| RRT-Connect | `navlab/methods/rrt_connect/` 包含规划、跟踪和参数。 |
| 点云导航 | 静态点云算法见 `navlab/methods/neupan/` 和 `navlab/methods/exact_mppi/`。 |

`navlab/environment/` 管理地图（`worlds.py`）、运动规则（`obstacles.py`）和动态碰撞判定（`collision.py`）。`navlab/evaluation/` 负责仿真、计时和验证。新增算法一般无需修改这两个目录。旧版 `navlab.worlds`、`navlab.planners`、`navlab.runner` 等导入仍可用。

## 怎样接入一个算法

在 `navlab/methods/<算法名>/` 下编写 `planner.py`、`parameters.py`，测试放在 `tests/`。准备好后新增 `__init__.py` 导出 `Parameters` 和 `build`。重启命令行程序就会发现算法，无需修改公共注册表。仍支持旧版单文件算法，避免同一名称同时用于文件和包。只有说明文件的目录及以下划线开头的辅助模块不会注册。

例如 APF 的 `__init__.py` 可以这样写。示例假设同学已在同一目录完成控制器和参数类。

```python
from .parameters import Parameters
from .planner import APF


def build(scene, parameters, seed):
    return APF(scene, parameters), None
```

- `Parameters()` 提供默认参数，`.dict()` 返回可写入 JSON 的字典。每回合新建控制器，随机算法使用传入的 `seed`，默认等于地图种子。
- `build` 返回控制器和全局路径。无路径引导时返回 `None`，有路径时提供形状为 `(N, 2)` 的坐标数组。规划预算耗尽可抛出 `navlab.methods.PlanningFailure`，运行器会保存失败记录。
- `scene.goal[:2]` 为目标坐标，`scene.rectangles` 的每个矩形用中心坐标、宽、高表示。场景只读。运行器每步调用 `decide(state, previous, observation=None)`，输入为位姿 `[x, y, theta]` 和上一步实际速度 `[v, omega]`，返回两个有限数值 `[v, omega]`。可选计数器 `no_safe_steps` 默认为 0。
- 使用米、秒、弧度。每步 0.1 秒，线速度范围为 0 到 1，角速度绝对值不超过 1.5。相邻指令相对上一实际速度的变化量分别不超过 0.15、0.3。控制器自行满足限制。

## 怎样跑同一批地图

安装步骤见 [README](README.md)。在项目根目录运行，批量对比请指定新目录。静态对比可把 `astar_dwa` 换成 `apf`。

```powershell
.\.venv\Scripts\python.exe run.py demo --method dwa --scene narrow --seed 1000
.\.venv\Scripts\python.exe run.py compare --methods dwa astar_dwa --output results/runs/check01
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run.py verify
```

`compare` 按默认参数运行三类场景、每类种子 1000 至 1009，轮换算法顺序，保留失败。可用 `--algorithm-seed` 固定规划随机种子。每次对比生成 `episodes.csv`、`traces/*.npz` 和 `traces/scenes/`。按 `scene` 和 `seed` 配对，重复采样时另记算法种子。临时结果放在 Git 忽略的 `results/runs/`，正式数据另行归档。

新算法至少覆盖一次正常行驶和一种失败情况。日常联调用 `demo` 和 `compare`。完整基线由 `evaluate` 生成，`verify` 单独核查。可通过 `--output` 指定同一份基线目录。

## 动态场景联调

```powershell
.\.venv\Scripts\python.exe run.py demo --method dwa --scene crossing --seed 3002
.\.venv\Scripts\python.exe run.py compare --suite dynamic --methods dwa astar_dwa --output results/runs/dynamic01
```

`demo` 用 `--scene` 选择单张地图。`compare` 默认使用静态测试集，`--suite dynamic` 选择横穿（`crossing`）、迎面（`head_on`）、追赶（`overtaking`）三类场景，每类 5 个固定实例，种子 3000–3004。机器人从 (2, 10) 前往 (18, 10)，每张图有一个半径 0.3 米的圆形障碍物。三类速度分别为 (0, 0.5)、(-0.5, 0)、(0.45, 0) 米/秒。按种子将初始 y 坐标偏移 −0.8、−0.2、0、0.2、0.8 米，运动至下一步将越界时停止。两端偏移用来检查正常错开时是否误报碰撞。

运行器传入 [Observation](navlab/observation.py)。控制器可读取 `observation.time`、`observation.dt` 和 `observation.obstacles`。每个障碍物含 `id`、`position`、`velocity` 和 `radius`。静态地图的障碍物元组为空，静态矩形仍从 `scene.rectangles` 获取。仅使用当前观测做预测，不要在算法中读取场景种子推算未来轨迹。旧版双参数 `decide` 仍可运行。

基础控制器保留静态决策逻辑，动态场景用来检查观测、时间同步和碰撞记录。通过场景不代表已实现动态避障。使用 `rrt_online` 和 `rrt_cached` 对比固定阈值与自适应决策。DWA 新增的 `moving_cost` 默认返回 0。动态碰撞根据双方每步实际位移的相对线段最短距离判断，物理接触与算法安全裕量分开。CSV 额外记录 `min_dynamic_clearance_m`，轨迹 `moving_obstacles` 的维度为 `(步数+1, 障碍物数, 5)`，最后一维依次为 x、y、vx、vy、半径。


## 激光扩展联调

`frontier_mppi/` 提供栅格、探索、观测驱动器与搜索。`lidar_cross/` 组合多种规划和局部方法。两者只接受静态场景。只有传感器模拟器可读取真实矩形，地图与控制共用同一帧点云。修改后运行 `python -m unittest discover -s tests -p test_lidar_cross.py` 和 `python -m unittest discover -s tests -p test_frontier_mppi.py`。需要 EXACT-MPPI 后端。完整的轨迹复核在 `experiment/course-final` 执行 `python course_check.py --deep`。
