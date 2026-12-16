# 四人协作与算法接入

先合并公共接口，再分别合并算法。已有开发分支的同学先提交手上的修改，再合入公共接口或更新后的 `origin/main`。无需重建项目或强推。每个任务开一个分支，提交前用 `git status` 核对文件，按文件名暂存，发起 PR 时附一条复现命令和测试结果。

| 负责内容 | 建议修改范围 |
| --- | --- |
| DWA | `navlab/planners.py` 和 `navlab/methods/dwa.py`。A* 引导版复用同一控制器。 |
| APF | 新建 `navlab/methods/apf.py` 和 `tests/test_apf.py`，复杂实现可放 `navlab/apf.py`。 |
| RRT-Connect | 在拓展分支维护 `navlab/methods/rrt_connect.py`、规划跟踪实现和独立实验。 |
| 另一项拓展 | 新算法用独立的 `navlab/methods/<名称>.py`。若改进已有控制器，复用原实现，新增独立模块和回归测试。 |

场景和几何在 `worlds.py`，仿真、终止和计时在 `runner.py`。如果拓展需要动态障碍或新的观测，先与受影响的同学商量观测格式和碰撞判定，再单独提交公共改动。当前对比只支持静态场景。

## 怎样接入一个算法

每个公开的 `navlab/methods/*.py` 文件对应一个命令行方法名。文件名使用小写字母、数字和下划线，以字母开头。辅助文件用下划线开头。程序按需导入选中的方法，无需改 `run.py` 或 `runner.py`。

以 APF 为例，假设同学在 `navlab/apf.py` 实现了控制器和参数类，`navlab/methods/apf.py` 只需要以下内容。示例不包含 APF 算法。

```python
from ..apf import APF, Parameters


def build(scene, parameters, seed):
    return APF(scene, parameters), None
```

- `Parameters()` 提供默认参数，`.dict()` 返回可写入 JSON 的字典。每回合新建控制器，随机算法使用传入的 `seed`，默认等于地图种子。
- `build` 返回控制器和全局路径。无路径引导时返回 `None`，有路径时提供形状为 `(N, 2)` 的坐标数组。规划预算耗尽可抛出 `navlab.methods.PlanningFailure`，运行器会保存失败记录。
- `scene.goal[:2]` 为目标坐标，`scene.rectangles` 的每个矩形用中心坐标、宽、高表示。场景只读。控制器每步调用 `decide(state, previous)`，输入为位姿 `[x, y, theta]` 和上一步实际速度 `[v, omega]`，返回两个有限数值 `[v, omega]`。可选计数器 `no_safe_steps` 默认为 0。
- 使用米、秒、弧度。每步 0.1 秒，线速度范围为 0 到 1，角速度绝对值不超过 1.5。相邻指令相对上一实际速度的变化量分别不超过 0.15、0.3。控制器自行满足限制。

## 怎样跑同一批地图

在项目根目录运行。第二条命令会写入新目录，重复运行请换目录名。APF 接入后可把 `astar_dwa` 换成 `apf`。

```powershell
.\.venv\Scripts\python.exe run.py demo --method dwa --scene narrow --seed 1000
.\.venv\Scripts\python.exe run.py compare --methods dwa astar_dwa --output results/runs/check01
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run.py verify
```

`compare` 按默认参数运行三类场景、每类种子 1000 至 1009，轮换算法顺序，保留失败。可用 `--algorithm-seed` 固定规划随机种子。每次对比生成 `episodes.csv`、`traces/*.npz` 和 `traces/scenes/`。按 `scene` 和 `seed` 配对，重复采样时另记算法种子。临时结果放在 Git 忽略的 `results/runs/`，正式数据另行归档。

`pilot`、`evaluate`、`report`、`verify` 保留原 DWA 与 A* 引导 DWA 的实验口径。日常联调用 `demo` 和 `compare`，避免改动共享结果、场景和依赖锁。给新算法补充独立测试，至少覆盖一次正常行驶和一种失败情况。
