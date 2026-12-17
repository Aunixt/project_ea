# 移动机器人避障导航

小组共用的 IR-SIM 仿真与评测工程。可运行基础 DWA（`dwa`）、A* 引导 DWA（`astar_dwa`），以及[经典 APF、沿墙脱困和虚拟目标点引导](navlab/methods/apf/README.md)。三种 APF 使用静态矩形地图。

查看 [APF 脱困实验简报](APF_REPORT.md)，了解两种改进在 U 形障碍和随机地图上的表现。

## 安装与首次运行

在仓库根目录打开 PowerShell，使用 Python 3.13。

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py -m unittest discover -s tests -v
& $py run.py verify
& $py run.py demo --scene u_shape --seed 1000 --method astar_dwa
```

其他系统可使用对应虚拟环境的 Python 执行相同命令。`requirements.txt` 列出直接依赖，`requirements-lock.txt` 固定已测试的依赖版本。用 `run.py --help` 查看当前分支可用的算法和场景。

默认无窗口运行，单次轨迹写到 `results/demo/`。若 Python 已安装 Tk，可在 PowerShell 中设置 `$env:MPLBACKEND = 'TkAgg'`，然后在 `demo` 命令末尾加 `--show`。

## 对比算法

```powershell
& $py run.py compare --suite static --methods dwa astar_dwa --output results/runs/static01
& $py run.py compare --suite dynamic --methods dwa astar_dwa --output results/runs/dynamic01
```

| 测试集 | 场景 | 地图种子 |
| --- | --- | --- |
| `static`（默认） | 随机障碍 `random`、U 形 `u_shape`、窄门 `narrow` | 每类 1000–1009 |
| `dynamic` | 横穿 `crossing`、迎面 `head_on`、追赶 `overtaking` | 每类 3000–3004 |

基础控制器没有主动预测移动障碍物，动态测试可能出现碰撞。运行器会记录成功和失败，动态判定包含相邻仿真步之间的相对运动。

## 基线与验证

| 命令 | 用途 |
| --- | --- |
| `run.py pilot` | 用地图种子 11、12、13 做 6 次预实验，默认写入 `results/runs/pilot/`。 |
| `run.py evaluate` | 运行两种 DWA 的 60 次静态对照，再对 10 张窄门地图补做两个权重水平，共 100 次。默认写入 `results/runs/baseline/`。 |
| `run.py verify` | 检查几何、地图可行性、差速运动和碰撞。若存在默认基线，另核对其 100 条记录和轨迹。 |

`compare`、`pilot`、`evaluate` 使用新目录，重复运行请用 `--output` 换目录。要复核某次自定义基线，可依次执行下面两条命令。`verify --output` 只接受 `evaluate` 生成的完整基线。

```powershell
& $py run.py evaluate --output results/runs/baseline02
& $py run.py verify --output results/runs/baseline02
```

批量结果包括 `episodes.csv`、`traces/*.npz` 和 `traces/scenes/`。轨迹包含位姿、请求与实际速度、决策耗时和全局路径。各回合按场景、地图种子和算法配对。运行产生的数据默认留在本地，需要共享的正式数据请单独归档。

## 小组开发

- [协作与算法接入](CONTRIBUTING.md)包含目录分工、接口样例和动态场景规则。
- [算法目录](navlab/methods/)按子目录组织，APF 系列可用 `apf`、`apf_escape` 和 `apf_virtual` 选择。预测式 DWA 目录提供接入说明。
- [仿真环境](navlab/environment/)负责地图和障碍物，[观测接口](navlab/observation.py)提供当前运动状态，[评测模块](navlab/evaluation/)统一运行与核查。
- [来源与复用说明](SOURCES.md)记录依赖、算法参考和 AI 辅助范围。
