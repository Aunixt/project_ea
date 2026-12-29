# 移动机器人避障导航

本项目基于 `IR-SIM 2.12.1` 实现并对比四组差速移动机器人避障导航方法，共用统一的地图生成、运动约束、动态障碍调度与评测接口。默认无窗口运行。建议先用 `astar_dwa` 体验静态绕障，再用 `rrt_cached` 观察动态堵门时的等待和绕行。

## 课程实验与报告

[第三小组研究报告（PDF）](output/course_final/项目研究报告.pdf) 共 8 页正文、1 页贡献和来源附录。`d036511` 的 11 种方法、920 个统一评测回合独立保存。两批激光扩展分别收录 870 个探索与全图对照回合、36 个极窄门测试，以及 1,010 个规划器与控制器交叉回合。多批复用地图与部分轨迹，不能直接相加计算到达率。

[实验包说明](output/course_final/README.md)提供统一评测的配置、数据和图表。扩展见[激光探索](results/frontier_20261224/README.md)及[交叉对照](results/cross_20261225/README.md)。在本目录执行 `python course_check.py` 复核三组实验，追加 `--deep` 重建全部扫描。用 `--restore` 从归档恢复统一评测的 920 条轨迹供制图。核查程序不会覆盖不同内容的本地轨迹。

## 快速开始

在仓库根目录打开 PowerShell。基础套件（不含点云后端）支持 **Python 3.12 / 3.13**；如需完整复现包含 `NeuPAN` 与 `EXACT-MPPI` 的 920 回合正式实验，请使用 **Python 3.12** 并按[独立环境说明](POINT_CLOUD.md)安装点云依赖。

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

单次演示默认写到 `results/demo/`，同名轨迹会更新。指定 `--output` 可另存到新目录。临时结果保存在 `results/`，正式课程材料位于 `output/course_final/`。

## 正式 920 回合评测与报告生成

正式课程实验在 Python 3.12（含点云依赖）下运行，全部结果、审计表、图表、研究报告和归档包输出到 `output/course_final/`：

```powershell
python course_run.py
python course_audit.py
python course_report.py plots
python -m pip install reportlab==5.1.1 imageio==2.38.2 imageio-ffmpeg==0.8.2
python course_pdf.py
python course_video.py
python course_report.py pack
```

[提交版 PDF](output/course_final/项目研究报告.pdf) · [可编辑正文](output/course_final/报告正文.md) · [复现说明](output/course_final/README.md) · [验收清单](output/course_final/课程要求完成情况.md)

可直接复核已有轨迹，无需再训练或重跑点云方法。重新采集数据请另建空目录，避免混用冻结记录。自动报告命令 `python course_report.py report` 只在 `tmp/course/` 生成初稿，PDF 以手工整理的正文为准。打包命令输出 `output/course_final.zip`。

- `output/course_final/项目研究报告.md`：完整研究报告（含四方向专项消融汇总附录 A）
- `output/course_final/演示视频.mp4`：1080p 高清演示视频（约 2 分 43 秒，由 `course_video.py` 从已审计轨迹渲染）
- `output/course_final/data/`：逐回合 `episodes.csv`、汇总 `summary.csv`、配对 `paired.csv`、失败明细 `failures.csv`、`budget_failures.csv` 及冻结配置清单
- `output/course_final/figures/`：全部结果图与轨迹图（PNG 与 SVG）
- `output/course_final/实验结果汇总.xlsx`：公式核验的汇总工作簿
- `output/course_final/reproduction/`：复现脚本、源码快照 `source.zip` 与说明文档
- `output/course_final/原始轨迹与场景.zip`：920 回合原始轨迹 NPZ 与场景数据

## 测试与基线验证

```powershell
& $py -m unittest discover -s tests -v
& $py run.py verify
```

未安装可选点云后端时，对应测试会跳过。

| 命令 | 用途 |
| --- | --- |
| `run.py pilot` | 用地图种子 11、12、13 做 6 次预实验，默认写入 `results/runs/pilot/`。 |
| `run.py evaluate` | 运行 DWA 有无 A* 引导的 60 次静态对照，再对 10 张窄门地图补做两个权重水平，共 100 次。默认写入 `results/runs/baseline/`。 |
| `run.py verify` | 检查几何、地图可行性、差速运动和碰撞。若存在默认基线，另核对其 100 条记录和轨迹。 |

`compare`、`pilot`、`evaluate` 使用新目录，重复运行请用 `--output` 换目录。批量结果包括 `episodes.csv`、`traces/*.npz` 和 `traces/scenes/`。

## 代码、来源与分支专项实验

[算法目录](navlab/methods/) · [协作接口](CONTRIBUTING.md) · [来源与许可](SOURCES.md) · [点云安装与运行](POINT_CLOUD.md)

各方向的专项消融脚本与历史归档保留在独立分支中，核心结论已整理至正式报告附录 A（不与 920 回合留出主实验混表）：

| 分支 | 对应方向 | 主要专项实验内容 |
| --- | --- | --- |
| [`DWA`](https://github.com/Aunixt/project_ea/tree/DWA) | DWA（蒋锦豪） | 预测时域五档对照（0.5–5 s）、路径偏离代价形式对照（终点/均值/最大值） |
| [`APF`](https://github.com/Aunixt/project_ea/tree/APF) | APF（石禾言） | 50 张独立随机图扩展稳定性测试、窄门斥力系数与沿墙速度单因素入口 |
| [`feature/rrt-connect`](https://github.com/Aunixt/project_ea/tree/feature/rrt-connect) | RRT 与动态避障（徐贤天） | 偏置单/双/三门低预算测试、提速与自适应限速拆解、双障碍横穿、无重规划基线与 `rrt_cost`/`rrt_cached` 缓存消融 |
| [`feature/neupan`](https://github.com/Aunixt/project_ea/tree/feature/neupan) | 点云导航（肖健） | U 形无全局引导（`direct`）对照、EXACT-MPPI 解析圆与配对采样优化、CPU/GPU 延迟及 1 m/s 同速对比 |
