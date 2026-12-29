# 移动机器人避障导航

《具身智能与通用智能体》期末大作业 · 题目 A · 第三小组

蒋锦豪　石禾言　肖健　徐贤天

请先完整解压。用 Windows 时建议选较短的路径，例如 `D:\ea`。阅读报告、观看视频和使用两份离线回放均无需配置 Python。

## 阅读和观看

- [项目研究报告](项目研究报告.pdf) 共 8 页正文和 1 页附录。第 3 页分析 U 形困境与一次碰撞，第 4 页比较三档避障权重，第 6 页分析堵门绕行，第 7 页讨论未知地图。
- [演示视频](演示视频.mp4) 约 3 分 01 秒，含窄门通行与权重对照、U 形脱困、碰撞慢放、共享路线、动态障碍和只用激光的三车同步回放。
- [课堂展示原稿](课堂展示.pptx) 保存课堂展示时的内容，包含 6 个内嵌动画。课堂后完成的激光扩展见报告和视频。
- [成员贡献与使用来源](成员贡献与使用来源.md) 记录四人分工、复核、上游版本与 AI 辅助范围。另附[徐贤天的个人报告](个人报告/徐贤天-期末大作业个人报告.pdf)。
- [长版分析](project/output/course_final/项目研究报告.md) 和[课程要求索引](project/output/course_final/课程要求完成情况.md) 可定位每项实验的原始数据与复现入口。

## 两个离线实验回放

请用新版 Edge 或 Chrome 打开 HTML，数据已嵌入文件。沿时间轴观察轨迹与地图如何更新。

1. [已知全图与激光探索](交互回放/激光探索.html)　选 65001 长盲巷、种子 17，观察机器人走入死路后怎样转身寻找出口。极窄门组可比较两种栅格分辨率。
2. [规划器与控制器交叉对照](交互回放/规划与控制.html)　选随机图 42002、算法种子 17，对比同一个 A* 引导下 DWA 的 3 秒和 1.5 秒预测窗，再切换至 64007。真值叠加用于事后分析。

## 实验数据

| 范围 | 逐次记录 | 统计口径 |
|---|---|---|
| 统一评测 | [920 个回合](project/output/course_final/data/episodes.csv) · [工作簿](project/output/course_final/实验结果汇总.xlsx) | 11 种方法。844 次到达、3 次碰撞、62 次超时、11 次决策超预算 |
| 激光探索 | [870 个回合](project/results/frontier_20261224/episodes.csv) · [36 次极窄门测试](project/results/frontier_20261224/gate_driving.csv) | 前者含全图对照 330 次和在线探索 540 次。后者含未能起步的规划失败 |
| 规划与控制交叉 | [1,010 个回合](project/results/cross_20261225/episodes.csv) · [同图配对](project/results/cross_20261225/pairs.csv) | 包含主对照、调参和压力实验。958 次到达、52 次超时、零碰撞 |
| 归档复核 | [150 项全图回归](project/results/cross_20261225/matched.csv) · [中断记录](project/results/cross_20261225/interruption.csv) | 回归仅验证合并前后一致性。交错门 65004 的原始中断和补跑一并保留，主表只计补跑 |

统一评测数据冻结于 `d036511`。两项激光扩展分别来自 `22e8740` 与 `f9e29a2`，复用了部分地图和对照轨迹。各表独立解释，不跨表合计到达率。同一地图上更换种子不增加独立地图数。统一评测按四位回合号索引，激光实验按批次、地图、算法和种子索引。交叉实验的详细参数在每批 `raw/*.zip` 里的 `episodes.csv` 与 `design.json` 中。

交叉实验另附[带完整参数的逐次表](project/results/cross_20261225/episodes_with_parameters.csv)，按批次和轨迹编号与原始 CSV 一一匹配。[开发期对照资料](开发对照/README.md)用于查阅长版附录 A 的四组测试，和正式结果分开保存。

## 运行和校验

在本文件所在目录打开 PowerShell。基础环境支持离线数据核查、常规仿真和激光 DWA/APF，首次安装 Python 依赖需要软件源或本地缓存。用空目录保存新实验以便与原始记录区分。

```powershell
Set-Location project
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py course_check.py
& $py run.py demo --method astar_dwa --scene u_shape --seed 42000 --output results/runs/u-demo
& $py run.py demo --method lidar_cross --route-search astar --local-control dwa --dwa-horizon 1.5 --scene random --seed 42002 --algorithm-seed 17 --output results/runs/scan-demo
& $py run.py compare --methods apf dwa --suite static --output results/runs/comparison
```

添加 `--show` 打开可视化窗口。`compare` 默认生成新一批基线地图，报告的地图和参数见 [tasks.json](project/output/course_final/data/tasks.json)。`course_check.py --deep` 会逐步复原扫描并验证已发布路线。`course_check.py --restore` 另将统一评测轨迹还原到 `output/course_final/raw`，供 `course_report.py plots`、`course_video.py` 使用。原包校验值见 [SHA256SUMS.txt](SHA256SUMS.txt)。

### 点云控制和完整测试

本包包含已适配的 [NeuPAN 和 EXACT-MPPI 源码](project/third_party/README.md)、模型权重及许可，无需再下载仓库或重复应用补丁。下面在 `project` 下另建 Python 3.12 环境。完整环境配置取自本组测试机，Windows 上若 diffcp 缺少二进制轮子，需额外安装 Ninja 与 C++ 编译器。数据核查与基础演示无需这些可选依赖。

```powershell
py -3.12 -m venv .full
$full = '.\.full\Scripts\python.exe'
& $full -m pip install -r requirements-course.txt
$env:PYTHONPATH = (Resolve-Path third_party/NeuPAN).Path + ';' + (Resolve-Path third_party/EXACT_MPPI_core).Path
$env:MPLBACKEND = 'Agg'
$env:JAX_PLATFORMS = 'cpu'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $full -m unittest discover -s tests -q
& $full run.py demo --method frontier_mppi --scene random --seed 42001 --algorithm-seed 17 --output results/runs/explore-demo
& $full -m experiments.lidar_cross results/runs/smoke --suite smoke
& $full -m experiments.cross_audit results/runs/smoke --previous results/frontier_20261224/raw
```

- [统一评测与图表](project/output/course_final/README.md)　如需重跑 920 回合，将 [冻结源码](project/output/course_final/reproduction/source.zip) 解压到新目录，按说明复制脚本，继续使用上述绝对路径指定的点云后端。请勿向已归档的实验目录写入另一版本的批次。
- [激光探索复现](project/results/frontier_20261224/REPRODUCE.md) 和 [规划控制交叉复现](project/results/cross_20261225/REPRODUCE.md)　上游安装步骤可跳过，直接使用上面的 `$full` 与 `PYTHONPATH`。采用统一源码重新运行会受数值库和机器负载影响。
- [工程入口](project/README.md) · [版本与许可](project/SOURCES.md) · [场景与任务](project/output/course_final/data/scenes.json) · [原始轨迹压缩包](project/output/course_final/原始轨迹与场景.zip)
