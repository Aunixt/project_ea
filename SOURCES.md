# 来源、复用与 AI 辅助说明

## 作业依据

用户提供的 `具身智能与通用智能体课程期末大作业.pdf`，重点参考第 1、2、3、8 页。原件位于用户课程文件夹，未更改。文档中的材料清单用来确定项目和评测范围，本次交付定位为可运行的小项目及实验记录。

## IR-SIM

- 官方仓库：https://github.com/hanruihua/ir-sim
- 安装说明：https://ir-sim.readthedocs.io/en/stable/get_started/install.html
- 运行接口：https://ir-sim.readthedocs.io/en/stable/get_started/quick_start.html
- 实际安装：PyPI `ir-sim==2.12.1`，使用发行版本标识，不声称使用某个 Git 提交。
- 安装位置：`.venv/Lib/site-packages/irsim/`。
- 复用：`env/env_base.py` 的环境创建和 `step`；`lib/algorithm/kinematics.py` 的差速运动学；平台的矩形、圆形几何与碰撞状态；平台 YAML 场景加载。
- 未修改第三方包。依赖的许可证保留在原发行包的 dist-info 中，IR-SIM 为 MIT。

## 算法参考

- PythonRobotics DWA：https://atsushisakai.github.io/PythonRobotics/modules/5_path_planning/dynamic_window_approach/dynamic_window_approach.html
- 参考其“在动态速度窗口内预测并评价轨迹”的算法思路，没有复制其源文件。本项目的代价、采样数、制动净距、矢量化实现与路径引导均在 `navlab/methods/dwa/planner.py` 明列。
- A* 在 `navlab/environment/worlds.py` 自行实现；没有引入现成导航规划库。

基础 DWA 是本工程选择的一个实现，不等于所有 DWA，也不声称精确复现论文的参数和结果。

### 2026-12-02：RRT-Connect 与 Pure Pursuit

- Kuffner, J. J. 与 LaValle, S. M., “RRT-Connect: An Efficient Approach to Single-Query Path Planning”, ICRA 2000。[作者资料页](https://kuffner.org/james/plan/index.php)、[原始论文](https://ics-websites.science.uu.nl/docs/vakken/mcrws/papers_new/Kuffner_LaValle%20-%202000%20-%20RRT-Connect.pdf)。采用起终点双树、EXTEND/CONNECT 的算法思想，在二维静态地图自行编写；增加机器人尺寸与采样间隔裕量、确定性捷径化、预算失败记录。不是 RRT*，不声称最优。
- Coulter, R. C., “Implementation of the Pure Pursuit Path Tracking Algorithm”, CMU-RI-TR-92-01, 1992。[CMU 原始报告页面](https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm)。参考前瞻点与曲率几何，自行编写差速指令转换、局部路径进度、可见性检查、加速度裁剪及制动轨迹安全回退。不是某个 ROS/Nav2 控制器的精确复现。
- 新文件为 `navlab/methods/rrt_connect/planner.py`、`navlab/methods/rrt_connect/tracker.py`、`navlab/evaluation/third_experiment.py`、`tests/test_rrt_connect.py`；修改 `run.py`、`navlab/evaluation/runner.py` 以接入和保存实验。未复制论文作者或第三方实现的源代码，也未新增依赖。代码编写、故障定位、仿真测试与文档由 AI 协助完成。

### 2026-12-12 导航优化

在上述本地实现上改进双树最近节点搜索、窄通道采样、转角捷径和连续弧长跟踪。`navlab/environment/swept_disc.py` 使用线段与矩形的投影、端点和角点距离检查圆盘扫过的区域。Shapely 继续用于独立复核。未新增依赖。代码、测试、配对实验和文档由 AI 协助完成，原版与优化版的源码快照和结果路径见 README。

## 本项目新增

2026-12-17 由 AI 协助拆分算法接入模块、增加同图对比命令、编写协作指南和回归测试。DWA、A* 引导 DWA、RRT-Connect 的接入代码在 `navlab/methods/`。历史实验源码快照未作改动。

`run.py`、`navlab/` 下的 Python 模块、场景生成逻辑、评测接口、逐次结果、图表和报告生成逻辑。报告中的数值直接读取本机实验产物，失败和超时均保留。

## AI 辅助范围

算法分包、动态测试场景、观测接口、步间碰撞检查、协作指南及回归测试由 AI 协助完成。

本次由 AI 协助读取作业要求与官方文档、创建独立 Python 环境、编写项目、执行预实验和正式实验、验证结果、生成图表、动画与初步报告。用户/小组后续应能解释和修改核心代码，并根据实际工作填写成员贡献。没有虚构四名成员或分工，也没有把 AI 生成的报告标成已经由小组撰写的最终稿。

## 2026-12-17 RRT 拓展

- 在已有 RRT-Connect 与 Pure Pursuit 上加入门两端配对、扩展失败反馈和曲率及净距限速。当前动态版本通过 `navlab/methods/rrt_online/motion.py` 复用已有 DWA，使用相对运动线段检查候选轨迹。所有新增算法在本仓库实现，未复制第三方源码，未新增运行依赖。
- AI 协助完成算法实现、实验设计、执行、程序化复核、绘图和结果整理。实验按地图与种子分组，组内打乱运行顺序。设计工作参考 experimental-design 技能，见 Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065)。该资料用于实验组织，不是规划算法来源。
- [实验说明、局限和复现命令](results/p1_20261217/README.md)。成员贡献及最终说明请依据各人实际工作填写。

## RRT 连续窄门与动态净距实验

AI 协助设计和实现可见入口选择、出口复用、随预测时长增加的净距余量，并参与场景设计、配对运行、测试、轨迹复核与绘图。实现沿用项目现有算法和依赖。见 [P2 实验记录](results/p2_20261217/README.md)。

## RRT 动态堵门与在线重规划

AI 协助实现等待判断、动态场景停靠控制、在线 RRT-Connect 重规划、配对仿真、测试、轨迹复核及绘图。沿用项目现有控制器和仿真依赖。见 [P3 实验记录](results/p3_20261217/README.md)。

## P4 自适应等待与泛化实验

AI 协助完成时间代价比较、命令行参数、仿真、复核和测试。实验按地图与规划种子配对，方法顺序随机，沿用上文 experimental-design 技能的实验设计原则。见 [P4 实验记录](results/p4_20261217/README.md)。

## 静态点云导航

- [NeuPAN 论文](https://ieeexplore.ieee.org/abstract/document/10938329/) 与 [hanruihua/NeuPAN](https://github.com/hanruihua/NeuPAN/tree/d225c3862654ade30ccd19455997f615a689a670)。`robot.patch` 修改速度下界和半空间归一化。DUNE 权重由作业 A 的外包十六边形几何样本训练，训练配置与脚本随插件提供。
- [EXACT-MPPI 论文](https://arxiv.org/abs/2605.29663) 与 [caseypen/EXACT-mppi](https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e)。使用 Map 3 参数模板和 JAX 核心。`circle.patch` 增加圆形距离、预测速度约束、配对转向采样和满速候选。

两份补丁中的上游代码及其修改沿用上游 GPLv3 许可，见 [NeuPAN 许可](https://github.com/hanruihua/NeuPAN/blob/d225c3862654ade30ccd19455997f615a689a670/LICENSE) 和 [EXACT-MPPI 许可](navlab/methods/GPL-3.0.txt)。AI 协助适配接口、生成补丁、训练与评测脚本、运行仿真、汇总数据、编写测试和说明。见[复现与归档](results/point_cloud/README.md)。
