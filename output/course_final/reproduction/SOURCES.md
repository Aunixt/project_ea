# 来源、复用与 AI 辅助说明

项目依据《具身智能与通用智能体课程期末大作业》题目 A 的导航任务、运动约束和评测要求实现。

## 仿真与算法

- [IR-SIM](https://github.com/hanruihua/ir-sim) 使用 PyPI 发行版 `ir-sim==2.12.1`。项目复用 YAML 场景加载、差速运动、几何与碰撞状态、仿真步进和显示功能，未修改第三方包。原许可证随发行包保留。
- [PythonRobotics 的 DWA 示例](https://atsushisakai.github.io/PythonRobotics/modules/5_path_planning/dynamic_window_approach/dynamic_window_approach.html) 用于理解动态窗口采样和轨迹评价，未复制其源码。项目的[局部控制器](navlab/methods/dwa/planner.py)与[参数](navlab/methods/dwa/parameters.py)独立实现。
- [地图模块](navlab/environment/worlds.py)实现静态地图生成、距离计算与八邻域 A* 搜索。[动态碰撞检查](navlab/environment/collision.py)独立计算一个时间步内两圆盘的最小净距。[验证模块](navlab/evaluation/verification.py)使用 Shapely 进行几何复核。

## APF 复现与改进

- 基线依据小组课件第 4、6 页和 [Khatib（1986）](https://doi.org/10.1177/027836498600500106) 的有限作用范围斥力势。参考 [Koren 与 Borenstein（1991）](https://doi.org/10.1109/ROBOT.1991.131810) 区分入口受阻、振荡和停滞。
- 沿墙策略参考 [Kong 等（2019）](https://doi.org/10.1007/978-3-030-27529-7_28) 和 [Kim 等（2025）](https://arxiv.org/abs/2409.10332) 的切换与重访思想。虚拟目标点策略借鉴[黄锋等（2025）](https://doi.org/10.13973/j.cnki.robot.240209)的临时子目标思想。本项目自行设计短窗与长窗检测规则，用矩形膨胀轮廓或角点可见图实现恢复，未照搬论文的具体控制器。
- 调研时阅读了 [PythonRobotics 的势场示例](https://github.com/AtsushiSakai/PythonRobotics/blob/master/PathPlanning/PotentialFieldPlanning/potential_field_planning.py)、[Python Motion Planning](https://ai-winter.github.io/python_motion_planning/latest/api/controller/path_tracker/apf/APF.html) 及 [ROS 2 迷宫脱困示例](https://github.com/RashaAbuRkab/ros2_maze_project/blob/main/maze_navigation/maze_navigation/potential_field_planner.py)。APF 代码按本项目接口独立编写，未复制上述示例源码。沿墙轮廓、可见性筛选和连续净距复核使用 Shapely。

## AI 辅助范围

AI 协助梳理作业要求、搭建环境、编写并重构仿真和算法代码、设计测试、执行实验、核查数据与整理协作文档。各成员在提交课程作业时应据实注明实际贡献、复用来源及复核范围。

## RRT-Connect 与动态避障

- [Kuffner 与 LaValle（2000）](https://kuffner.org/james/plan/index.php)：*RRT-Connect: An Efficient Approach to Single-Query Path Planning*, IEEE ICRA, 995–1001。参考起终点双树与 `EXTEND`/`CONNECT` 思路，在二维静态地图上独立编写，未复用第三方代码仓库。
- [Coulter（1992）](https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm)：*Implementation of the Pure Pursuit Path Tracking Algorithm*, CMU-RI-TR-92-01。参考前视点与曲率几何思路，自行实现差速指令转换、局部进度、限速与制动安全检查，未复用第三方代码仓库。
- 基于上述自研实现进一步加入窄门采样引导、动态障碍预测（复用 DWA）、堵门在线重规划与候选路线缓存。AI 协助实现、调参与轨迹复核。

## 静态点云导航

- [NeuPAN 论文](https://ieeexplore.ieee.org/abstract/document/10938329/) 与 [hanruihua/NeuPAN](https://github.com/hanruihua/NeuPAN/tree/d225c3862654ade30ccd19455997f615a689a670)。`robot.patch` 修改速度下界和半空间归一化。DUNE 权重由作业 A 的外包十六边形几何样本训练，训练配置与脚本保留在 feature/neupan 分支。
- [EXACT-MPPI 论文](https://arxiv.org/abs/2605.29663) 与 [caseypen/EXACT-mppi](https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e)。使用 Map 3 参数模板和 JAX 核心。`circle.patch` 增加圆形距离、预测速度约束、配对转向采样和满速候选。

两份补丁中的上游代码及其修改沿用上游 GPLv3 许可，见 [NeuPAN 许可](https://github.com/hanruihua/NeuPAN/blob/d225c3862654ade30ccd19455997f615a689a670/LICENSE) 和 [EXACT-MPPI 许可](navlab/methods/GPL-3.0.txt)。AI 协助适配接口、生成补丁、训练与评测脚本、运行仿真、汇总数据、编写测试和说明。见[安装与运行](POINT_CLOUD.md)。


## 新增激光实验

`feature/lidar-frontier-mppi` 的 `22e8740` 与 `feature/lidar-planner-cross` 的 `f9e29a2` 由组内点云方向开发，后者包含前者。小组实现 `frontier_mppi/`、`lidar_cross/`、`experiments/frontier_*`、`experiments/cross_*` 和两套归档验证器。使用同帧激光驱动栅格建图、在线搜索和局部控制。A*、RRT、势场与 DWA 在本组方法上扩展。EXACT-MPPI 沿用上述上游版本和圆形车体补丁。合并时保留既有轨迹计数、动态障碍物逻辑和命令行参数。

AI 辅助范围包含代码集成、脚本测试、轨迹复核、报告起草及排版、图表、视频与归档校验。分工和局限见报告附录。
