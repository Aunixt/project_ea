# 来源、复用与 AI 辅助说明

项目依据《具身智能与通用智能体课程期末大作业》题目 A 的导航任务、运动约束和评测要求实现。

## 仿真与算法

- [IR-SIM](https://github.com/hanruihua/ir-sim) 使用 PyPI 发行版 `ir-sim==2.12.1`。项目复用 YAML 场景加载、差速运动、几何与碰撞状态、仿真步进和显示功能，未修改第三方包。原许可证随发行包保留。
- [PythonRobotics 的 DWA 示例](https://atsushisakai.github.io/PythonRobotics/modules/5_path_planning/dynamic_window_approach/dynamic_window_approach.html) 用于理解动态窗口采样和轨迹评价，未复制其源码。项目的[局部控制器](navlab/methods/dwa/planner.py)与[参数](navlab/methods/dwa/parameters.py)独立实现。
- [地图模块](navlab/environment/worlds.py)实现静态地图生成、距离计算与八邻域 A* 搜索。[动态碰撞检查](navlab/environment/collision.py)独立计算一个时间步内两圆盘的最小净距。[验证模块](navlab/evaluation/verification.py)使用 Shapely 进行几何复核。

## AI 辅助范围

AI 协助梳理作业要求、搭建环境、编写并重构仿真和算法代码、设计测试、执行实验、核查数据与整理协作文档。各成员在提交课程作业时应据实注明实际贡献、复用来源及复核范围。
