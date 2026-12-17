# 动态堵门与在线重规划

> 历史实验。下文方法名、参数与复现命令对应[提交 `4fb0db2`](https://github.com/Aunixt/project_ea/tree/4fb0db213613a4adc5c0f8a4a0618c3fe0172d3a)。当前可选方法见[项目首页](../../README.md)。

新增方法 [rrt_online](https://github.com/Aunixt/project_ea/blob/4fb0db213613a4adc5c0f8a4a0618c3fe0172d3a/navlab/methods/rrt_online/__init__.py) 使用引导式 RRT-Connect 规划初始路线，用带动态余量的预测 DWA 跟踪。控制器只接收当前状态、上一步速度和当下观测。障碍物的停靠和恢复计划只在[仿真场景](https://github.com/Aunixt/project_ea/blob/4fb0db213613a4adc5c0f8a4a0618c3fe0172d3a/navlab/environment/doorways.py)中使用。

![相同门口下，短暂停靠和持续封堵的轨迹](door_paths.png)

上图为种子 9100。两幅图的初始全局路线都是穿过中门的直线。左图等障碍物离开后直行。右图从实际停车位置重新规划，经墙的上端绕行。模拟器窗口显示机器人实际运动，完整规划折线另存于轨迹文件。

## 如何决定等待还是绕行

1. 沿当前路线向前检查 3.5 m，筛出离静态障碍或边界净距小于 0.9 m 的路段。用移动圆未来 0.7 s 的匀速扫掠范围判断是否占道。开阔处的避障继续由预测 DWA 处理。
2. 发现冲突，按允许的加减速度模拟刹车和停车。逐段检查静态墙体与移动物体。若预计停在原地也有危险，交回预测 DWA 选择动作。
3. 障碍物速度小于 0.05 m/s 且连续占道 2.5 s 后尝试改道。慢行或来回移动的物体若持续挡路 5.5 s，且按当前速度预测 2 s 后仍会阻挡，也尝试改道。脱离堵门状态后，若沿路线 3 s 未推进 0.2 m，同样会触发在线搜索。
4. 从当前位姿重新运行 RRT-Connect。仅在临时地图中加入覆盖移动圆未来 1 s 的外接矩形，单次最多搜索 650 轮。成功后替换路线并重置跟踪进度。失败保留原路线，按 2、4、8、16 s 间隔退避，最长 16 s。每个控制周期继续检查通道，门打开后随即恢复跟踪。

等待、停滞、重试间隔与单次重规划迭代上限分别由 `wait_seconds`、`stall_seconds`、`retry_seconds`、`replan_iterations` 控制。当前策略按持续时间和可通行性选择，不估算未知的实际离开时间，也不保证找到总耗时最短的选择。

## 40 个 IR-SIM 闭环回合

每类场景跑 5 组，地图种子 9100–9104，统一规划种子 17。同组两种方法的执行先后顺序交替。各组改变门宽、横穿速度、方向和停靠时刻。门宽 1.12–1.28 m，机器人半径 0.2 m，移动圆半径 0.37 m。停靠后，移动圆与两侧墙角之间的空隙均小于机器人直径。

| 场景 | P2 到达 | P3 到达 | P3 处理结果 |
|---|---:|---:|---|
| `door_wait` 停靠 0.5 s | 5/5 | 5/5 | 全部等待后直行，零次重规划 |
| `door_detour` 持续占道，有侧路 | 0/5 | 5/5 | 每组成功改道一次，平均 28.28 s 到达 |
| `door_reopen` 唯一门口被挡 7 s | 5/5 | 5/5 | 尝试绕行失败后继续等待，重新开放后通过 |
| `door_closed` 唯一门口持续被挡 | 0/5 | 0/5 | 保持停车，120 s 到时记为停滞超时 |

两种方法均无碰撞。短暂停靠时，P3 更早停车，平均到达时间从 18.96 s 增至 22.10 s，组内最小净距由 0.158 m 增至 0.360 m。等待时间包含减速、让行以及移动圆离开所需的时间。永久无路的 5 组保留为失败。本轮新版单次决策最大耗时为 93.7 ms，接近 100 ms 仿真步长。在线搜索同步执行，实际用时随机器负载变化。以上固定场景用于开发和行为验证，尚未测试带观测噪声、多人抢行或真实机器人执行延迟的环境。

## 运行与核查

在仓库根目录执行。演示可将场景名替换成表中任一项，去掉 `--show` 可无窗口运行。批量对照须使用新目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py run.py demo --method rrt_online --scene door_detour --seed 9100 --algorithm-seed 17 --show
& $py run.py compare --suite doors --methods rrt_guarded rrt_online --algorithm-seed 17 --output results/runs/doors_repeat
& $py -m experiments.verify_doors results/runs/doors_repeat
& $py -m experiments.verify_doors results/p3_20261217
& $py -m unittest discover -s tests
```

[回合表](episodes.csv)里 `wait_s` 记录主动让行时长，`replan_attempts` 和 `replan_successes` 为搜索尝试和成功换路次数。[轨迹存档](traces.zip)中每个文件名为 `trace_id` 加 `.npz`。初始路线保存在 `global_path`，`wait_steps` 标记让行步，`replan_steps`、`replan_reasons`、`replan_ok` 记录搜索时刻、触发原因和结果。每次成功的替代路线保存在 `route_<步号>`。

[复核程序](https://github.com/Aunixt/project_ea/blob/4fb0db213613a4adc5c0f8a4a0618c3fe0172d3a/experiments/verify_doors.py)检查输入配对、逐步运动、墙体及移动物体净距、制动动作、重规划起终点和门口通行行为。存档仅包含分开计算靠近和停靠时长、增加离开趋势判断后的完整一轮。
