# P4 等待、绕行与新地图测试

> 历史实验。下文方法名、参数与复现命令对应[提交 `128598b`](https://github.com/Aunixt/project_ea/tree/128598b8d3af2c11c88a358f08551c0b594b3f43)。当前可选方法见[项目首页](../../README.md)。

在 [rrt_online](https://github.com/Aunixt/project_ea/blob/128598b8d3af2c11c88a358f08551c0b594b3f43/navlab/methods/rrt_online/__init__.py) 的预测 DWA 和在线搜索基础上，加入 [rrt_cost](https://github.com/Aunixt/project_ea/blob/128598b8d3af2c11c88a358f08551c0b594b3f43/navlab/methods/rrt_cost/__init__.py) 进行时间比较。追加的 [rrt_cached](https://github.com/Aunixt/project_ea/blob/128598b8d3af2c11c88a358f08551c0b594b3f43/navlab/methods/rrt_cached/__init__.py) 在车辆和障碍物预测范围都没有变化时复用候选路线。

## 决策依据

- 移动物体沿观测速度外推。对前方受限路段的每个采样点，解移动圆与安全范围相交的时间区间，以最后离开时刻估计等待时间。多个阻挡物取最大值。速度低于 0.05 m/s 的物体无法从速度估计离开时间，采用已停靠时长的两倍作为启发式等待成本。控制器不读取停靠时间表。
- 搜索成功后，等待成本为等待估值加剩余原路长度除以估计速度。绕行成本为新路线长度除以同一速度，再加换路惩罚。两者单位均为秒。比较时搜索已经完成，搜索开销属于两种选择共同的已发生成本。默认估计速度 0.85 m/s，惩罚 0.6 s。
- 堵塞满足触发条件后才搜索，默认初始阈值为 1 s。只有绕行更快或阻挡时长达到 7 s 才接受可行路线。上限在有候选路线的决策时刻判断，重试间隔可能延后实际换路。没有安全路线时仍然停车或由局部避障接管。普通跟踪停滞继续直接重规划。
- 轨迹中的 `cost_choices` 每行依次为控制步、等待成本、绕行成本、是否接受。CSV 的 `deferred_routes` 表示已找到路线但选择继续等的次数。缓存版的 `replan_attempts` 含复用，`search_calls` 才是实际在线搜索次数，初始规划不计入。

## 第一批独立测试

地图种子 27400–27499，每类 20 张。每图用 47、89 两个规划种子，对同一地图及种子随机排列两种方法，共 400 个 IR-SIM 回合。统计单位为 100 张地图，重复运行只反映规划随机性。随机、U 形和窄门沿用地图生成器，横穿和混合场景随机生成。混合场景随机化墙位置、门宽、侧路、速度与到达时刻，10 张持续占道，10 张暂时占道。算法及默认参数在运行前确定。首次运行在混合地图导出时遇到 NumPy 标量序列化错误，保留前 320 个回合，按相同种子把坐标转为 Python 浮点数后续跑。

两版均 200/200 到达、零碰撞。前四类没有触发在线重规划，平均时间和里程均相同。下表聚焦实际发生选择的混合组，每种方法 40 回合。

| 方法 | 平均到达时间 | 平均里程 | 平均最小净距 | 在线搜索 | 换路 |
|---|---:|---:|---:|---:|---:|
| rrt_online | 27.73 s | 19.60 m | 0.226 m | 34 | 34 |
| rrt_cost | 28.47 s | 19.36 m | 0.246 m | 120 | 32 |

成本策略减少了两次换路，但有 86 次找到路后继续等待，平均到达慢约 0.74 s。静止时的等待成本为经验估计，不能推断该方法在所有地图上更快。

[原始回合](episodes.csv) · [统计表](summary.csv) · [轨迹存档](traces.zip)

## 追加验证

第一批结果促成两项改动。缓存版先给运动中的障碍物留出一个停滞判断周期。若选择继续等，仅在当前位姿及全部静态和预测矩形逐项相同时复用上次找到的路线，仍然重新比较成本。换路、位置变化、预测改变或解除阻塞后不再复用。未找到可行路线的搜索不缓存。

使用独立的新混合地图 37680–37699 和相同两个规划种子，每组随机排列三种方法。两项改动一起测量，不能分离各自的贡献。

每种方法均 40/40 到达、零碰撞。

| 方法 | 平均到达时间 | 平均里程 | 平均最小净距 | 实际在线搜索 | 换路 |
|---|---:|---:|---:|---:|---:|
| rrt_online | 27.855 s | 19.797 m | 0.228 m | 34 | 34 |
| rrt_cost | 29.210 s | 19.807 m | 0.232 m | 131 | 34 |
| rrt_cached | 29.140 s | 19.807 m | 0.234 m | 44 | 34 |

缓存版在 92 次决策中复用 48 次路线，实际搜索较原成本策略减少 66.4%。本批固定阈值版最快，缓存版较它平均多用 1.285 s，平均最小净距增加约 6 mm。正式对比建议保留三种方法，不能把搜索次数下降等同于到达更快。

[追加回合](cache/episodes.csv) · [追加统计](cache/summary.csv) · [追加轨迹](cache/traces.zip)

## 复现

用仓库的虚拟环境，在项目根目录运行。下列命令只读复核现有存档，检查参数、初始路线、重规划起终点、状态积分、速度和加速度、碰撞与净距、事件记录。不要使用 Python 的 `-O`。

```powershell
python -m unittest discover -s tests
python -m experiments.p4 results/p4_20261217
python -m experiments.p4 results/p4_20261217/cache --followup
```

重跑请选用新目录。每个分组每 10 回合保存一次，可在原环境和同一版本的代码下加 `--resume` 续跑中断的分组。

```powershell
foreach ($i in 0..3) { python -m experiments.p4 tmp/repeat --part $i }
python -m experiments.p4 tmp/repeat --pack-to results/runs/p4_repeat
python -m experiments.p4_summary results/runs/p4_repeat
foreach ($i in 0..3) { python -m experiments.p4 tmp/repeat_cache --part $i --followup }
python -m experiments.p4 tmp/repeat_cache --followup --pack-to results/runs/cache_repeat
python -m experiments.p4_summary results/runs/cache_repeat
```

[实验脚本](https://github.com/Aunixt/project_ea/blob/128598b8d3af2c11c88a358f08551c0b594b3f43/experiments/p4.py)按地图分成四组。本次四组并发执行。P95、P99 由各方法在对应场景的所有控制步耗时汇总，受机器负载影响。时间、里程和最小净距仅在共同到达的回合上配对统计。所有结论限于仿真条件，未覆盖真实传感器误差、突然转向或无法绕行的永久堵塞。
