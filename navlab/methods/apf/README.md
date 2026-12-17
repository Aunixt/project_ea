# 复现 APF 与两种脱困策略

以下命令在仓库根目录运行，Python 3.13 虚拟环境需安装 `requirements-lock.txt` 中的依赖。当前三个插件只处理静态场界和 `scene.rectangles`。不要将动态测试通过解读为具有移动障碍预测能力。

| 方法 | 触发前 | 检测到停滞后 |
| --- | --- | --- |
| `apf` | 叠加目标引力、各矩形与四条边界的斥力 | 保持经典控制律 |
| `apf_escape` | 与基线一致 | 跟踪膨胀轮廓，在获得进展且前方通畅后恢复 APF |
| `apf_virtual` | 与基线一致 | 从已知矩形角点构造可见图，搜索临时目标序列，用原势场逐个跟踪 |

## 运行与验证

```bash
python -m unittest discover -s tests -v
python run.py verify
python run.py demo --scene u_shape --seed 1000 --method apf
python run.py demo --scene u_shape --seed 1000 --method apf_escape
python run.py demo --scene u_shape --seed 1000 --method apf_virtual
python run.py compare --suite static --methods apf apf_escape apf_virtual --output results/runs/three_apfs
```

`compare` 给出三种 APF 的 90 个配对回合。以下独立入口复现实验报告，指定全新目录。公共 `run.py evaluate` 和 `run.py verify --output` 仍只用于原有 DWA 基线。

```bash
python apf_experiment.py results/runs/repeat_main
python apf_experiment.py results/runs/repeat_extra --extra
python apf_verify.py results/runs/repeat_main
python apf_verify.py results/runs/repeat_extra
```

主批次使用静态种子 1000–1009，三种 APF 加原有 DWA 各 30 张。窄门补跑经典 APF 的斥力系数 1、9，系数 3 取自主实验。U 形补跑沿墙速度上限 1.0 m/s，和默认 0.35 m/s 比较。合计 150 回合。扩展批次单独运行 50 张随机图（种子 2000–2049），三种 APF 各一次，共 150 回合。运行器负责计时、终止和碰撞判定，算法不读取测试种子或地图类别作决策。

## 控制与限制

- 基线在 `planner.py`，默认系数在 `parameters.py`。净距为外缘到矩形的距离，斥力作用净距 1 m。先计算逐障碍负梯度，再按航向差决定线速度和角速度，基于上一步实际速度裁剪。
- `recovery.py` 管理检测与冷却。短窗检查 3 s 位移与进展，长窗检查 8 s 内是否持续在附近绕圈，连续 5 帧确认。触发使用实际状态，未从评测器读取事后失败标签。
- [沿墙插件](../apf_escape/__init__.py)将矩形并集外扩 0.5 m，固定绕行方向，用最大 0.35 m 的前视点跟踪。无安全前视点时制动并恢复基线，超过一圈加 1 m 时退出。切回检查前方最多 2 m 的目标方向线段，不保证后续制动安全。
- [虚拟目标点插件](../apf_virtual/__init__.py)按全图矩形边界生成角点候选。仅停滞后搜索，排除刚刚受阻的直接边。使用 Dijkstra，主成本随候选点对数增长。没有可用临时路线时恢复基线。临时目标超时后跳过该目标再尝试。两个插件均不使用地图生成器的 A* 路径。

## 输出文件

- `design.json` 和 `environment.json` 保存批次设计、参数、依赖版本、代码摘要。复核器要求项目 `run.py` 及 `navlab` 内对应源码与原记录匹配，保留原始换行格式。
- `episodes.csv` 和 `traces/` 保存全部回合，含失败、指令、实际运动和几何场景。按 `group` 区分主实验、权重、速度和扩展批次。
- `summary.csv` 的时间、路程及最小净距仅统计成功样本，标准差按样本计算。决策耗时统计所有步骤。跨地图比较用 `pairs.csv`，差值为比较版减参照版，双方未同时成功时留空。
- `events.json` 通过确定性重放生成模式切换点和虚拟目标序列。沿墙模式只记录进入时的第一个前视点。`diagnostics.csv` 另存触发次数、首次进入恢复模式的时间和连续几何净距。
- `verification.json` 保存核查结果。测时因系统负载会有波动。报告使用原始批次的单步耗时。
