# 作业 A 的 EXACT-MPPI 圆形车优化

建议把研究问题定为“相同 RRT 路径和控制周期下，如何降低 EXACT-MPPI 计算量和转向抖动”。保持 `polygon-128-30` 作为早期适配基线。圆形距离、预测时长、限速与配对采样均为本项目的改动或实验设置。论文原始平台与参数见 [EXACT-MPPI](https://arxiv.org/abs/2605.29663) 和 [上游代码](https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e)。

## 实验设置

- IR-SIM 2.12.1，20 × 20 米，半径 0.20 米。每 0.1 秒更新一次，前进速度 0–1 m/s，角速度 ±1.5 rad/s，相邻指令相对实际速度变化上限为 0.15 m/s 和 0.30 rad/s。到达半径 0.3 米，超时 120 秒，单步硬上限 1000 毫秒。
- 正式测试为随机、U 形、窄门各 10 张，种子 1000–1009。复用上一轮种子 17 的 RRT-Connect 路径，逐图核对场景及路径数组。所有正式回合均用全局引导，U 形脱困的直线对照见 [前序实验](STATIC30.md)。每步重新求解。点云为 240 束、6 米量程，最多保留最近 180 点。Pure Pursuit 仍可读取完整静态几何。
- 种子 2000–2002 的三类共 9 图用于参数探索。测试图沿用之前见过的 30 张图，参数实验分阶段迭代。本轮结果只能代表这批场景和一个算法种子。平稳性是补充指标，未做多随机种子显著性检验。
- 主指标为到达、碰撞、仿真通行时间、最小净距与每步耗时。P95 汇总所有决策，包含点云、求解及取回指令，排除 RRT 与 JAX 预热。仿真时间等于步数乘 0.1 秒。转向指标为实际角速度各步变化绝对值之和，以及角加速度均方根，初始角速度为零。后者等于各步角速度差除以 0.1 秒后的均方根，单位 rad/s²。数值越小表示角速度变化越缓，不能单独代表整体安全性。

## 实现与消融

1. 将外包十六边形替换为圆。先筛掉填充点，对各预测中心求最小平方距离，最后开方并减半径。圆与航向无关。参考路径、候选轨迹、最优轨迹校验三处使用同一距离，空点云保留原来的大距离哨兵。只适配静态点云。
2. `cruise` 在采样代价中加入低于 0.98 m/s 的软惩罚，权重 5，避障软余量从 0.10 增至 0.25 米，采样标准差改为 0.30、0.55。机器人仍可停车和原地转向。比较 15、30、50 步，分别对应 1.5、3、5 秒。局部路径最多 40 个点，约 3.1 米，长时域结果受这一限制。
3. `smooth` 将角速度扰动标准差减到 0.38，温度改为 0.6，避障软余量增至 0.32 米。GPU 调参图上 128、512、1024、2048 条采样均 9/9 到达，平均仿真时间分别为 20.94、21.10、21.03、21.03 秒。加大采样对通行时间没有稳定收益。512 条是预先选用的中间配置。
4. `bounded` 继承 smooth，在运动模型传播前对采样速度也执行上下界裁剪。原有加速度传播、优化结果限速、最终指令裁剪和真实机器人约束仍保留。早期版本实际指令受限，但内部带噪候选可能越界。
5. `paired` 在 bounded 上把 512 条独立扰动改为 256 对。每对的线速度扰动相同、角速度扰动符号相反，围绕当前标称控制序列采样，限速后允许不对称。代价评分、加权、碰撞检查和总轨迹数不变。

### 同一服务器的计算开销

Xeon Gold 6530 限定 8 个逻辑 CPU，RTX 4090 D 只使用一张卡。Python 3.12.16，JAX 0.12.1，CUDA 12，远程 NumPy 2.5.5，本地 NumPy 2.2.6。硬件对照取种子 1000 的三张共同地图，每种形状 128 条采样、30 步，见 `device_comparison.csv`。每格为平均值 / P95，单位毫秒。

| 形状 | 服务器 CPU | GPU |
|---|---:|---:|
| 外包十六边形 | 94.80 / 100.48 | 7.98 / 8.66 |
| 解析圆 | 3.08 / 4.02 | 7.91 / 8.61 |

十六边形明显受益于 GPU。换为解析圆后，服务器 CPU 已能满足周期要求。此处测的是整个控制器的延迟，不能据此推断 GPU 距离核本身更慢。Windows 本地圆形 128 × 30 跑完 30 图，平均 6.39 ms，P95 为 11.06 ms，7178 步中 3 步超过 100 ms。首次编译和运行负载会影响部署表现。

### 服务器 CPU 上的 30 图结果

以下各组均 30/30 到达，零碰撞。时间、净距和角速度总变化量均为每图指标的算术平均值，P95 按全部决策计算。

| 圆形控制器 | 通行时间 s | 最小净距 m | 角速度总变化量 rad/s | P95 ms |
|---|---:|---:|---:|---:|
| 基础 128 × 30 | 23.94 | 0.269 | 24.74 | 3.92 |
| 巡航 128 × 30 | 23.34 | 0.319 | 18.28 | 3.94 |
| 基础 128 × 15 | 21.03 | 0.216 | 24.12 | 3.80 |
| 巡航 128 × 15 | 20.94 | 0.295 | 21.86 | 3.88 |
| 限速独立采样 512 × 15 | 22.34 | 0.350 | 6.20 | 4.14 |
| 限速左右配对 512 × 15 | 22.32 | 0.350 | 3.80 | 4.36 |

只改变采样配对方式后，角速度总变化量均值下降约 39%，角加速度均方根均值由 0.365 降到 0.268 rad/s²。30 张图两项转向指标均降低，25 张图通行时间相同，5 张更快。最小净距差中位数约 0.6 毫米，实际意义很小。

与 Pure Pursuit 1 m/s 比，配对版的角加速度均方根在随机和 U 形各 10 张图上均更小，在窄门 7/10 更小。通行时间全部更长，中位数多 1.5 秒。最小净距在 26/30 张图更大，中位数仅多 8 毫米。探索性补测把 Pure Pursuit 巡航速度设为 0.93 m/s 以接近配对版用时，配对通行时间差中位数为 +0.1 秒，角加速度均方根仍在 27/30 更小。该速度是观察主结果后选取的，不能替代满速基线。

### GPU 复核

服务器 GPU 上 30 图的十六边形基础版、圆形基础版、巡航版、smooth 版和左右配对版各 30/30 成功，均零碰撞。配对版的通行时间、最小净距和角加速度均方根均值与服务器 CPU 一致到小数点后三位。GPU 平均每步 6.02 ms、P95 为 6.59 ms、最大 10.80 ms。GPU 配对版对满速 Pure Pursuit 同样有 27 张图角加速度均方根更小，通行时间差中位数仍为 +1.50 秒。GPU 与 CPU 轨迹存在浮点和采样差异，不要求逐点完全相同。

![服务器 CPU 与同路径 Pure Pursuit 的配对比较](../../../results/point_cloud/optimization/tradeoff.png)

## 复现

在与小组仓库同级的干净 EXACT-mppi 仓库使用提交 `fcd3989`。以下示例从 project_ea 执行，使用 Linux 及独立 Python 3.12 环境。只需核心模块和 Map 3 配置，不会导入上游示例所用的 IR-SIM 分支。GPU 安装时将 jax 包换为 `'jax[cuda12]==0.12.1'`。

```bash
git -C ../EXACT-mppi apply --check "$PWD/navlab/methods/exact_mppi/circle.patch"
git -C ../EXACT-mppi apply "$PWD/navlab/methods/exact_mppi/circle.patch"
python -m pip install 'ir-sim==2.12.1' 'jax==0.12.1' PyYAML
export PYTHONPATH="$PWD/../EXACT-mppi/EXACT_MPPI_core:$PYTHONPATH"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cpu
python -m unittest discover -s tests -p 'test_exact_circle.py'
python run.py demo --scene u_shape --method exact_mppi --seed 1000 --algorithm-seed 17 --footprint circle --batch-size 512 --time-steps 15 --profile paired --output results/runs/paired_demo
a=results/runs/point_replay/assignment_static30_paired  # 按归档说明解压，或换成自己的 30 图输出目录
o=results/runs/exact_repeat
python -m navlab.evaluation.exact_ablation "$o/cpu_profiles" --device cpu --archive "$a/traces" --configs circle-128-30 circle-128-30-cruise circle-128-15 circle-128-15-cruise
python -m navlab.evaluation.exact_ablation "$o/cpu_paired" --device cpu --archive "$a/traces" --configs circle-512-15-bounded circle-512-15-paired
python -m navlab.evaluation.exact_report "$o" "$a" "$o/cpu_profiles" "$o/cpu_paired"
python -m navlab.evaluation.exact_pursuit_check "$o" "$a"
python -m navlab.evaluation.exact_plot "$o"
```

GPU 使用可用的一张显卡，设置 `JAX_PLATFORMS=cuda` 并传 `--device gpu`，程序会核实设备。以下命令从上面相同目录和变量继续执行。

```bash
export JAX_PLATFORMS=cuda
python -m navlab.evaluation.exact_ablation "$o/gpu_main" --device gpu --archive "$a/traces" --configs polygon-128-30 circle-128-30 circle-128-15-cruise
python -m navlab.evaluation.exact_ablation "$o/gpu_sweep" --device gpu --seeds 2000 2001 2002 --configs circle-128-15-smooth circle-512-15-smooth circle-1024-15-smooth circle-2048-15-smooth
python -m navlab.evaluation.exact_ablation "$o/gpu_paired" --device gpu --archive "$a/traces" --configs circle-512-15-paired
```

每次运行使用新的输出子目录。没有上一轮存档时，可省略 `--archive`，在每张地图上重新生成一条种子 17 的路径供本次各配置共享。汇总脚本要求上一轮的存档，以核实路径并获取 Pure Pursuit 1.0 的对照。参数扫描等独立地图不能传入正式汇总。[归档与解压说明](../../../results/point_cloud/README.md)包含上一轮路径与本轮轨迹。

本轮各目录中 `run.json` 记录软件版本、设备和配置，`episodes.csv` 给出逐图结果，`traces` 保存逐步轨迹。解压后统一汇总在 `exact_optimized`，另两批原始数据在 `circle_cpu` 和 `circle_cruise_cpu`。所有成对差值均为候选方法减基线。新增代码、参数实验与分析由 AI 协助完成。
