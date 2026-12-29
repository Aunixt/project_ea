# 移动机器人导航实验包

先读 [项目研究报告 PDF](项目研究报告.pdf)（正文 7 页，贡献与来源另附 1 页）。需要修改时编辑 [正文](报告正文.md)。[长版报告](项目研究报告.md) 提供参数、分场景表、失败分析和分支消融。[验收清单](课程要求完成情况.md) 可定位对应材料。汇报图片分别提供 PNG 与 SVG，文件名相同。请整包解压后打开 Markdown，保留相对路径。表格中的回合号对应轨迹包内的四位数字目录。

## 阅读数据

- `data/tasks.json` 每行任务按阶段、地图类型、地图种子、算法、算法种子和参数覆盖记录。数组第 1 项对应 0001。完整配置见 `parameters.json`、`scenes.json`、`environment.json` 和 `code.json`。
- `episodes.csv` 为逐回合记录。成功状态为 0 或 1，失败原因包括 collision、timeout、timeout_stalled、planning_failure、planning_budget、decision_budget。空白表示不适用。每回合的真实参数在 parameters_json。未使用算法随机性的控制器可能省略算法种子或记录地图种子。
- `summary.csv` 中 avg、sd 分别为地图均值与跨图样本标准差。n 为回合总数，success 为到达次数，success_maps 为至少一次到达的地图数。权重组复用默认窄门回合。请勿将分组统计中的小计再次累加。Excel 用公式从逐回合表统计计数与比例，连续指标来自 Python 独立复核后的分组统计，更新实验后需重新导出。
- `paired.csv` 列出同图同种子的双方编号和结果，连续指标差值仅针对双方均到达的样本。确定性对照无需算法种子。
- 轨迹包中每个回合有 row.json、轨迹 NPZ 和 scenes 文件夹。NPZ 内 states 为位姿，actions 为请求指令，applied 为实际速度，decision_ms 为逐次决策耗时，global_path 为初始路径。动态组另含 moving_obstacles、等待和重规划记录。根目录另存共享路线。终止于超预算的回合保留最后一次未执行的耗时。
- `budget_failures.csv` 完整列出 11 次决策超预算，原始数值和失败状态均保留。
- 工作簿与 CSV 使用米、秒、弧度。决策时间及规划时间用毫秒。静态净距小于等于零表示接触。曲线、表格保留全部失败，成功时间不把超时填成 120 s。

## 从源代码复现

使用 Windows 与 Python 3.12。已配置的本机使用 `conda activate ml`。新机器请解压 `reproduction/source.zip` 至空目录，按 POINT_CLOUD.md 中指定提交下载两套上游源码并应用补丁。以 environment.json 中实际版本为准。实跑使用同一个环境，NumPy 2.5.3、SciPy 1.18.1、Torch 2.10.0、JAX 0.12.1，CPU 执行。NeuPAN 上游指定的 SciPy 范围更窄，当前组合只对本组测试范围做过验证。将适配后 NeuPAN 仓库根目录和 EXACT-MPPI 的 EXACT_MPPI_core 目录同时加到 PYTHONPATH。Windows 下若 diffcp 1.1.9 没有二进制包，使用 Ninja 和 MinGW-w64 构建。先通过后端专项测试再开始长实验。

把 reproduction 内的六个 course_*.py 和 course_methods.md 复制至解压后的工程根目录。以同一工程路径执行以下命令。源代码包不含 Git 历史，运行器会记录快照版本标识。

```powershell
conda activate ml
python -m unittest discover -s tests
python run.py verify
python run.py demo --scene u_shape --seed 42000 --method astar_dwa
python course_run.py
python course_audit.py
python course_report.py plots
```

每次运行在 output/course_final 下写入结果，已完成的回合不会再次执行。中断后用同一条命令续跑，独立重复请换空工程目录。修改代码或参数后不要混用旧断点。首次运行在临时副本中修正 NeuPAN 的一处标量转换问题。前置检查日志和正式运行日志保留该异常，未输出控制动作前的初始化错误不计为独立试次。

## 复核与再导出

如只复核本次数据，把本包的 data 目录复制到工程 output/course_final/data，将原始轨迹与场景.zip 解压到 output/course_final/raw，确保路径为 raw/0001/row.json。创建 tmp/course 目录后可跳过长实验，从 course_audit.py 开始。核验包含连续折线、相对运动净距、动作、加速度、积分、耗时、终止状态、任务编号和三方共享路径。

制图依赖 Matplotlib 3.11、微软雅黑字体和 Shapely。course_report.py plots 生成统计、图形与 tmp/course/book.json。运行工作簿生成器需要可导入 @oai/artifact-tool 的 Node 环境，将 workbook.mjs 放在安装该包的目录下，从工程根目录调用。报告正文基于冻结的 920 回合数据编写。修改数据后需复核文字与表格。自动生成的长版初稿写入 tmp/course/报告自动初稿.md，保留本包内人工修订的长版。

### 导出 PDF、视频及提交包

将整个 course_final 文件夹放入工程 output/ 下，再把轨迹解压至 raw/。在 Windows 上使用微软雅黑，另安装报告和视频导出依赖。运行下列命令时以工程根目录为当前目录。

```powershell
python -m pip install reportlab==5.1.1 imageio==2.38.2 imageio-ffmpeg==0.8.2
python course_pdf.py
python course_video.py
python course_report.py pack
```

已有视频时可跳过视频渲染。打包会复用本次实验的源码快照、工作簿、生成器与运行日志，重新导出 PDF 并生成 SHA256SUMS.txt。要定位失败，可在 data/failures.csv 找到回合号，在原始轨迹压缩包中打开同号目录。
