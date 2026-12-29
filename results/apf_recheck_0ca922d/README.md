# 人工势场法开发实验复核

原分支保存了简报和生成、核验程序。为补齐逐次记录，2026 年 12 月 29 日按提交 `0ca922db4d5cc8210c946523d382f1bdae1795bd` 中的原脚本重新运行了以下两批实验。这里的计时来自本次复跑。两批都不进入 920 回合统一评测。

| 数据 | 设计 | 核验结果 |
|---|---|---|
| [开发基准及单因素实验](primary.zip) | 三类场景各 10 张图，种子 1000–1009。三种 APF 和 DWA 各跑 30 次，另测 20 次斥力系数和 10 次沿墙速度 | 150 回合，85,169 步。基准中经典 APF 到达 14/30，沿墙和虚拟目标均到达 30/30 |
| [扩展随机图](extra.zip) | 种子 2000–2049，三种 APF 各跑 50 次 | 150 回合，97,113 步。经典 APF 到达 22/50，沿墙 49/50，虚拟目标 50/50 |

**沿墙版唯一一次碰撞发生在随机图 2049。** `extra/events.json` 记录了第 141 步进入沿墙模式，第 201 步切回经典势场。3.2 秒后，机器人在第 233 步碰撞。相同地图上，虚拟目标法在 63.5 秒到达。可结合 `extra/episodes.csv` 和 `extra/traces/random_2049__apf_escape__k3_v0.35_s2049.npz` 复查。

各批的 `design.json` 与 `environment.json` 记录任务、参数、种子、依赖和代码校验值。`summary.csv` 的时间、路程及净距只统计到达的回合，`pairs.csv` 按相同场景和种子配对。轨迹、场景、计时、事件和核验结果均包含在相应归档内。

## 在独立目录复查

在本文件所在目录打开 PowerShell。使用 Python 3.13 和[原分支工程](source.zip)。源码校验要求保留原始换行格式。

```powershell
Expand-Archive -LiteralPath source.zip -DestinationPath code
Expand-Archive -LiteralPath primary.zip -DestinationPath code
Expand-Archive -LiteralPath extra.zip -DestinationPath code
Set-Location code
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
& $py apf_verify.py primary
& $py apf_verify.py extra
```

核验会在解压副本里重建汇总表、事件和核验结果。要重新仿真，可使用 `& $py apf_experiment.py new_primary` 和 `& $py apf_experiment.py new_extra --extra`，两个输出目录须尚未创建。
