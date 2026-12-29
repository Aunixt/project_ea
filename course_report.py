"""Create the Chinese report and course handoff from the verified ledger."""
from course_figures import *
import shutil,zipfile,re
def table(cols,rows):
    return '\n| '+' | '.join(cols.split('/'))+' |\n|'+ '|'.join(['---']*len(cols.split('/')))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'
def pair(rows,m1,m2,kinds=K,random=True):
    ar=[]
    for k in kinds:
        for n in (range(42000,42010) if k in K else range(43000,43005)):
            for seed in ([17,31,73] if random else [None]):
                a,b=(get(rows,k,n,m,seed) for m in [m1,m2])
                ar.append((a,b))
    common=[(a,b) for a,b in ar if a['success'] and b['success']]
    def diff(f):return mean(b[f]-a[f] for a,b in common) if common else None
    def show(f):return f'{diff(f):+.3f}' if common else '—'
    return [lab[m1]+' → '+lab[m2],f'{len(common)}/{len(ar)}',sum(a['success']<b['success'] for a,b in ar),sum(a['success']>b['success'] for a,b in ar),show('sim_time_s'),show('path_length_m'),show('min_clearance_m'),show('alpha_rms')]
def rate(r):return f"{r['success']}/{r['n']} ({r['rate']:.1%})"
def stat(r,f,d=2):
    if f+'_avg' not in r:return '—'
    sd=r[f+'_sd']
    return f'{avg(r,f):.{d}f}'+(f' ± {sd:.{d}f}' if sd!='' else '')
def val(r,f,d=2):return f'{avg(r,f):.{d}f}' if f+'_avg' in r else '—'

static_notes="""在共享参考路径的三组对比中，EXACT-MPPI 与基础几何跟踪都达到 90/90。EXACT-MPPI 速度上限为 1 m/s，而基础跟踪名义巡航为 0.8 m/s，时间差里包含了一部分速度配置差异。NeuPAN 到达 81/90，全程无碰撞，9 次失败全部源于单步决策超预算；它的平均最小净距最大，但在本机 CPU 上平均决策耗时已超过 100 ms 的控制周期，暂不满足实时要求。

在线 RRT 和自适应 RRT 在静态场景各到达 89/90，各自的 1 次超预算都出现在狭窄通道地图 42008、算法种子 31（回合 0682、0683）。原始轨迹显示，这两个回合分别只跑了 42 步（4.2 s）和 26 步（2.6 s），净距 1.8 m，且重规划次数为 0（实际上两者在全部 180 个静态回合里都没触发过重规划）。结合相邻回合（0680–0688）多个轻量算法耗时同步飙升的现象（平时 0.2–0.3 ms 的 RRT-Connect 与引导 RRT 均步耗时飙至 1.8 ms 和 5.2 ms），这两次超预算更像是该时段本机 CPU 瞬时负载抖动导致的。

引导 RRT 与基础版均为 90/90，时间缩短同时包含窄门采样引导与更高速度上限两项改动，无法据此单独证明采样机制的贡献。"""
moving_notes="""六类可通行动态任务中，固定等待和自适应等待都达到 90/90 且零碰撞；永久封闭中两者各 15 次安全停等至超时，单列不计入可达成功率。前五组（横穿、迎面、追赶、短时堵门、堵门后重开）通行时间基本一致。

差距只出现在“持续堵门可绕行”组：自适应策略平均到达 26.05 s，比固定等待（25.17 s）慢约 0.88 s。虽然自适应策略通过缓存命中（平均 1.2 次）减少了重复搜索，但静止障碍离开时刻不可观测，按“已等时长两倍”估算等待代价反而推迟了换路时机。这说明机制更复杂并不保证实测更快，阈值仍有校准空间。"""
conclusion="""1. 纯局部方法（经典 APF、独立 DWA）在 U 形凹陷中全部失败；只要允许先背离终点绕向出口，脱困策略和提前规划全局路径都能打通全部 10 张 U 形图，其中全局 A* 引导用时最短。
2. 窄门中提高 DWA 障碍物权重能增大最小净距、略增通行时间，三档权重到达率均为 10/10；是否卡门取决于实际门宽与 0.5 m 评分饱和区间的关系。
3. 共享路径下 RRT-Connect 与 EXACT-MPPI 均达 90/90。对比不同控制器时，应在共同成功回合上综合看安全余量、转向平顺性和计算代价。
4. NeuPAN 安全净距最大，但 9 次超预算暴露了当前 CPU 下的实时性瓶颈；在线与自适应 RRT 在静态窄门 42008（零重规划）的各 1 次超预算，则说明非实时系统仍受主机负载抖动影响。
5. 两种在线策略都安全完成了全部可通行动态任务，但自适应策略在持续堵门组平均慢约 0.88 s，表明复杂决策和缓存需要独立实验检验。"""

def full(rows):
    S={(r['group'],r['scene'],r['method']):r for r in summarize(rows)}
    st={m:S['静态','总计',m] for m in M}
    def hr(r):return [rate(r),f"{r['collision']}/{r['n']} ({r['collision_rate']:.1%})",r['timeout'],r['other'],stat(r,'path_length_m'),stat(r,'sim_time_s'),stat(r,'min_clearance_m',3),stat(r,'decision_mean_ms',3)]
    def dyn(k,m):return S['动态',k,m]
    def crash(m):return get(rows,'random',42008,m)
    a=crash('apf')
    with trace(a) as z:
        x=z['states'];v=z['applied']; pre=max(0,len(v)-5)
        gap=clearance(x[:,:2],world(a)['rectangles'])
        braking=table('时刻（s）/位置（m）/实际 v（m·s⁻¹）/实际 ω（rad·s⁻¹）/帧末净距（m）',[[f'{(i+1)*.1:.1f}',f'({x[i+1,0]:.3f}, {x[i+1,1]:.3f})',f'{v[i,0]:.3f}',f'{v[i,1]:.3f}',f'{gap[i+1]:.4f}'] for i in range(pre,len(v))])
        identical=[]
        for m in M[1:3]:
            with trace(crash(m)) as other:identical.append(np.array_equal(x,other['states']))
    def pairtable(lst):return table('前者 → 后者/共同到达/新增到达/丢失到达/Δ时间（s）/Δ长度（m）/Δ净距（m）/Δ角加速度 RMS',lst)
    header='# 面向复杂静态与动态环境的移动机器人避障导航算法研究\n\n**具身智能与通用智能体课程期末大作业 · 题目 A**　|　IR-SIM 差速移动机器人\n\n'
    body=Path('course_methods.md').read_text(encoding='utf8')
    s=header+f"""## 摘要

本组在统一车体与运动约束下完成了 **920 个仿真回合**。基础对照中，纯局部方法 APF 和 DWA 在 30 张静态图上分别只到达 14 次和 15 次，U 形图均全败；加入沿墙和虚拟目标脱困后，APF 均提升至 28 次，加入 A* 全局引导的 DWA 达到 30/30。窄门中把 DWA 障碍权重从 0.1 提到 1.0，平均最小净距增加约 7 cm、时间增加约 0.9 s，三档均为 10/10。帮助局部方法走出凹陷的关键，是让它知道“先背离终点绕向出口”。

拓展部分在相同静态图上比较了 11 套方案：共享 RRT-Connect 路线时，几何跟踪、NeuPAN 与 EXACT-MPPI 分别到达 {rate(st['rrt_connect'])}、{rate(st['neupan'])}、{rate(st['exact_mppi'])}（NeuPAN 9 次失败均为单步决策超时，全程零碰撞）。六类可通行动态任务中，固定与自适应等待分别到达 {rate(dyn('可通行','rrt_online'))} 与 {rate(dyn('可通行','rrt_cached'))}，永久封闭单列为压力测试。全部失败和耗时记录均如实保留。

**关键词**　移动机器人，动态窗口法，人工势场，双向随机树，点云导航，动态障碍，在线重规划

[逐回合数据](data/episodes.csv) · [分组统计](data/summary.csv) · [失败明细](data/failures.csv) · [复现说明](README.md) · [课程要求核对](课程要求完成情况.md)

"""+body
    s+="""
## 8　实验设计与统计方法

### 8.1 实验环境与回合划分

正式实验基于提交 §d036511§（Windows 11，Intel Core i5-13500H，Python 3.12.15，IR-SIM 2.12.1，CPU 单线程串行、关闭渲染）。开跑前通过 77 项测试与几何验证，冻结[地图与运动规则](data/scenes.json)、[任务顺序](data/tasks.json)、[参数配置](data/parameters.json)和[源码哈希](data/code.json)，全程未更换测试图或改参数。

| 回合编号 | 内容 | 回合数 |
|---|---|---:|
| 0001–0060 | 三类静态图 × 10 张 × APF、DWA | 60 |
| 0061–0080 | 窄门 10 张 × 新增低、高两档权重（默认复用主实验） | 20 |
| 0081–0170 | 同一批 30 张图 × 三种改进方案 | 90 |
| 0171–0710 | 同一批 30 张图 × 六种拓展方案 × 三个算法种子 | 540 |
| 0711–0920 | 七类动态场景 × 五组变体 × 两种在线策略 × 三个算法种子 | 210 |

三类静态图均用种子 42000–42009（与开发调试用的 1000 系列分开）：随机图含 22 个矩形，U 形图唯一出口在背后，窄门宽 1.2–1.7 m，均预先复核可达。含随机性的方法使用算法种子 17、31、73（确定性方法每图一次），同一阶段内轮换方法顺序。注意 NeuPAN 共享路径受 RRT 种子影响，三次运行不能视为独立训练或三张新图。

### 8.2 评价口径

- 到达率和碰撞率均以全部回合为分母；超时含满 120 s 与停滞超时，规划失败、初始规划超 5 s、单步决策超 1 s 单独计入“其他失败”（超预算步骤计时但不执行）。
- 路径长、完成时间和效率（起终点直线距离 ÷ 实际路径长，因目标圆提前停止可略超 1）仅统计成功回合。
- 最小净距和决策耗时包含失败回合。跨图统计时先对同图不同种子取均值，再算跨图均值 ± 样本标准差，避免把同图多种子当成独立地图。
- 100 ms 为控制周期参考值，1000 ms 为单步硬预算；JAX 编译预热单列，配对表只在同图同种子且双方均成功的回合上计算“后者减前者”。

## 9　课程基础实验

### 9.1 到达、安全与效率

"""
    cols='到达/碰撞/超时/其他失败/长度（m）/时间（s）/净距（m）/决策（ms）'
    s+=table('场景/算法/'+cols,[[cn[k],lab[m],*hr(S['静态',k,m])] for k in K for m in ['apf','dwa']])
    s+="""
![基础及改进轨迹](figures/baseline/paths.png)

随机图中 APF 和 DWA 都只到达 5 张（且不完全重合），U 形图全部失败，窄门 DWA 多到达 1 次。仅看成功回合均值会掩盖难图上的失败代价。

### 9.2 三档障碍权重
"""
    s+=table('权重/'+cols,[[w,*hr(S['权重',w,'dwa'])] for w in ['0.1','0.4','1.0']])
    s+="""
![参数对照](figures/baseline/weights.png)

权重从 0.1 升至 1.0 后，平均最小净距由 0.384 m 增至 0.454 m，平均时间由约 16.3 s 增至 17.2 s，三档均达 10/10 且未触发紧急制动回退。这批门宽扣除车体直径后仍有 0.8–1.3 m 裕量，且障碍分在 0.5 m 已封顶，所以尚未卡门。如果门宽进一步收窄、使门内净距落入 0.5 m 敏感区间，过高的障碍权重就会压过航向与速度得分，让机器人宁愿在门外减速徘徊也不敢穿门。

### 9.3 改进前后配对
"""
    s+=pairtable([pair(rows,a,b,random=False) for a,b in [('apf','dwa'),('apf','apf_escape'),('apf','apf_virtual'),('apf_escape','apf_virtual'),('dwa','astar_dwa')]])
    s+="""
两类 APF 脱困改进都打通了全部 10 张 U 形图，沿墙版平均 69.4 s、虚拟目标版 51.4 s，原因在于两者都允许先背离终点；而给同一 DWA 接上 A* 全局路点后，U 形图从 0/10 升至 10/10 且平均只需 23.0 s。DWA 预测时域/路径偏离代价和 APF 50 张随机图测试详见附录 A.1–A.2。

## 10　全部算法静态结果

### 10.1 综合结果
"""
    s+=table('算法/'+cols,[[lab[m],*hr(st[m])] for m in M])
    s+=table('算法/随机到达/U 形到达/窄门到达/成功地图数/地图到达率标准差/效率/速度均值（m·s⁻¹）/角速度 RMS/角加速度 RMS',[[lab[m],*[rate(S['静态',k,m]) for k in K],st[m].get('success_maps',0),f"{st[m]['success_sd']:.1%}",stat(st[m],'efficiency',3),stat(st[m],'v_mean'),stat(st[m],'w_rms'),stat(st[m],'alpha_rms')] for m in M])
    s+="""
![到达与耗时](figures/comparison/overview.png)

![时间与净距分布](figures/comparison/distribution.png)

![安全与效率](figures/comparison/tradeoff.png)

### 10.2 计算代价
"""
    s+=table('算法/规划与构造（ms）/单独预热（ms）/全步均值（ms）/回合 P95（ms）/最慢单步（ms）/决策超预算回合',[[lab[m],stat(st[m],'global_planning_ms'),val(st[m],'backend_setup_ms'),f"{st[m]['step_weighted_ms']:.3f}",stat(st[m],'p95_ms',3),f"{max(r['decision_max_ms'] for r in rows if r['method']==m and r['phase'] not in ('weight','moving')):.2f}",sum(r['method']==m and r['failure_reason']=='decision_budget' and r['phase']!='moving' for r in rows)] for m in M])
    s+="""
### 10.3 共享参考线与系统改进

![共享全局路径](figures/comparison/reference.png)

"""
    s+=pairtable([pair(rows,a,b) for a,b in [('rrt_connect','rrt_guided'),('rrt_connect','neupan'),('rrt_connect','exact_mppi'),('neupan','exact_mppi'),('rrt_online','rrt_cached')]])
    s+='\n'+static_notes+'\n\n针对 RRT 偏置双门/三门低预算测试与采样限速拆解，以及点云无全局路径对照、EXACT-MPPI 圆形优化链与 1 m/s 同速对比，详见附录 A.3–A.4。\n'
    s+="""
## 11　动态避障与堵门

### 11.1 运动规则

每类动态场景含 5 个变体（$i=0,1,2,3,4$，种子 43000–43004），机器人从 (2,10) 驶向 (18,10)。开放场地圆障碍半径 0.30 m，偏移依次为 −0.68、−0.32、0.06、0.32、0.68 m，速率 $u=0.4+0.05i$（m/s），不响应机器人。

| 类别 | 初始位置 | 速度或动作 |
|---|---|---|
| 横穿 | $(10,10-8.4u+偏移)$ | $(0,u)$ |
| 迎面 | $(16,10+偏移)$ | $(-u,0)$ |
| 追赶 | $(6,10+偏移)$ | $(u-0.05,0)$ |
| 堵门 | $(9.2,10-vt_s)$ | $(0,v)$，在 $t_s$ 时刻停在门前 |

堵门障碍半径 0.37 m，$v=(-1)^i(0.425+0.05i)$，$t_s=5.7+0.1i$ s，中央门宽 $1.12+0.04i$ m。“短时堵门”和“持续堵门可绕行”留有侧面出口（前者停 $0.6+0.1i$ s 后离开，后者常停）；“堵门后重开”和“永久封闭”无侧出口（前者停 $6+i$ s 后离开，后者常封）。因同时改变了多因素，这组实验作压力测试用，不单独归因于速度变化。

### 11.2 配对结果

"""
    s+=table('场景/策略/到达/碰撞数/超时数/时间（s）/动态净距（m）/等待（s）/尝试次数/采纳次数/缓存命中',[[cn.get(k,k),lab[m],rate(g),g['collision'],g['timeout'],stat(g,'sim_time_s'),stat(g,'min_dynamic_clearance_m',3),stat(g,'wait_s'),stat(g,'replan_attempts'),stat(g,'replan_successes'),val(g,'cache_hits')] for k in D+['可通行'] for m in M[7:9] for g in [dyn(k,m)]])
    s+=pairtable([pair(rows,'rrt_online','rrt_cached',D[:-1])])
    s+="""
![动态对照](figures/dynamic/pairs.png)

表中“等待”含制动让行步，“尝试次数”含失败与暂缓切换，“采纳次数”指实际换路，“缓存命中”表示跳过重复搜索。

![等待时序](figures/dynamic/timeline.png)

![绕行分帧](figures/dynamic/snapshots.png)
"""
    for m in M[7:9]:
        r=get(rows,'door_detour',43000,m,17)
        with trace(r) as z:
            steps=[round(float(x)*.1,1) for x in z['replan_steps']]
            outcome='顺利到达' if not r['failure_reason'] else f"因 {r['failure_reason']} 终止"
            s+=f"\n实例 43000（种子 17）中，**{lab[m]}** 等待 {r['wait_s']:.1f} s，在 {steps} s 尝试重规划并采纳 {r['replan_successes']} 条新路线，{r['sim_time_s']:.1f} s 结束（{outcome}）。\n"
            if 'cost_choices' in z and len(z['cost_choices']):
                step,w,d,take=z['cost_choices'][0]
                s+=f"\n首次比较在 {step*.1:.1f} s：等待代价 {w:.2f} s，绕行代价 {d:.2f} s，{'立即采纳' if take else '暂缓采纳'}。\n"
    s+='\n'+moving_notes+'\n\n无重规划基线对照、双障碍横穿以及 §rrt_cost§ / §rrt_cached§ 缓存三方消融详见附录 A.3。\n'
    s+=f"""
## 12　从失败轨迹定位原因

### 12.1 U 形图 42000

![局部困境](figures/failures/stall.png)

APF（回合 {get(rows,'u_shape',42000,'apf')['job']}）走了 4.75 m 后停滞，超时仍距终点 6.32 m；DWA 走了 2.26 m 后停滞，仍距终点 6.25 m。两者顶在挡墙前，都看不到“先退到背后出口”的长远收益。同一张图上，沿墙 APF、虚拟目标 APF 和 A* + DWA 分别用时 70.0 s、51.3 s、23.0 s 到达。

### 12.2 随机图 42008 的碰撞

三种 APF 在随机图 42008 均发生碰撞（回合 0017、0106、0107），下表为经典 APF 碰撞前最后五步的速度与净距。

"""+braking
    s+=('这三个回合的位姿序列逐项完全相同。' if all(identical) else '三条轨迹终点相近，过程仍需分别检查。')+'脱困模块要等停滞或绕圈后才触发，替代不了每步前的制动安全校验。后续可在可达速度窗口下加入制动检查并用新图验证。此外，沿墙版在随机 42004 超时，虚拟目标版在窄门 42008 超时。\n'
    s+="""
### 12.3 计算超预算

共享路径组随机图 42000、种子 17（回合 0172）中，NeuPAN 运行 280 步后单步耗时约 1080.46 ms，超过 1000 ms 硬预算（当时距终点仅 1.35 m），该步未送入仿真，回合按计算失败终止。下表列出全部 11 次超预算记录：

"""+table("回合/算法/场景/地图种子/算法种子/已执行步数/最慢单步（ms）",[[r["job"],r["method"],r["scene"],r["seed"],r["algorithm_seed"],r["steps"],round(r["decision_max_ms"],2)] for r in rows if r["failure_reason"]=="decision_budget"])+"""
NeuPAN 的 9 次超预算源于其自身在当前 CPU 上的优化开销较高；在线 RRT（0682）与自适应 RRT（0683）发生在窄门 42008、种子 31，两回合重规划次数均为 0，正处于相邻回合（0680–0688）主机负载波动时段。全部 11 次均按既定标准保留在失败分母内。

## 13　结论、局限与课程建议

### 13.1 主要结论

"""+conclusion+"""

### 13.2 实验局限

测试地图均为程序生成的轴对齐矩形，无定位漂移与真实测距噪声；动态场景仅有单个按固定规则运动的圆障碍，未覆盖多行人交互与传感器延迟。每类静态图 10 张、动态每类 5 个实例，多种子不能扩大独立地图数；桌面 CPU 耗时也不能直接外推到嵌入式硬件。

### 13.3 对课程的建议

建议统一控制周期和计算预算的报告方式，同时提供门宽分级的公共测试图。

## 14　来源、参考文献与成员贡献

### 14.1 开源复用与本组实现

| 模块 | 复用来源 | 本组工作 |
|---|---|---|
| 仿真 | [IR-SIM](https://github.com/hanruihua/ir-sim) 2.12.1 | 统一场景、运动接口、动态障碍调度、碰撞检测与记录 |
| APF | [Khatib 1986](https://doi.org/10.1177/027836498600500106)、[Koren 与 Borenstein 1991](https://doi.org/10.1109/ROBOT.1991.131810) | 自行实现逐矩形斥力、停滞识别、沿墙与虚拟目标脱困 |
| DWA | [PythonRobotics 参考](https://atsushisakai.github.io/PythonRobotics/modules/5_path_planning/dynamic_window_approach/dynamic_window_approach.html) | 自行实现批量预测、制动检查、路径评分及 A* 接入 |
| RRT | [Kuffner 与 LaValle 2000](https://kuffner.org/james/plan/index.php)、[Coulter 1992](https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm) | **未复用外部仓库**；自行编写双树、窄门引导、Pure Pursuit、动态预测与重规划缓存 |
| NeuPAN | [上游 d225c38](https://github.com/hanruihua/NeuPAN/tree/d225c3862654ade30ccd19455997f615a689a670) | §robot.patch§、圆形车体 DUNE 权重与适配 |
| EXACT-MPPI | [上游 fcd3989](https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e) | §circle.patch§、解析圆形距离与配对采样 |

除 NeuPAN 与 EXACT-MPPI 依赖上游仓库并按 GPLv3 许可打补丁外，其余环境、评测、复核与规划控制代码均由本组自行编写，详见[源码复用说明](reproduction/SOURCES.md)和[点云环境](reproduction/POINT_CLOUD.md)。

### 14.2 参考文献与主要开源来源

1. **IR-SIM**：Han, R. et al., *IR-SIM* (v2.12.1), https://github.com/hanruihua/ir-sim
2. **PythonRobotics**：Sakai, A. et al., *Dynamic Window Approach* & *Potential Field Planning*, https://atsushisakai.github.io/PythonRobotics/modules/5_path_planning/dynamic_window_approach/dynamic_window_approach.html ；https://github.com/AtsushiSakai/PythonRobotics/blob/master/PathPlanning/PotentialFieldPlanning/potential_field_planning.py
3. **Khatib (1986)**：*Real-Time Obstacle Avoidance for Manipulators and Mobile Robots*. IJRR, 5(1), 90–98. https://doi.org/10.1177/027836498600500106
4. **Koren & Borenstein (1991)**：*Potential Field Methods and Their Inherent Limitations for Mobile Robot Navigation*. IEEE ICRA, 1398–1404. https://doi.org/10.1109/ROBOT.1991.131810
5. **Kong et al. (2019)**（沿墙脱困参考）：https://doi.org/10.1007/978-3-030-27529-7_28
6. **Kim et al. (2025)**（重访与切换参考）：arXiv:2409.10332. https://arxiv.org/abs/2409.10332
7. **黄锋等 (2025)**（虚拟子目标参考）：《机器人》. https://doi.org/10.13973/j.cnki.robot.240209
8. **Kuffner & LaValle (2000)**：*RRT-Connect: An Efficient Approach to Single-Query Path Planning*. IEEE ICRA, 995–1001. https://kuffner.org/james/plan/index.php
9. **Coulter (1992)**：*Implementation of the Pure Pursuit Path Tracking Algorithm*. CMU-RI-TR-92-01. https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm
10. **NeuPAN**：Han, R. et al. (2025). IEEE Transactions on Robotics. https://ieeexplore.ieee.org/abstract/document/10938329/ （上游提交 §d225c38§：https://github.com/hanruihua/NeuPAN/tree/d225c3862654ade30ccd19455997f615a689a670 ）
11. **EXACT-MPPI**：arXiv:2605.29663. https://arxiv.org/abs/2605.29663 （上游提交 §fcd3989§：https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e ）

### 14.3 个人贡献、协作复核与 AI 使用说明

| 成员 | 负责方向 | 核心代码与文档文件 | 承担的实验与分析成果 | 协作与复核情况 |
|---|---|---|---|---|
| 蒋锦豪 | DWA 模块 | §navlab/methods/dwa/§、§astar_dwa/§、§DWA§ 分支脚本 | DWA 预测/制动检查/A* 引导、窄门权重实验、预测时域与偏离代价分析（附录 A.1） | 分支自测与验证后合入主线，参与口径核对 |
| 石禾言 | APF 模块 | §navlab/methods/apf/§、§apf_escape/§、§apf_virtual/§、§APF§ 分支脚本 | APF 复现、停滞检测、沿墙与虚拟目标脱困、50 张随机图测试与碰撞回放（附录 A.2） | 分支自测与碰撞复核后合入主线，参与失败分析 |
| 肖健 | 点云导航模块 | §navlab/methods/neupan/§、§exact_mppi/§、§_lidar.py§、§_point_cloud.py§、§robot.patch§、§circle.patch§、§POINT_CLOUD.md§ | NeuPAN 圆形适配与 DUNE 权重、EXACT-MPPI 优化、CPU/GPU 延迟及 1 m/s 同速对照（附录 A.4） | 完成点云验证后合入主线，核对共享路径公平性 |
| 徐贤天 | 整体架构、RRT 与动态避障 | §navlab/environment/§、§navlab/evaluation/§、§navlab/methods/rrt_*§、§run.py§、§course_*.py§、§course_methods.md§ | 项目重构与分支合并、双向 RRT 与窄门引导、动态预测与堵门重规划、偏置窄门与缓存消融（附录 A.3）、920 回合评测与报告整合 | 统一接口规范、组织合并复核与全量 Shapely 审计 |

**协作与复核**：统一接口后由各成员在功能分支完成实现、测试与专项消融，经复核合入主线 §d036511§，再冻结运行 920 回合正式实验并做独立几何审计。

**AI 辅助范围**：代码整合、实验脚本、数据复核、作图及报告初稿整理阶段使用了 AI 辅助。提交前请四位成员分别核对自己负责的源码、数据与结论。

## 附录 A　各方向专项消融与压力测试汇总

> **口径说明**：以下实验在各方向历史分支、独立种子（及部分服务器 Xeon CPU / RTX 4090 D 环境）下完成，用于补足正文未能单独拆解的机制问题，**不与正文 920 回合主表混用**。完整原始数据保存在对应分支。

### A.1 DWA 预测时域与路径偏离代价

来源：§DWA§ 分支（§2c66694§），负责人：蒋锦豪。控制周期 0.1 s，零碰撞。

| 预测时域（种子 3000–3009，各 10 图） | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| 随机障碍 · 基础 DWA 到达率 | 0/10 | 2/10 | 4/10 | 4/10 | 6/10 |
| U 形障碍 · 基础 DWA 到达率 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| U 形障碍 · A* 引导到达 / 均时（s） | 10/10 (19.92) | 10/10 (20.15) | 10/10 (20.65) | 10/10 (22.34) | 10/10 (31.28) |
| 狭窄通道 · 基础 DWA 到达 / 均时（s） | 10/10 (16.04) | 10/10 (16.20) | 10/10 (16.26) | 10/10 (16.54) | 10/10 (17.76) |

基础 DWA 就算拉长到 5 s 在 U 形图仍是 **0/50**，加 A* 路点后为 **50/50**；过长时域（5 s）反而把 U 形通行拖慢 8.94 s。

| 偏离代价（种子 2000–2009，$\\lambda=0.05\\text{ m}^{-1}$） | 仅路点（$\\lambda=0$） | 终点代价 | 均值代价 | 最大值代价 |
|---|---|---|---|---|
| 随机图：到达 / 均时（s）/ 均偏离（m） | 10/10 / 24.63 / 0.158 | 10/10 / 25.36 / 0.176 | 10/10 / **24.53** / **0.124** | 10/10 / 25.30 / 0.162 |
| U 形图：到达 / 均时（s）/ 均偏离（m） | 10/10 / 22.42 / 0.543 | 10/10 / 22.23 / 0.545 | 10/10 / 22.72 / 0.531 | 10/10 / **21.64** / **0.530** |

随机图中均值代价在 10/10 张图上降低了偏离；U 形图中最大值代价在 10/10 张图上快于仅路点组。

### A.2 APF 扩展稳定性与单因素敏感性

来源：§APF§ 分支（§0ca922d§），负责人：石禾言。

| 测试批次 | 经典 APF | 沿墙 APF | 虚拟目标 APF | 备注 |
|---|---:|---:|---:|---|
| 开发基准 30 图（1000–1009） | 14/30 (46.7%) | 30/30 (100.0%) | 30/30 (100.0%) | U 形均时：沿墙 70.12 s，虚拟目标 51.49 s |
| 扩展随机图 50 张（2000–2049） | — | 49/50 (98.0%) | 50/50 (100.0%) | 沿墙版唯一失败为切回经典 APF 后碰撞 |

50 张新随机图上沿墙版唯一碰撞与正文 §12.2 互证。该分支脚本另含窄门斥力系数（$k_r=1,3,9$）与沿墙速度（0.35 vs 1.0 m/s）的单因素复现入口。

### A.3 RRT 偏置窄门、限速拆解与动态缓存消融

来源：§feature/rrt-connect§ 分支（§66e1413§ / §cab01a1§ / §4fb0db2§ / §128598b§），负责人：徐贤天。

**（1）偏置窄门与低预算闭环（200 次迭代，门宽 0.90 m）**

| 场景 | 无窄门引导 | 原 15% 偏置 | §rrt_adaptive§ | §rrt_guided§ |
|---|---:|---:|---:|---:|
| 单门（10 图 × 3 种子） | 4/30 | 22/30 | 30/30 | — |
| 双门（10 图 × 3 种子） | 0/30 | 0/30 | 27/30（均 138.2 轮） | **30/30**（均 33.0 轮） |
| 三门（10 图 × 3 种子） | — | — | 0/30 | **30/30**（均 45.2 轮） |
| 另测三门（15 图 × 1 种子） | — | — | 0/15 | **15/15**（均 55.3 轮） |

**（2）同路径提速与限速拆解（4000–4009，30 图全部到达）**

| 控制方式 | 成功时间（s） | 平均峰值 $\\lvert v\\omega\\rvert$（m/s²） | 单步均值（ms） |
|---|---:|---:|---:|
| 原版 Pure Pursuit（0.8 m/s） | 25.92 ± 5.30 | 0.382 | 0.041 |
| 仅提高上限（1.0 m/s） | **21.01 ± 4.26** | 0.588 | 0.040 |
| 同路线自适应限速 | 21.54 ± 4.53 | 0.457 | 0.112 |
| 改进采样 + 自适应限速 | 21.62 ± 4.70 | 0.458 | 0.107 |

提速主要来自上限放开到 1.0 m/s；自适应限速只慢约 0.53 s，却把峰值横向加速度从 0.588 压回到 0.457 m/s²。

**（3）动态补充对照**

- **动态时间缓冲**（0 → 0.12）：单障碍 30 回合最小动态净距 0.140 → 0.227 m；**双障碍反向横穿**（15/15）净距 0.070 → 0.156 m（18.26 → 18.35 s）。
- **无重规划基线**：持续堵门 §door_detour§（9100–9104）中仅预测不重规划为 **0/5**，§rrt_online§ 为 **5/5**（28.28 s）。
- **缓存三方消融**（新混合图 37680–37699，各 40/40 零碰撞）：

| 策略 | 到达时间（s） | 净距（m） | 实际在线搜索 | 换路 |
|---|---:|---:|---:|---:|
| §rrt_online§ | **27.855** | 0.228 | 34 | 34 |
| §rrt_cost§（无缓存） | 29.210 | 0.232 | 131 | 34 |
| §rrt_cached§（带缓存） | 29.140 | **0.234** | **44**（另复用 48 次） | 34 |

缓存把实际搜索次数较 §rrt_cost§ 减少了 **66.4%**，但未缩短到达时间。

### A.4 点云无全局引导对照、圆形优化链与同速对比

来源：§feature/neupan§ 分支（§5592d32§），负责人：肖健。

- **无全局引导对照**（U 形图 1000–1009）：直线参考下 NeuPAN 与 EXACT-MPPI 均为 **0/10**，接上 RRT-Connect 路线后均为 **10/10**，说明两者仍是局部控制器。
- **圆形几何与配对采样优化**（Xeon Gold 6530 / RTX 4090 D）：外包十六边形改解析圆后，服务器 CPU 均值/P95 从 **94.80 / 100.48 ms** 降至 **3.08 / 4.02 ms**（GPU：7.98 / 8.66 → 7.91 / 8.61 ms）；30 图 CPU 消融中角速度总变化量从基础圆形 128×30 的 24.74 rad/s 降至配对 512×15 的 **3.80 rad/s**。
- **1 m/s 同速对照**（720 回合，原 30 图 × 5 种子 + 新 30 图 × 3 种子，均 240/240 零碰撞）：

| 同路径控制器 | 回合数 | 平均通行时间（s） | 原图 / 新图单步 P95（ms） |
|---|---:|---:|---:|
| Pure Pursuit（1 m/s） | 240 | **20.61** | 0.10 / 0.09 |
| EXACT-MPPI 旧配对版（512×15） | 240 | 22.03 | 5.22 / 5.20 |
| EXACT-MPPI 提速配对版（1024×15） | 240 | 20.69 | 6.36 / 6.26 |

提速配对版与 1 m/s Pure Pursuit 时间几乎打平，并在 **225/240** 组角加速度 RMS 更低、**217/240** 组净距更大。固定 RRT 路径换 5 个 MPPI 种子（45 回合），同图时间极差 ≤ 0.1 s、净距极差 ≤ 6.3 mm。

## 附录 B　数据与复现入口

- [完整参数表](data/parameters.json)与[计算环境信息](data/environment.json)
- [同图同种子共同成功配对表](data/paired.csv)与[全部失败明细](data/failures.csv)
- [原始轨迹与场景](原始轨迹与场景.zip)（回合编号对应四位数字目录）
- [实验结果汇总](实验结果汇总.xlsx)与[课程要求完成情况](课程要求完成情况.md)
"""
    # Keep the team's manually revised long report intact on regeneration.
    (Path('tmp/course')/'报告自动初稿.md').write_text(s.replace('§',chr(96)),encoding='utf8')

def detailed_pairs(rows):
    result=[]
    for m1,m2,kinds,randomized in [('apf','dwa',K,False),('apf','apf_escape',K,False),('apf','apf_virtual',K,False),('apf_escape','apf_virtual',K,False),('dwa','astar_dwa',K,False),('rrt_connect','rrt_guided',K,True),('rrt_connect','neupan',K,True),('rrt_connect','exact_mppi',K,True),('neupan','exact_mppi',K,True),('rrt_online','rrt_cached',K+D,True)]:
        for k in kinds:
            for n in (range(42000,42010) if k in K else range(43000,43005)):
                for seed in ([17,31,73] if randomized else [None]):
                    a,b=(get(rows,k,n,m,seed) for m in [m1,m2])
                    both=a['success'] and b['success']
                    d=dict(scene=k,map_seed=n,algorithm_seed=seed,method_a=m1,method_b=m2,job_a=a['job'],job_b=b['job'],ok_a=a['success'],ok_b=b['success'],both=both)
                    for f in ['sim_time_s','path_length_m','min_clearance_m','alpha_rms']:
                        d['diff_b_a_'+f]=b[f]-a[f] if both else ''
                    result.append(d)
    emit(data/'paired.csv',result)
def snapshot(rows):
    s=summarize(rows)
    Path('tmp/course').mkdir(parents=True,exist_ok=True)
    (Path('tmp/course')/'book.json').write_text(json.dumps(dict(rows=rows,summary=s),ensure_ascii=False,allow_nan=False),encoding='utf8')
    for r in s:
        if r['scene']=='总计' or r['group']=='动态':
            print(r['scene'],r['method'],r['success'],r['collision'],r['timeout'],r['other'],*[val(r,f,3) for f in ('path_length_m','sim_time_s','min_clearance_m','decision_mean_ms','alpha_rms','wait_s','replan_attempts','cache_hits')])
def pack():
    folder=root/'reproduction'
    folder.mkdir(exist_ok=True,parents=True)
    for name in ['course_run.py','course_audit.py','course_report.py','course_figures.py','course_video.py','course_pdf.py','course_methods.md','POINT_CLOUD.md','SOURCES.md']:
        shutil.copyfile(name,folder/Path(name).name)
    # The logs, workbook generator and source snapshot belong to the frozen run.
    # Never replace them with files from a newer working tree.
    for name in ['workbook.mjs','preflight.log','progress.log','source.zip']:
        if not (folder/name).is_file():
            raise FileNotFoundError(folder/name)
    with zipfile.ZipFile(folder/'source.zip') as z:
        assert z.testzip() is None
        for path,digest in readjson(data/'code.json').items():
            assert hashlib.sha256(z.read(path.replace(chr(92),'/'))).hexdigest()==digest,path
    from course_pdf import main as make_pdf
    make_pdf()
    archive = root/'原始轨迹与场景.zip'
    # Validate the frozen archive without replacing it with an incomplete run.
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        if z.testzip() is not None or sum(n.endswith('/row.json') for n in names) != 920:
            raise ValueError('Incomplete trajectory archive')
        for i in range(1,921):
            name = f'{i:04d}/row.json'
            row = json.loads(z.read(name))
            trace_name = f"{i:04d}/{row['trace_id']}.npz"
            if trace_name not in names or row['job'] != f'{i:04d}':
                raise ValueError(name)
        if raw.exists():
            for name in names:
                if (raw/name).read_bytes() != z.read(name):
                    raise ValueError(f'Frozen trajectory differs from local copy: {name}')
    for p in root.glob('*.md'):
        for href in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if '://' not in href:assert (root/href).is_file(),href
    files=[p for p in sorted(root.rglob('*')) if p.is_file() and raw not in p.parents and p.name!='SHA256SUMS.txt']
    (root/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(root).as_posix()+'\n' for p in files),encoding='utf8')
    with zipfile.ZipFile('output/course_final.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files+[root/'SHA256SUMS.txt']:z.write(p,p.relative_to(root.parent))
    with zipfile.ZipFile('output/course_final.zip') as z:assert z.testzip() is None
    print('archive and local links verified',len(files))
if __name__=='__main__':
    if 'pack' in sys.argv:pack()
    else:
        rows=audit()
        detailed_pairs(rows)
        snapshot(rows)
        if 'plots' in sys.argv:figures(rows)
        if 'report' in sys.argv:full(rows)
