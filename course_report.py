"""Create the Chinese report and course handoff from the verified ledger."""
from course_figures import *
import shutil,zipfile,re,subprocess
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

static_notes="""本轮共享路线组中，EXACT-MPPI 和几何跟踪都达到 90/90，点云方法增加了局部优化开销。EXACT-MPPI 使用更积极的巡航候选和 1 m/s 速度范围，RRT-Connect 基础跟踪的名义巡航为 0.8 m/s，完成时间差同时反映配置差异。相同路径并不意味着相同控制目标。NeuPAN 到达 81/90，其余 9 次是单步决策超预算，全部没有碰撞。它的净距较大，但本机 CPU 下平均决策耗时超过 100 ms 控制周期，尾部还会超过 1 s，因此不能把无碰撞解读为已经满足实时控制要求。

在线和自适应 RRT 在静态场景各到达 89/90，两者在同一张随机图、同一算法种子下分别出现一次决策超预算。失败步包含静态停滞触发的在线搜索，单次决策覆盖完整重规划。只看常规 DWA 周期的平均值会遗漏此项风险。

引导 RRT 的到达率与基础版均为 90/90，时间差同时包含曲率限速、净距限速与更高速度上限。不能据此单独验证窄门采样的因果收益。若课程答辩需要回答采样机制，应追加固定跟踪器和相同速度上限的独立消融，而本轮冻结的正式成绩保持原样。"""
moving_notes="""可通行的六类任务中，两种在线策略均为 90/90 且没有碰撞。永久封门中两者各 15 次安全停等至超时，不能纳入可达任务成功率。短时堵门、横穿、迎面、追赶和重新开放组的通行时间基本一致。

持续堵门且可绕行组，自适应策略平均到达时间 26.05 s，固定策略为 25.17 s，自适应策略慢约 0.88 s。其平均重规划尝试为 2.2 次，固定策略为 1.0 次，自适应策略平均缓存命中 1.2 次。候选复用确实减少了重复搜索，但等待代价估计仍会推迟采纳路线。缓存收益没有转化为这组场景的更快到达。

因此，本次独立测试支持两者的安全到达能力，并不支持自适应策略总体更优。静止障碍离开时刻不可观测，时间代价代理与实际停车时长可能不一致，策略还有较大的校准空间。"""
conclusion="""1. 经典局部方法在 U 形凹陷中均失败。允许暂时背离目标的脱困策略解决全部 U 形图，已知地图的 A* 引导也显著改善到达表现。
2. 高障碍权重提高了本组窄门中的净距，通行时间相应增加，到达率未变。参数的收益应与几何尺度一起解释。
3. RRT-Connect、引导 RRT 与 EXACT-MPPI 均完成 90/90 静态回合。点云优化的平滑性、净距和计算成本应在共同成功回合内比较，不能仅用一个成功率排序。
4. NeuPAN 获得较大净距，但九次预算失败暴露了当前 CPU 实时性的限制。在线 RRT 的低频全局搜索同样可能造成尾部延迟。
5. 固定和自适应等待均安全完成全部可通行动态任务。自适应策略在持续堵门组平均慢约 0.88 s，说明更复杂的决策和缓存需要独立实验验证，不能因机制更丰富就预设更好的成绩。"""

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
    header='# 面向复杂静态与动态环境的移动机器人避障导航算法研究\n\n**具身智能与通用智能体课程期末大作业 · 题目 A**　|　IR-SIM 差速移动机器人　|　小组审阅稿\n\n'
    body=Path('course_methods.md').read_text(encoding='utf8')
    s=header+f"""## 摘要

本组在相同车体与运动约束下完成 **920 个仿真回合**。基础对照中，经典 APF 在 30 张地图上到达 14 次，DWA 到达 15 次，两者在 10 张 U 形图上均未到达。沿墙和虚拟目标策略分别把 APF 到达次数提高到 28 次，A* 引导 DWA 达到 30 次。窄门中把障碍权重从 0.1 提高到 1.0，平均最小净距增加约 7 cm，平均通行时间增加约 0.9 s，三档到达率相同。大幅改善局部困境的关键是为机器人提供离开凹陷的方向。

拓展部分在相同静态地图上比较 11 个系统。共享全局路线的 RRT-Connect、NeuPAN 与 EXACT-MPPI 分别到达 {rate(st['rrt_connect'])}、{rate(st['neupan'])}、{rate(st['exact_mppi'])}。在可通行动态任务上，固定和自适应等待分别到达 {rate(dyn('可通行','rrt_online'))}、{rate(dyn('可通行','rrt_cached'))}。永久封闭单列为不可达压力测试。报告保留碰撞、停滞和超预算记录，区分实际运行耗时和机器人仿真时间。

**关键词**　移动机器人，动态窗口法，人工势场，双向随机树，点云导航，动态障碍，在线重规划

[逐回合数据](data/episodes.csv) · [分组统计](data/summary.csv) · [失败明细](data/failures.csv) · [复现说明](README.md) · [课程要求核对](课程要求完成情况.md)

"""+body
    s+="""
## 8　实验设计与统计方法

### 8.1 实验顺序与样本独立性

以 §d036511§ 为算法版本。Windows 11、Intel Core i5-13500H、Python 3.12.15、IR-SIM 2.12.1，CPU 模式。串行运行，关闭渲染，限制 OMP、MKL 和 OpenBLAS 线程数为 1。正式实验前通过 77 项单元及集成测试和几何验证。冻结[地图与运动规则](data/scenes.json)、[任务顺序](data/tasks.json)、[参数](data/parameters.json)和[源码散列](data/code.json)。没有根据最终成绩更换测试图或调整参数。

| 回合编号 | 内容 | 回合数 |
|---|---|---:|
| 0001–0060 | 三类图 × 10 张 × APF、DWA | 60 |
| 0061–0080 | 窄门 10 张 × 新增低、高权重，默认值复用 | 20 |
| 0081–0170 | 同一批 30 张 × 三种改进 | 90 |
| 0171–0710 | 同一批 30 张 × 六种拓展 × 三种算法种子 | 540 |
| 0711–0920 | 七类动态情形 × 五组运动规则 × 两种在线策略 × 三个种子 | 210 |

静态三类各使用 42000–42009，区别于开发阶段的 1000 系列。随机图放置 22 个矩形，起点 (2,2)、终点 (18,18)，通过连通性检查后固定。U 形图由三面墙构成，机器人从内部向上出发，唯一出口在背后。窄门宽 1.2–1.7 m，位于横贯场地的墙上。所有 30 张图在实验前都用考虑车体半径的路径复核可达性。基础算法不使用验证路径。

随机规划使用 17、31、73 三个种子，确定性方法每图一次。同一阶段轮换方法顺序，基础组与各扩展组按阶段执行。每回合独立保存地图、配置、动作、位姿和耗时。NeuPAN 的共享路径受 RRT 种子影响，三次运行不能解释为独立训练或三张新地图。

### 8.2 评价口径

- 到达率和碰撞率均用全部尝试作分母。超时包括持续运行至上限与末段停滞。规划失败、初始规划超 5 s、单次决策超 1 s 单独计入其他失败。超预算决策计时但不执行。
- 路径长为实际位姿的相邻欧氏距离之和。完成时间等于执行步数乘 0.1 s。长度、完成时间、运动平滑度和效率只计成功回合，效率为起终点中心直线距离除以实际路径长。允许在目标圆内提前停止，故比值可能略高于 1。
- 最小净距和决策耗时包含失败。按地图先对该图适用的算法种子取均值，再跨图报告均值 ± 样本标准差，缺少成功样本用“—”。成功回合数和至少成功一次的地图数均给出。到达率分母是回合数，标准差描述地图间变异，不将同一图的多种子视为独立地图。
- P95 先在每回合决策时间内求分位数再按图平均。另列总决策耗时除以全部决策步数的均值和实际最慢一步。全局规划列包含控制器构造，在线重规划计入执行该操作的决策步。JAX 预热另计。计算时间受系统负载影响，100 ms 是控制周期参考值，1000 ms 才是实验硬预算。
- 角速度 RMS 以实际角速度的平方均值开方。角加速度由实际角速度差分除以 0.1 s，初始速度为零。配对表只在相同地图、相同种子且两者都成功的回合比较运动指标，差值为后者减前者。

## 9　课程基础实验

### 9.1 到达、安全与效率

"""
    cols='到达/碰撞/超时/其他失败/长度（m）/时间（s）/净距（m）/决策（ms）'
    s+=table('场景/算法/'+cols,[[cn[k],lab[m],*hr(S['静态',k,m])] for k in K for m in ['apf','dwa']])
    s+="""
![基础及改进轨迹](figures/baseline/paths.png)

基础方法在随机图上都只到达 5 张，但到达的地图未必完全相同。U 形图上两者全部失败，窄门中 DWA 多到达 1 次。若单看成功样本的平均时间，容易低估失败较多的方法在难图上的代价。

### 9.2 三档障碍权重
"""
    s+=table('权重/'+cols,[[w,*hr(S['权重',w,'dwa'])] for w in ['0.1','0.4','1.0']])
    s+="""
![参数对照](figures/baseline/weights.png)

最低权重到最高权重的平均最小净距由 0.384 m 增至 0.454 m，平均完成时间由约 16.3 s 增至 17.2 s。三档均为 10/10，到达率没有发生变化。这里的物理门宽扣除直径后仍有 0.8–1.3 m，总体留有余量。三档都没有触发空候选回退。障碍分在 0.5 m 饱和，提高权重主要改变靠近门边时的候选排序。本组数据不足以断言高权重必然导致卡门。

### 9.3 改进前后配对
"""
    s+=pairtable([pair(rows,a,b,random=False) for a,b in [('apf','dwa'),('apf','apf_escape'),('apf','apf_virtual'),('apf_escape','apf_virtual'),('dwa','astar_dwa')]])
    s+="""
两个 APF 改进都解决了全部 10 张 U 形图，沿墙版平均耗时 69.4 s，虚拟目标版为 51.4 s。沿墙时以 0.35 m/s 的名义速度绕轮廓，临时路点允许更长的可见直连段。从机制上看，两者都允许一段时间内先远离目标。A* 引导 DWA 在 U 形图上平均用时 23.0 s。相同 DWA 控制器只增加全局路点，结果由 0/10 提高到 10/10。这一对照支持在已知几何条件下提前规划出口。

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
    s+='\n'+static_notes+'\n'
    s+="""
## 11　动态避障与堵门

### 11.1 运动规则

每组五个变体，用 $i=0,1,2,3,4$ 表示，地图编号 43000–43004。车从 (2,10) 到 (18,10)。开放场地圆障碍半径 0.30 m，偏移依次为 −0.68、−0.32、0.06、0.32、0.68 m。令 $u=0.4+0.05i$，速度单位为 m/s，越界前停止。运动不对机器人作出反应。

| 类别 | 初始位置 | 速度或动作 |
|---|---|---|
| 横穿 | $(10,10-8.4u+偏移)$ | $(0,u)$ |
| 迎面 | $(16,10+偏移)$ | $(-u,0)$ |
| 追赶 | $(6,10+偏移)$ | $(u-0.05,0)$ |
| 堵门 | $(9.2,10-vt_s)$ | $(0,v)$，在 $t_s$ 时停在门前 |

堵门图的圆障碍半径为 0.37 m，$v=(-1)^i(0.425+0.05i)$，$t_s=5.7+0.1i$ s。中央门宽 $1.12+0.04i$ m。短时堵门和持续堵门另有一个侧面出口，前者停 $0.6+0.1i$ s 后恢复运动，后者一直停止。重开与永久封闭没有侧面出口，重开停 $6+i$ s 后恢复，永久封闭一直停止。运动参数在执行前冻结。变体同时改变了多个因素，适合压力测试，不能把结果归因于单独速度变化。

### 11.2 配对结果

"""
    s+=table('场景/策略/到达/碰撞数/超时数/时间（s）/动态净距（m）/等待（s）/尝试次数/采纳次数/缓存命中',[[cn.get(k,k),lab[m],rate(g),g['collision'],g['timeout'],stat(g,'sim_time_s'),stat(g,'min_dynamic_clearance_m',3),stat(g,'wait_s'),stat(g,'replan_attempts'),stat(g,'replan_successes'),val(g,'cache_hits')] for k in D+['可通行'] for m in M[7:9] for g in [dyn(k,m)]])
    s+=pairtable([pair(rows,'rrt_online','rrt_cached',D[:-1])])
    s+="""
![动态对照](figures/dynamic/pairs.png)

等待按执行让行动作的步数计时，包含制动过程。重规划尝试包括搜索失败和找到路径但拒绝切换的情况。采纳次数记录实际安装的新路径。缓存命中表示避免了一次重复搜索，不等同于缩短了相同数量的仿真步。

![等待时序](figures/dynamic/timeline.png)

![绕行分帧](figures/dynamic/snapshots.png)
"""
    for m in M[7:9]:
        r=get(rows,'door_detour',43000,m,17)
        with trace(r) as z:
            steps=[round(float(x)*.1,1) for x in z['replan_steps']]
            s+=f"\n**{lab[m]}** 在堵门实例 43000、算法种子 17 中等待 {r['wait_s']:.1f} s，重规划尝试时刻为 {steps} s，采纳 {r['replan_successes']} 条新路线。回合终止于 {r['sim_time_s']:.1f} s，结果为 {r['failure_reason'] or '到达'}。\n"
            if 'cost_choices' in z and len(z['cost_choices']):
                step,w,d,take=z['cost_choices'][0]
                s+=f"\n首次比较发生在 {step*.1:.1f} s，等待代价 {w:.2f} s，绕行代价 {d:.2f} s，控制器{'采纳' if take else '暂缓采纳'}该候选。\n"
    s+='\n'+moving_notes+'\n'
    s+=f"""
## 12　从失败轨迹定位原因

### 12.1 U 形图 42000

![局部困境](figures/failures/stall.png)

APF 在回合 {get(rows,'u_shape',42000,'apf')['job']} 走了 4.75 m，120 s 后仍距目标 6.32 m。DWA 走了 2.26 m，仍距目标 6.25 m。两者正对挡墙，最短的目标方向指向墙后，开口却在机器人背后。APF 前向吸力与障碍斥力竞争，DWA 对眼前航向和净距的评价也缺乏“先退到出口”的长程引导。该图上沿墙、虚拟目标、A* 引导分别用 70.0、51.3 和 23.0 s 到达。短路径失败不能作为高效率证据。

### 12.2 随机图 42008 的碰撞

经典 APF、沿墙版和虚拟目标版在同一张图撞上障碍，回合编号依次为 0017、0106、0107。下面给出基础 APF 最后五步的实际速度和几何净距。

"""+braking
    s+=('三个回合的位姿序列逐项相同。' if all(identical) else '三条轨迹的终点相近仍需分别检查过程。')+'脱困模块以历史停滞或循环为触发条件，无法代替每步执行前的制动轨迹验证。建议把可达速度窗口下的制动检查作为后续独立改进，并重新用留出地图验证。沿墙版还在随机 42004 超时，虚拟目标版在窄门 42008 超时。\n'
    s+="""
### 12.3 计算超预算

NeuPAN 在共享路径组随机图 42000、算法种子 17（回合 0172）运行 280 步后，一次决策用时约 1080.46 ms，超过 1000 ms 预算。此时离目标还约 1.35 m。该次决策没有送入仿真，计时序列比动作多一条。回合按计算失败保留，不能将其误记为碰撞或因机器负载而删除。即使平均控制周期较短，也要检查尾部延迟。

"""+table("回合/算法/场景/地图种子/算法种子/已执行步数/最慢单步（ms）",[[r["job"],r["method"],r["scene"],r["seed"],r["algorithm_seed"],r["steps"],round(r["decision_max_ms"],2)] for r in rows if r["failure_reason"]=="decision_budget"])+"""
预算阈值在测试前固定为每步 1000 ms。11 次超预算全部纳入失败分母，没有用重复运行替换。

## 13　结论、局限与课程建议

"""+conclusion+"""

测试地图来自程序生成的轴对齐矩形，位姿无漂移，点云无真实测距噪声。动态场景只有单个、预设规则的圆形障碍，尚未覆盖多行人交互、紧急变向和传感器延迟。每类静态图只有 10 张，动态每类 5 个实例。三种算法种子主要反映采样波动，不能扩大地图样本量。冻结参数后仍可能出现受 CPU 调度影响的预算失败，不能直接将本机耗时推广到嵌入式硬件。

建议课程提供统一的留出地图生成入口和结果格式。讲评时可要求每组回放一次失败，展示动作、净距和耗时如何变化，再解释算法能否在当时的观测条件下做出更好的决策。

## 14　来源、分工与复核

| 模块 | 复用来源 | 本组工作 |
|---|---|---|
| 仿真 | [IR-SIM](https://github.com/hanruihua/ir-sim) 2.12.1 | 统一 YAML 场景、运动接口、动态障碍调度、碰撞与记录 |
| APF | [Khatib 1986](https://doi.org/10.1177/027836498600500106)、[Koren 与 Borenstein 1991](https://doi.org/10.1109/ROBOT.1991.131810) | 矩形斥力、停滞识别、沿墙与虚拟目标恢复 |
| DWA | [PythonRobotics 参考实现](https://atsushisakai.github.io/PythonRobotics/modules/5_path_planning/dynamic_window_approach/dynamic_window_approach.html) | 自行实现批量预测、制动检查、路径评分及 A* 接入 |
| RRT | [组内源码快照](https://github.com/Aunixt/project_ea/tree/d036511/navlab/methods) | 双树、窄门、跟踪限速、相对运动、重规划与代价比较 |
| NeuPAN | [上游 d225c38](https://github.com/hanruihua/NeuPAN/tree/d225c3862654ade30ccd19455997f615a689a670) | §robot.patch§、DUNE 权重、圆形车体适配、坐标与参考线 |
| EXACT-MPPI | [上游 fcd3989](https://github.com/caseypen/EXACT-mppi/tree/fcd3989eecb2f26e113dfe81ec192895301e558e) | §circle.patch§、几何与配对采样、统一控制约束 |

详见[源码复用说明](reproduction/SOURCES.md)及[点云环境](reproduction/POINT_CLOUD.md)。四个方向的实际姓名、学号和贡献需成员亲自确认。

| 方向 | 姓名 | 学号 | 待本人确认的实现与答辩内容 |
|---|---|---|---|
| DWA | ____ | ____ | 动态窗口、制动、A*、权重实验 |
| APF | ____ | ____ | 势场、两种脱困、失败回放 |
| RRT | ____ | ____ | 双树与跟踪、动态预测、堵门实验 |
| 点云 | ____ | ____ | NeuPAN 与 EXACT-MPPI 接入、共享路径与采样控制 |

AI 辅助用于代码整合、实验脚本、数据复核、作图和报告初稿。课程说明第 2 页要求避免直接提交 AI 生成的报告内容。请各成员对照实际贡献、源码与数据，改写自己负责的章节并复核结论，尤其是计时限制和失败原因。

## 附录　数据入口

- [完整参数表](data/parameters.json)与[计算环境](data/environment.json)
- [按图、按种子共同成功比较](data/paired.csv)与[失败记录](data/failures.csv)
- [原始轨迹与场景](原始轨迹与场景.zip)，回合编号对应压缩包内的四位数字目录
- [实验结果汇总](实验结果汇总.xlsx)与[课程要求完成情况](课程要求完成情况.md)
"""
    (root/'项目研究报告.md').write_text(s.replace('§',chr(96)),encoding='utf8')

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
    (Path('tmp/course')/'book.json').write_text(json.dumps(dict(rows=rows,summary=s),ensure_ascii=False,allow_nan=False),encoding='utf8')
    for r in s:
        if r['scene']=='总计' or r['group']=='动态':
            print(r['scene'],r['method'],r['success'],r['collision'],r['timeout'],r['other'],*[val(r,f,3) for f in ('path_length_m','sim_time_s','min_clearance_m','decision_mean_ms','alpha_rms','wait_s','replan_attempts','cache_hits')])
def pack():
    folder=root/'reproduction'
    folder.mkdir(exist_ok=True,parents=True)
    for name in ['course_run.py','course_audit.py','course_report.py','course_figures.py','course_methods.md','POINT_CLOUD.md','SOURCES.md','tmp/course/workbook.mjs','tmp/course/preflight.log','tmp/course/progress.log']:
        shutil.copyfile(name,folder/Path(name).name)
    with zipfile.ZipFile(folder/'source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in subprocess.check_output(['git','ls-tree','-r','--name-only','d036511']).decode().splitlines():
            if p and Path(p).is_file():z.write(p)
    with zipfile.ZipFile(root/'原始轨迹与场景.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(raw.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(raw))
    with zipfile.ZipFile(root/'原始轨迹与场景.zip') as z:
        assert z.testzip() is None and sum(n.endswith('/row.json') for n in z.namelist())==920
        assert sum(n.endswith('.npz') and '/' in n for n in z.namelist())==920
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
