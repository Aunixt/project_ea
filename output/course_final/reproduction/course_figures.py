"""Figures built from audited records, with SVG text and high-resolution PNG."""
from course_audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle,Circle,FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from navlab.environment.worlds import clearance
for f in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc']:
    if Path(f).exists():fm.fontManager.addfont(f)
ink='#142E46';teal='#007E75';gold='#CF721B';red='#C3474F';blue='#3465B0';violet='#824F95';gray='#607686'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#C2D2DE','text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold','font.size':11,'svg.fonttype':'path','lines.linewidth':2})
M=['apf','apf_escape','apf_virtual','dwa','astar_dwa','rrt_connect','rrt_guided','rrt_online','rrt_cached','neupan','exact_mppi']
labels=['APF','沿墙 APF','虚拟目标 APF','DWA','A* + DWA','RRT-Connect','引导 RRT','在线 RRT','自适应 RRT','NeuPAN','EXACT-MPPI']
lab=dict(zip(M,labels));color=dict(zip(M,[red,'#D68E36',teal,blue,violet,'#78889C','#51A88C','#2862A0','#D06828','#7B4B99','#00666F']))
K=['random','u_shape','narrow'];D=['crossing','head_on','overtaking','door_wait','door_detour','door_reopen','door_closed']
cn=dict(zip(K+D,['随机障碍','U 形障碍','狭窄通道','横穿','迎面','追赶','短时堵门','持续堵门可绕行','堵门后重开','永久封闭']))
def save(fig,name,title,note):
    fig.suptitle(title,x=.045,y=.98,ha='left',fontsize=17,fontweight='bold')
    fig.text(.045,.017,note,fontsize=10,color=gray)
    fig.tight_layout(rect=(.025,.065,.985,.9),pad=1.1)
    if name=='baseline/paths':fig.subplots_adjust(hspace=.32,top=.885,bottom=.083)
    p=root/'figures'/name;p.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','svg']:fig.savefig(str(p)+'.'+ext,dpi=190,facecolor='white',bbox_inches='tight')
    plt.close(fig)
def grid(a):
    a.set_axisbelow(True);a.grid(alpha=.24)
def arena(a,sc):
    for x,y,w,h in sc['rectangles']:a.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc='#BBCAD4',ec='#849BAA',lw=.7))
    a.set(xlim=(0,20),ylim=(0,20),aspect='equal',xticks=range(0,21,5),yticks=range(0,21,5))
    a.scatter(*sc['start'][:2],s=55,color=ink,zorder=7)
    a.scatter(*sc['goal'][:2],s=145,color=teal,marker='*',zorder=7)
    grid(a)
def line(a,r,end=None,style='-'):
    with trace(r) as z:x=z['states'][:end]
    m=r['method'];c=color[m]
    a.plot(*x[:,:2].T,style,c=c,label=lab[m])
    if not r['success'] and end is None:a.scatter(*x[-1,:2],color=c,marker='X',s=80,zorder=9)
def avg(r,f):return r.get(f+'_avg',float('nan'))
def get(rows,k,n,m,seed=None):
    return next(r for r in rows if r['scene']==k and r['seed']==n and r['method']==m and r['phase']!='weight' and (seed is None or r.get('algorithm_seed')==seed))
def basic(rows,S):
    fig,aa=plt.subplots(2,3,figsize=(14,10))
    for i,k in enumerate(K):
        for j,methods in enumerate([['apf','dwa'],['apf_escape','apf_virtual','astar_dwa']]):
            a=aa[j,i];arena(a,world(get(rows,k,42000,'apf')))
            for m,st in zip(methods,['-','--',':']):line(a,get(rows,k,42000,m),style=st)
            a.set_title(cn[k]+('  ·  基础' if j==0 else '  ·  改进'))
            if not i:a.legend(loc='upper left',fontsize=9)
    save(fig,'baseline/paths','01   同一张地图上的基础方法与改进方法','三类场景均取预先固定的首个种子 42000。坐标单位为米，圆点为起点，星号为终点，叉号为失败时的位置。')
    fig,aa=plt.subplots(1,3,figsize=(13,4.6))
    for a,(f,title) in zip(aa,[('min_clearance_m','最小净距 / m'),('sim_time_s','到达时间 / s'),('no_safe_steps','无安全候选的步数')]):
        for n in range(42000,42010):
            rs=sorted([r for r in rows if r['scene']=='narrow' and r['method']=='dwa' and r['seed']==n],key=lambda r:r['obstacle_weight'])
            a.plot([0,1,2],[r[f] if f!='sim_time_s' or r['success'] else np.nan for r in rs],color='#AFBFCC',lw=1.2)
        a.plot([avg(S['权重',w,'dwa'],f) for w in ['0.1','0.4','1.0']],'-o',c=teal)
        a.set(xticks=[0,1,2],xticklabels=['0.1','0.4','1.0'],xlabel='障碍权重');a.set_title(title);grid(a)
    save(fig,'baseline/weights','02   窄门中改变 DWA 障碍权重','灰线为同一地图的配对结果，绿线为均值。时间只统计成功回合，其他指标包含全部回合。')
    case=next((r for r in rows if r['scene']=='u_shape' and r['method']=='apf' and not r['success']),next(r for r in rows if not r['success']))
    sc=world(case); fig,aa=plt.subplots(1,3,figsize=(14,5))
    arena(aa[0],sc)
    for m in [case['method'],'apf_virtual','astar_dwa']:
        r=get(rows,case['scene'],case['seed'],m);line(aa[0],r)
        with trace(r) as z:
            state=z['states'];t=.1*np.arange(len(state))
            aa[1].plot(t,np.linalg.norm(state[:,:2]-sc['goal'][:2],axis=1),color=color[m],label=lab[m])
            aa[2].plot(t,clearance(state[:,:2],sc['rectangles']),color=color[m])
    aa[1].legend(fontsize=9)
    for a,txt in zip(aa,['实际轨迹 / m','距目标 / m','静态净距 / m']):
        a.set_title(txt)
        if a is not aa[0]:a.set_xlabel('仿真时间 / s');grid(a)
    save(fig,'failures/stall','03   失败回放  ·  '+case['scene']+' / '+str(case['seed']),'曲线在各自的终止时刻结束。净距为采样位姿到最近障碍或边界的距离减去车体半径。')
    return case
def compare(rows,S):
    fig,aa=plt.subplots(1,2,figsize=(14,7.6),gridspec_kw={'width_ratios':[1.3,1]})
    mat=np.array([[S['静态',k,m]['rate'] for k in K+['总计']] for m in M])
    aa[0].imshow(mat,cmap=LinearSegmentedColormap.from_list('nav',['#FCDFCA','#F2F6F6',teal]),aspect='auto',vmin=0,vmax=1)
    for (i,j),v in np.ndenumerate(mat):aa[0].text(j,i,f'{v:.1%}',ha='center',va='center',color='white' if v>.8 else ink)
    aa[0].set(yticks=range(11),yticklabels=labels,xticks=range(4),xticklabels=['随机','U 形','窄门','全部'])
    aa[0].set_title('到达率')
    vals=[S['静态','总计',m]['step_weighted_ms'] for m in M]
    aa[1].barh(range(11),vals,color=[color[m] for m in M],height=.54)
    for i,v in enumerate(vals):aa[1].text(v*1.12,i,f'{v:.3g}',va='center')
    aa[1].set(xscale='log',ylim=(10.5,-.5),xlim=(min(vals)/3,max(vals)*6),yticks=[],xlabel='每步耗时 / ms（对数轴）');grid(aa[1]);aa[1].set_title('累计决策时间 ÷ 决策次数')
    save(fig,'comparison/overview','04   到达率与计算代价','确定性方法每类 10 回合，其余方法每类 30 回合。点云方法使用共享全局参考线，感知能力与完整地图控制器不同。')
    fig,aa=plt.subplots(1,2,figsize=(14,7))
    for a,f,title in zip(aa,['sim_time_s','min_clearance_m'],['到达时间 / s（仅成功）','最小净距 / m（全部回合）']):
        vals=[[r[f] for r in rows if r['method']==m and r['phase'] not in ('weight','moving') and (r['success'] or f!='sim_time_s')] for m in M]
        bp=a.boxplot(vals,orientation='horizontal',patch_artist=True,medianprops={'color':ink},flierprops={'markersize':3})
        for b,m in zip(bp['boxes'],M):b.set_facecolor(color[m]);b.set_alpha(.65)
        a.set(yticks=range(1,12),yticklabels=labels);a.invert_yaxis();a.set_title(title);grid(a)
    save(fig,'comparison/distribution','05   通行效率和安全余量的分布','每个回合各计一次。箱体覆盖第 25 至 75 百分位，须长为 1.5 倍四分位距范围内的极值，离群点保留。')
    fig,aa=plt.subplots(1,3,figsize=(14,5.3))
    for k,a in zip(K,aa):
        r=get(rows,k,42000,'rrt_connect',17);arena(a,world(r))
        with trace(r) as z:g=z['global_path']
        if len(g):a.plot(*g.T,':',color=ink,label='共用参考线')
        for m,sty in zip(['rrt_connect','neupan','exact_mppi'],['-','--',':']):line(a,get(rows,k,42000,m,17),style=sty)
        a.set_title(cn[k])
    aa[0].legend(fontsize=8)
    save(fig,'comparison/reference','06   相同 RRT 路径上的三个控制器','地图种子 42000，算法种子 17。坐标单位为米。参考路径相同，局部控制、观测模型和巡航速度不同。')

def dynamic(rows,S):
    fig,aa=plt.subplots(1,3,figsize=(14,5.6))
    for a,(field,title) in zip(aa,[('wait_s','平均等待 / s'),('replan_attempts','平均重规划尝试次数'),('sim_time_s','成功到达时间 / s')]):
        for i,m in enumerate(['rrt_online','rrt_cached']):
            a.barh(np.arange(7)+.34*(i-.5),[avg(S['动态',k,m],field) for k in D],height=.32,color=color[m],label=lab[m])
        a.set(yticks=range(7),yticklabels=[cn[k] for k in D]);a.invert_yaxis();a.set_title(title);grid(a)
    aa[0].legend(fontsize=9)
    save(fig,'dynamic/pairs','07   等待、重规划与完成时间','每组 5 个运动实例 × 3 个算法种子。永久封闭无成功样本时不画时间条。尝试次数包括未采纳的候选。')
    k='door_detour'
    pair=[get(rows,k,43000,m,17) for m in ['rrt_online','rrt_cached']]
    fig,aa=plt.subplots(1,2,figsize=(13,5))
    for r in pair:
        with trace(r) as z:
            x=z['states'];o=z['moving_obstacles'][:,0];t=np.arange(len(x))*.1;c=color[r['method']]
            aa[0].plot(t[:-1],z['applied'][:,0],c=c,label=lab[r['method']])
            aa[1].plot(t,np.linalg.norm(x[:,:2]-o[:,:2],axis=1)-o[:,4]-.2,c=c)
            for step in z['replan_steps']:aa[0].axvline(.1*step,color=c,linestyle=':',lw=1.4)
    for a,title in zip(aa,['实际线速度 / (m/s)','与移动障碍的净距 / m']):
        a.set_title(title);a.set_xlabel('仿真时间 / s');grid(a)
    aa[0].legend(fontsize=9)
    save(fig,'dynamic/timeline','08   持续堵门时的停车和再出发','door_detour / 43000，算法种子 17。竖线标记重规划尝试。右图为逐帧净距，指标表另计算帧间最小值。')
    r=pair[1];fig,aa=plt.subplots(1,4,figsize=(15,4.7))
    with trace(r) as z:
        x=z['states'];o=z['moving_obstacles'][:,0]
        for a,i in zip(aa,[35,75,int(len(x)*.6),len(x)-1]):
            arena(a,world(r));line(a,r,i+1)
            a.add_patch(Circle(o[i,:2],o[i,4],color=red,zorder=7))
            a.add_patch(Circle(x[i,:2],.2,color=ink,zorder=8))
            a.plot(*o[:i+1,:2].T,'--',c=red,lw=1)
            a.set_title(f'{i*.1:.1f} s')
    save(fig,'dynamic/snapshots','09   自适应 RRT 的绕行动作','红色为移动障碍与历史轨迹，橙色为小车已走过的轨迹。地图 43000，算法种子 17。')
def diagrams(rows):
    fig,a=plt.subplots(figsize=(14,5.2));a.axis('off');a.set_xlim(0,14);a.set_ylim(0,5)
    for i,(title,detail) in enumerate([('地图与仿真','静态矩形、圆形车体\n移动障碍运动规则'),('当前观测','位姿与上一动作\n几何 / 点云 / 运动状态'),('规划与控制','全局参考线可选\n局部速度决策'),('动作执行','速度与加速度约束\n差速运动积分'),('终止与记录','碰撞、到达、超时\n逐步轨迹与耗时')]):
        x=.14+2.8*i
        a.add_patch(FancyBboxPatch((x,2),2.35,2.2,boxstyle='round,pad=0.07',ec='none',fc=['#E1EEF4','#E2F3EF','#FAEAD6','#E1EEF4','#E2F3EF'][i]))
        a.text(x+1.175,3.63,title,weight='bold',ha='center',fontsize=13)
        a.text(x+1.175,2.72,detail,ha='center',va='center',fontsize=10,linespacing=1.7)
        if i<4:a.annotate('',(x+2.74,3.1),(x+2.42,3.1),arrowprops=dict(arrowstyle='->',color=ink))
    a.plot([12.55,12.55,4.1],[1.95,.82,.82],color=teal)
    a.annotate('',(4.1,1.95),(4.1,.81),arrowprops=dict(arrowstyle='->',color=teal))
    a.text(8.4,1.12,'未终止时更新观测，进入下一个控制周期',ha='center',color=teal)
    save(fig,'algorithm/system','系统结构   从场景输入到逐步决策','仿真步长 0.1 s。未来运动计划只交给仿真器。点云由静态地图生成，控制器按各自接口接收观测。')
    fig,aa=plt.subplots(1,3,figsize=(14,5.35))
    from navlab.methods.apf import build,Parameters
    r=get(rows,'u_shape',42000,'apf')
    from navlab.environment.worlds import Scene
    sc=world(r);p,_=build(Scene(**sc),Parameters(),0)
    a=aa[0];arena(a,sc)
    for x in np.arange(4,16,.85):
        for y in np.arange(3,17,.85):
            force,gap=p.repulsion((x,y))
            if gap<=0:continue
            v=np.array(p.force((x,y),p.goal,force));v=.52*v/max(.001,np.linalg.norm(v))
            a.arrow(x,y,*v,head_width=.19,color=teal,lw=.6,length_includes_head=True)
    a.set(xlim=(3,17),ylim=(3,19));a.set_title('APF  ·  单位化合力场')
    r=get(rows,'narrow',42000,'dwa');sc=world(r)
    from navlab.methods.dwa import DWA,Parameters as DP
    with trace(r) as z:
        idx=int(np.argmin(abs(z['states'][:,1]-8.5)))
        state=z['states'][idx];prev=z['applied'][idx-1]
    p=DWA(Scene(**sc),DP());lo,hi=p._velocity_window(prev)
    c=np.array([[v,w] for v in np.linspace(lo[0],hi[0],7) for w in np.linspace(lo[1],hi[1],13)])
    traj,_=p._predict(state,c);safe=(clearance(traj,sc['rectangles']).min(axis=1)>.07)&p._braking_safe(state,c)
    a=aa[1];arena(a,sc)
    for path,ok in zip(traj,safe):a.plot(*path.T,lw=.85,c=teal if ok else red,alpha=.68)
    a.set(xlim=(state[0]-2.1,state[0]+2.1),ylim=(8,12.2),xticks=[],yticks=[]);a.set_title('DWA  ·  候选速度展开')
    a=aa[2];sc=world(get(rows,'random',42000,'rrt_connect',17));arena(a,sc)
    for i,seed in enumerate([17,31,73]):
        with trace(get(rows,'random',42000,'rrt_connect',seed)) as z:
            a.plot(*z['global_path'].T,'-o',ms=4,color=[teal,gold,blue][i],label=f'种子 {seed}')
    a.legend(fontsize=9);a.set_title('RRT-Connect  ·  随机路径')
    save(fig,'algorithm/mechanisms','算法示意   局部方向、候选速度与全局路径','地图种子 42000。中图从实测位姿重算 7 × 13 基础网格，红线未通过安全检查。右图显示搜索后保留的路点。')
def figures(rows):
    S={(r['group'],r['scene'],r['method']):r for r in summarize(rows)}
    case=basic(rows,S)
    if len(rows)==920:
        compare(rows,S);dynamic(rows,S);diagrams(rows)
        fig,ax=plt.subplots(figsize=(12,6))
        for i,m in enumerate(M):
            g=S['静态','总计',m]
            x=avg(g,'sim_time_s');y=avg(g,'min_clearance_m')
            ax.scatter(x,y,s=240,color=color[m]); ax.text(x,y,str(i+1),ha='center',va='center',color='white',fontsize=8,weight='bold')
            ax.text(1.04,.96-i*.086,f'{i+1:02}  {lab[m]}   {g["rate"]:.1%}',transform=ax.transAxes,fontsize=10,c=color[m])
        ax.margins(.12);grid(ax);ax.set_xlabel('成功样本平均到达时间 / s');ax.set_ylabel('全部回合平均最小净距 / m')
        save(fig,'comparison/tradeoff','10   安全余量与通行时间','右侧列出到达率。提前停滞也可能留下较大净距，不能单独依据纵坐标判断性能。')
    return case
if __name__=='__main__': figures(audit(int(sys.argv[1]) if len(sys.argv)>1 else 920))
