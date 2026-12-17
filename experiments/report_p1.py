"""Regenerate figures and descriptive summaries from the verified raw results."""
import csv
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .verify_p1 import records

NAVY, TEAL, GOLD, RED = "#244368", "#00786d", "#ae6917", "#bf4844"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":10,"text.color":"#18344b",
                     "axes.labelcolor":"#18344b","xtick.color":"#384e61","ytick.color":"#384e61",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#91a6b3"})


def dump(rows,dest):
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def summarize(rows):
    success = [r for r in rows if int(r["success"])]
    reasons = Counter(r["failure_reason"] for r in rows)
    result = dict(n=len(rows),arrived=len(success),collision=reasons["collision"],
                  planning_failure=reasons["planning_failure"],stalled=reasons["timeout_stalled"],
                  other=sum(reasons[k] for k in reasons if k not in ("","collision","planning_failure","timeout_stalled")))
    for key in ("path_length_m","sim_time_s","min_clearance_m","peak_vw","global_planning_ms","decision_mean_ms"):
        vals = [float(r[key]) for r in (rows if key.endswith("_ms") else success)]
        result[key+"_mean"] = round(float(np.mean(vals)),6) if vals else ""
        result[key+"_sd"] = round(float(np.std(vals,ddof=1)),6) if len(vals)>1 else ""
    return result


def gallery(folder):
    rows = records(folder/"episodes.csv")
    grid = records(folder/"planning.csv")
    scenes = json.loads((folder/"manifest.json").read_text(encoding="utf8"))["scenes"]
    examples = {}
    with ZipFile(folder/"traces.zip") as archive:
        for r in rows:
            with np.load(BytesIO(archive.read(r["trace_file"]))) as data:
                v,w = data["applied"].T
                r["peak_vw"] = np.max(abs(v*w),initial=0.)
                if r["scene"]=="double90" and r["seed"]=="5004" and r["variant"]=="adaptive" and r["algorithm_seed"]=="11":
                    examples["gate"] = data["global_path"],data["states"]
                if r["scene"]=="new_head_on" and r["seed"]=="6002":
                    xy = data["states"][:,:2]
                    examples[r["variant"]] = np.linalg.norm(xy-data["moving_obstacles"][:,0,:2],axis=1)-.5
    summary = []
    for suite,variant in sorted(set((r["suite"],r["variant"]) for r in rows)):
        group = [r for r in rows if r["suite"]==suite and r["variant"]==variant]
        for name in ["all",*sorted({r["scene"] for r in group})]:
            subset = [r for r in group if name=="all" or r["scene"]==name]
            summary.append(dict(suite=suite,variant=variant,scene=name,**summarize(subset)))
    dump(summary,folder/"summary.csv")
    planning = []
    for variant in sorted(set(r["variant"] for r in grid)):
        for budget in (100,200,500,1000):
            group = [r for r in grid if r["variant"]==variant and int(r["budget"])==budget]
            for width in ["all","0.9","1.0","1.2"]:
                subset = [r for r in group if width=="all" or r["width_m"]==width]
                item = dict(variant=variant,budget=budget,width_m=width,n=len(subset),
                            found=sum(int(r["success"]) for r in subset))
                for k in ("iterations","edge_checks","nodes","ms"):
                    vals = [float(r[k]) for r in subset]
                    item[k+"_mean"] = round(float(np.mean(vals)),4)
                    item[k+"_sd"] = round(float(np.std(vals,ddof=1)),4)
                planning.append(item)
    dump(planning,folder/"planning_summary.csv")

    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(top=.80,bottom=.17,left=.08,right=.97,wspace=.26)
    fig.text(.035,.925,"01    窄门引导让有限预算下的搜索更可靠",fontsize=17,weight="bold")
    a.set_title("单门规划成功率  /  每档 30 张地图 × 5 个随机种子",loc="left",pad=12)
    for variant,name,c,marker in (("adaptive","配对 + 反馈",TEAL,"o"),("paired15","配对引导",NAVY,"s"),
                                  ("fixed15","原 15% 偏置",GOLD,"^"),("uniform","无窄门偏置",RED,"D")):
        selected = [r for r in planning if r["variant"]==variant and r["width_m"]=="all"]
        a.plot(range(4),[100*r["found"]/r["n"] for r in selected],label=name,color=c,marker=marker,
               markerfacecolor="white",lw=2,ms=6)
    a.set_xticks(range(4),["100","200","500","1000"])
    a.set(xlabel="最大外层迭代次数",ylabel="规划成功率 (%)",ylim=(0,105))
    a.grid(axis="y",alpha=.2)
    a.legend(loc="lower right",frameon=False)
    path,states = examples["gate"]
    b.set_title("双门闭环实例  /  地图 5004，随机种子 11",loc="left",pad=12)
    for x,y,w,h in scenes["double90_5004"]["scene"]["rectangles"]:
        b.add_patch(Rectangle((x-w/2,y-h/2),w,h,color="#566879"))
    b.plot(*states[:,:2].T,c=TEAL,lw=4.3,label="实际轨迹")
    b.plot(*path.T,c="#f9be52",ls="--",lw=1.6,label="全局路径")
    b.scatter(*states[0,:2],color=NAVY,zorder=5,marker="o",s=42)
    b.scatter(*states[-1,:2],color=RED,zorder=5,marker="*",s=80)
    b.set(xlim=(0,20),ylim=(0,20),aspect="equal",xlabel="x (m)",ylabel="y (m)")
    b.legend(loc="upper right",framealpha=.95,fontsize=9)
    fig.text(.035,.035,"左图按几何路径计数，右图展示实际行驶。每次扩展仍需检查整条边，外层迭代次数不等同于计算量。",color="#526776")
    fig.savefig(folder/"passages.png",dpi=165)
    plt.close(fig)

    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.1))
    fig.subplots_adjust(top=.78,bottom=.19,left=.105,right=.965,wspace=.28)
    fig.text(.035,.915,"02    静态路径跟踪与动态避让分开评测",fontsize=17,weight="bold")
    a.set_title("同一条全局路径  /  30 张静态地图均值",loc="left",pad=12)
    labels = ["原版 0.8","上限 1.0","自适应限速"]
    metrics = [next(r for r in summary if r["suite"]=="static" and r["scene"]=="all" and r["variant"]==v)
               for v in ["original","fast","speed"]]
    for i,(item,c) in enumerate(zip(metrics,[NAVY,GOLD,TEAL])):
        value = item["sim_time_s_mean"]
        a.barh(2-i,value,height=.52,color=c)
        a.text(value-.4,2-i,f"{value:.2f} s",color="white",ha="right",va="center",weight="bold")
        a.text(31,2-i,f"{item['peak_vw_mean']:.3f}",ha="center",va="center",color=c,weight="bold")
    a.set_yticks([2,1,0],labels)
    a.set(xlim=(0,35),ylim=(-.55,2.8),xlabel="平均完成时间 (s)")
    a.text(31,2.46,"峰值 |vω|",ha="center",fontsize=9)
    a.set_xticks([0,5,10,15,20,25])
    b.set_title("迎面相遇  /  新场景 6002，机器人与障碍物边缘净距",loc="left",pad=12)
    curves = [("online","固定阈值",NAVY),("cached","自适应决策",TEAL)]
    if "fusion" in examples:  # Historical P1 archive
        curves = [("fusion","忽略动态物体",NAVY),("reactive","仅用位置",RED),("predict","匀速预测",TEAL)]
    for k,name,c in curves:
        gaps = examples[k]
        t = np.arange(len(gaps))*.1
        b.plot(t,gaps,color=c,lw=2,label=name)
        if gaps[-1]<=0:
            b.scatter(t[-1],gaps[-1],color=c,s=70,marker="x",zorder=4)
    b.axhline(0,color="#454545",lw=.8)
    b.grid(axis="y",alpha=.2)
    b.set(xlim=(5,12),ylim=(-.36,5.5),ylabel="边缘净距 (m)",xlabel="仿真时间 (s)")
    b.legend(frameon=False,loc="upper center",fontsize=9)
    fig.text(.035,.035,"左图右列为各回合峰值 |vω| 的平均值 (m/s²)。右图只展示相遇时段，叉号表示碰撞终止。",color="#526776")
    fig.savefig(folder/"controllers.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    gallery(Path(sys.argv[1]))
