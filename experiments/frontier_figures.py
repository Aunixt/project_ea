"""Static scientific plots from recorded states and time-stamped map evidence."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib import font_manager as fm
import numpy as np

from .frontier_report import table

NAVY, MUTED, ORANGE, TEAL, PURPLE = "#15374b", "#50687a", "#ca631b", "#03746b", "#7145b5"
BLOCK, UNKNOWN, WHITE = "#3d5363", "#cedae1", "#fafcfd"


def setup():
    path = Path("C:/Windows/Fonts/msyh.ttc")
    if path.exists():
        fm.fontManager.addfont(path)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                              "Source Han Sans SC", "DejaVu Sans"],
                         "text.color": NAVY, "axes.titlecolor": NAVY, "axes.unicode_minus": False,
                         "figure.facecolor": "white", "axes.facecolor": WHITE, "font.size": 11})


def read(folder, kind, m, seed, policy):
    row = next(r for r in table(folder/"episodes.csv") if r["scene"] == kind
               and int(r["seed"]) == m and int(r["algorithm_seed"]) == seed and r["policy"] == policy)
    scene = json.loads((folder/policy/f"scenes/{kind}_{m}.json").read_text(encoding="utf8"))
    with np.load(folder/policy/(row["trace_id"]+".npz")) as trace:
        return scene, row, dict(trace)


def frame(ax, scene, truth=True):
    ax.set(xlim=(0, 20), ylim=(0, 20), aspect="equal", xticks=range(0,21,5), yticks=range(0,21,5))
    ax.tick_params(length=0, colors=MUTED, labelsize=8, pad=4)
    for side in ax.spines.values():
        side.set_color("#9aafbc")
    ax.grid(color="#a9bfcb", linewidth=.5, alpha=.45, zorder=0)
    ax.set_axisbelow(True)
    if truth:
        for x,y,w,h in scene["rectangles"]:
            ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=BLOCK,linewidth=0,zorder=2))
    for key, marker, color in [("start","o",NAVY),("goal","*", "#b4274c")]:
        ax.scatter(*scene[key][:2], s=65 if key=="start" else 175, marker=marker,
                   facecolor=color, edgecolor="white", linewidth=.9, zorder=9)


def overview(parent, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 11))
    fig.subplots_adjust(left=.07,right=.97,top=.85,bottom=.055,wspace=.13,hspace=.29)
    fig.text(.06,.951,"同一局部控制器，两种地图条件",fontsize=21,weight="bold")
    fig.text(.06,.913,"已知全图",color=ORANGE,fontsize=13,weight="bold")
    fig.text(.194,.913,"点云建图与边界探索",color=TEAL,fontsize=13,weight="bold")
    fig.text(.49,.913,"起点 ●　终点 ★　坐标单位为米　算法种子 17",color=MUTED,fontsize=10)
    for ax,(name, kind, m, title) in zip(axes.ravel(), [
            ("original","random",42001,"随机障碍"), ("stress","trap",65001,"深 U 形"),
            ("stress","slalom",65001,"交错三门"), ("stress","detour",65001,"长盲巷")]):
        folder = parent/("lidar_"+name)
        scene, a, first = read(folder,kind,m,17,"known")
        _, b, second = read(folder,kind,m,17,"wide")
        frame(ax,scene)
        ax.text(0.,1.06,f"{title}    {m}",transform=ax.transAxes,weight="bold",fontsize=13)
        ax.text(.64,1.06,a["sim_time_s"]+" s",transform=ax.transAxes,color=ORANGE,weight="bold")
        ax.text(.855,1.06,b["sim_time_s"]+" s",transform=ax.transAxes,color=TEAL,weight="bold")
        ax.plot(*second["states"][:,:2].T,color=TEAL,linewidth=2.65,zorder=4)
        ax.plot(*first["states"][:,:2].T,color=ORANGE,linestyle=(0,(4,2)),linewidth=1.9,zorder=5)
        if kind=="detour":
            for k in (35,126,217,345,530):
                track=second["states"]
                ax.annotate("",xy=track[k+6,:2],xytext=track[k,:2],
                            arrowprops=dict(arrowstyle="-|>",color=TEAL,mutation_scale=15),zorder=7)
    fig.text(.06,.013,"实线与虚线均为实际行驶轨迹。灰色障碍物用于事后查看，点云版起步时没有这张地图。",color=MUTED,fontsize=10)
    fig.savefig(output/"comparison.png",dpi=165)
    plt.close(fig)


def decision(parent, output):
    fig, axes = plt.subplots(1, 3, figsize=(14., 5.9))
    fig.subplots_adjust(left=.035,right=.98,top=.78,bottom=.16,wspace=.14)
    fig.text(.035,.923,"同一条盲巷，看到封墙后如何选路？",fontsize=20,weight="bold")
    fig.text(.035,.859,"65001 号图　·　种子 17　　 灰蓝为未知，白色为已观测空地，深色为激光命中点。",color=MUTED)
    times = []
    for ax,(folder, policy, tick, title) in zip(axes, [
            ("stress","wide",76,"7.6 s   决定退出盲巷"),
            ("stress","wide",260,"26.0 s   原评分继续探索左上角"),
            ("lookahead","lookahead",260,"26.0 s   加入绕行代价后提前折返")]):
        scene,row,z=read(parent/("lidar_"+folder),"detour",65001,17,policy)
        times.append(row["sim_time_s"])
        if tick == 260 and policy == "wide":
            history = z["states"][:tick+1]
        elif policy == "lookahead":
            np.testing.assert_array_equal(history, z["states"][:tick+1])
        state=z["states"][tick]
        frame(ax,scene,False)
        seen, hit=z["first_seen"], z["first_hit"]
        grid=np.zeros_like(seen)
        grid[(seen>=0)&(seen<=tick)]=1
        grid[(hit>=0)&(hit<=tick)]=2
        ax.imshow(grid.T,cmap=ListedColormap([UNKNOWN,WHITE,BLOCK]),vmin=0,vmax=2,
                  origin="lower",extent=(0,20,0,20),interpolation="nearest",zorder=-1)
        ax.plot(*z["states"][:tick+1,:2].T,color=TEAL,lw=2.7,zorder=4)
        path=z[f"route_{tick}"]
        ax.plot(*path.T,color=PURPLE,lw=1.8,ls="--",zorder=5)
        ax.scatter(*state[:2],s=80,c=TEAL,edgecolor="white",zorder=10)
        ax.scatter(*path[-1],s=60,marker="D",facecolor="white",edgecolor=PURPLE,lw=1.8,zorder=7)
        ax.set_title(title,loc="left",pad=10,fontsize=12,weight="bold")
    fig.text(.035,.054,"绿色为已行驶轨迹，紫色虚线为当时下发的 RRT 路线，菱形为探索目标。"
             f"右侧两图共享同一段行驶历史，最终用时分别为 {times[1]} s、{times[2]} s。",
             color=NAVY,fontsize=11)
    fig.savefig(output/"decision.png",dpi=160)
    plt.close(fig)


def forks(parent, output):
    """Three identical initial scans with different remote wall openings."""
    root = parent / "lidar_forks"
    fig, axes = plt.subplots(1, 3, figsize=(14., 6.35))
    fig.subplots_adjust(left=.035, right=.98, top=.77, bottom=.17, wspace=.14)
    fig.text(.035, .924, "只改变远处的开口，起步时三组点云完全相同", fontsize=20, weight="bold")
    fig.text(.035, .858, "67000 号布局　·　种子 17　　 橙色虚线为已知全图，绿色实线为点云探索。"
             "下图显示整趟行驶轨迹，灰色障碍物为事后叠加。", color=MUTED)
    starts = []
    for ax, (kind, name) in zip(axes, [("fork_middle", "出口在中间"),
                                       ("fork_top", "出口在上方"),
                                       ("fork_bottom", "出口在下方")]):
        scene, a, first = read(root, kind, 67000, 17, "known")
        _, b, second = read(root, kind, 67000, 17, "wide")
        starts.append(second["states"])
        frame(ax, scene)
        ax.plot(*second["states"][:, :2].T, color=TEAL, linewidth=2.8, zorder=4)
        ax.plot(*first["states"][:, :2].T, color=ORANGE, linestyle=(0, (4, 2)), linewidth=2, zorder=5)
        ax.text(0., 1.055, name, transform=ax.transAxes, weight="bold", fontsize=13)
        ax.text(.61, 1.055, a["sim_time_s"]+" s", transform=ax.transAxes, color=ORANGE, weight="bold")
        ax.text(.84, 1.055, b["sim_time_s"]+" s", transform=ax.transAxes, color=TEAL, weight="bold")
        if kind != "fork_middle":
            ax.scatter(*second["states"][227, :2], s=80, marker="D", facecolor=PURPLE,
                       edgecolor="white", zorder=10)
    np.testing.assert_array_equal(starts[1][:228], starts[2][:228])
    fig.text(.035, .085, "上、下出口两次试验中，点云版都先走进中间的盲巷，掉头后都先向上探索。"
             "到紫色菱形处（22.7 s），两次扫描才首次出现差异。", color=NAVY, fontsize=11)
    fig.text(.035, .038, "两次点云版的速度指令首次发生差异是在 25.6 s。全图版从第一个控制步就能选择不同方向。",
             color=MUTED, fontsize=10)
    fig.savefig(output/"forks.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent",type=Path,help="Directory holding lidar_original, lidar_stress, lidar_lookahead")
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    setup()
    args.output.mkdir(parents=True,exist_ok=True)
    overview(args.parent,args.output)
    decision(args.parent,args.output)
    if (args.parent/"lidar_forks").exists():
        forks(args.parent,args.output)
