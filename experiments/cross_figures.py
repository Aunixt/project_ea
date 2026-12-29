"""Plot course and held-map trajectories. Truth geometry is for evaluation only."""
import argparse
import json
from pathlib import Path

from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle, Circle
import numpy as np

from .frontier_report import table


def configure():
    path = Path("C:/Windows/Fonts/msyh.ttc")
    if path.exists():
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                              "PingFang SC", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11, "text.color": "#16334a",
                         "axes.labelcolor": "#16334a", "axes.titlecolor": "#16334a"})


def load(root, batch, scene, seed, method):
    directory = root/("cross_"+batch)
    row, = [r for r in table(directory/"episodes.csv") if r["scene"] == scene and
            r["seed"] == str(seed) and r["configuration"] == method and r["algorithm_seed"] == "17"]
    world = json.loads((directory/f"traces/scenes/{scene}_{seed}.json").read_text(encoding="utf8"))
    with np.load(directory/"traces"/(row["trace_id"]+".npz")) as z:
        states = z["states"]
    check, = [r for r in table(directory/"audit.csv") if r["trace_id"] == row["trace_id"]]
    return states, world, float(check["continuous_gap_m"]), row


def trajectory(ax, states, world, gap, row, color):
    ax.set(aspect="equal", xlim=(0, 20), ylim=(0, 20), xticks=[], yticks=[], facecolor="#f2f6f8")
    for spine in ax.spines.values():
        spine.set_color("#acc2cd")
    for x, y, w, h in world["rectangles"]:
        ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, fc="#8399aa", lw=0))
    xy = states[:, :2]
    ax.plot(*xy.T, lw=2., c=color)
    ax.scatter(*xy[0], s=34, fc="white", ec=color, lw=1.5, zorder=3)
    ax.scatter(*world["goal"][:2], s=108, marker="*", c="#ce551e", zorder=3)
    ok = int(row["success"])
    if not ok:
        ax.scatter(*xy[-1], s=78, c="#b42e3e", marker="x", lw=2, zorder=3)
    label = ("到达" if ok else "超时")+f" {float(row['sim_time_s']):.1f} s   ·   净距 {100*gap:.1f} cm"
    ax.set_xlabel(label, labelpad=6, color="#18374b" if ok else "#a52332", fontsize=11)


def counterexamples(root, out):
    fig, axes = plt.subplots(2, 3, figsize=(10.9, 8.4))
    fig.subplots_adjust(left=.117, right=.99, top=.846, bottom=.105, wspace=.08, hspace=.24)
    for i, (seed, base, short) in enumerate([(42002, "course", "short"),
                                           (64007, "holdout", "holdshort")]):
        for j, (batch, name, title, color) in enumerate([
                (base, "astar_dwa", "DWA  ·  3 s", "#3667b2"),
                (short, "astar_dwa", "DWA  ·  1.5 s", "#8d52a1"),
                (base, "astar_mppi", "EXACT-MPPI", "#00776d")]):
            ax = axes[i, j]
            trajectory(ax, *load(root, batch, "random", seed, name), color)
            if not i:
                ax.set_title(title, weight="bold", color=color, pad=9, fontsize=13)
            if not j:
                ax.text(-.25, .5, ("原作业图" if not i else "额外随机图")+f"\n{seed}",
                        va="center", ha="center", fontsize=11, weight="bold", transform=ax.transAxes)
    fig.text(.045, .945, "同用点云 A* 引导，缩短 DWA 预测窗的效果随地图改变", fontsize=17, weight="bold")
    fig.text(.045, .905, "每列单独闭环运行，使用相同起点、目标、建图与探索规则。紫色一列在两张图上分别到达和超时。", fontsize=11)
    fig.text(.045, .024, "圆点为起点，星形为终点，红叉为超时位置。灰色障碍为事后叠加的真值。净距已扣除车身半径，算法种子为 17。", fontsize=10)
    fig.savefig(out/"comparison.png", dpi=165)
    plt.close(fig)


def door(root, out):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.95))
    fig.subplots_adjust(left=.06, bottom=.22, top=.77, right=.985, wspace=.21)
    for j, (batch, name, title, color) in enumerate([
            ("forces", "astar_apf", "APF 原斥力", "#ae4862"),
            ("slow", "astar_apf", "APF 降斥力并减速", "#3173af"),
            ("course", "astar_mppi", "EXACT-MPPI", "#00776d")]):
        ax = axes[j]
        states, world, gap, row = load(root, batch, "narrow", 42003, name)
        trajectory(ax, states, world, gap, row, color)
        ax.set(xlim=(7.9, 11.1), ylim=(8.4, 11.6), xticks=[8, 9, 10, 11], yticks=[9, 10, 11])
        ax.set_title(title, fontsize=12, pad=9, weight="bold", color=color)
        ax.tick_params(colors="#5b7485", labelsize=9)
        k = int(np.argmin(abs(states[:, 1]-10)))
        ax.add_patch(Circle(states[k, :2], .2, fc=color, ec=color, alpha=.24))
    fig.text(.04, .924, "门前的斥力如何影响通行", fontsize=17, weight="bold")
    fig.text(.04, .865, "窄门 42003 局部放大，三组均用点云 A*。灰色为门框，圆盘为最接近门中心线时的真实车身大小。", fontsize=11)
    fig.text(.04, .045, "坐标单位为米。下方数据取自完整回合，包含进入放大区域之前和离开之后的运动。", fontsize=10)
    fig.savefig(out/"door.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    configure()
    counterexamples(args.source, args.out)
    door(args.source, args.out)
