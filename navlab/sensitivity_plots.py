"""Figures for the two matched experiments and the held-out diagnostic replay."""
import numpy as np

from .reporting import SCENES, background
from .sensitivity import MODES, HORIZONS
from .worlds import DT
import matplotlib.pyplot as plt

LABEL = {"none":"仅路点", "end":"终点", "mean":"均值", "max":"最大值"}
PANELS = [("random","dwa"), ("u_shape","dwa"), ("narrow","dwa"), ("u_shape","astar_dwa")]
COLORS = ["#4b596d", "#c14b29", "#007c70", "#3868ac", "#ae6496"]


def name(scene, method):
    return SCENES[scene] + (" · A* 引导" if method=="astar_dwa" else " · 基础")


def save(fig, folder, filename):
    fig.savefig(folder / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)


def cost_plot(folder, records):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    for col, kind in enumerate(("random", "u_shape")):
        for ax, metric, unit in zip(axes[:,col], ("deviation_m", "sim_time_s"), ("平均偏离 / m","完成时间 / s")):
            values = []
            for seed in range(2000, 2010):
                runs = [records["cost",kind,seed,"astar_dwa",m,3.] for m in MODES]
                if all(r["success"] for r in runs):
                    values.append([r[metric] for r in runs])
            if values:
                ax.plot(np.array(values).T, color="#aeb9c2", alpha=.6, lw=1)
                means = np.mean(values, axis=0)
                ax.plot(means, color="#14354a", lw=2)
                ax.scatter(range(4), means, c=COLORS[:4], s=50, zorder=3)
            ax.set(xticks=range(4), xticklabels=list(LABEL.values()), ylabel=unit)
            style(ax)
        axes[0,col].set_title(f"{SCENES[kind]}    /    四组均成功 {len(values)} 张")
    fig.suptitle("同一张地图上的代价对照     ·     灰线为单图，深色线为均值", fontsize=13)
    save(fig, folder, "cost.png")


def case_plot(folder, scenes, routes, records):
    fig = plt.figure(figsize=(11.3, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1,1.28))
    ax = fig.add_subplot(grid[:,0])
    top = fig.add_subplot(grid[0,1])
    bottom = fig.add_subplot(grid[1,1], sharex=top)
    background(ax, scenes["random",1009])
    ax.plot(*routes["random",1009].T, "--", color="#929da7", lw=1.6, label="A*")
    for mode, color in zip(MODES, COLORS):
        row = records["case","random",1009,"astar_dwa",mode,3.]
        label = LABEL[mode]
        ax.plot(*row["xy"].T, color=color, label=label, lw=1.6, alpha=.88)
        for a, data in ((top, row["errors"]), (bottom, row["omega"])):
            a.plot(DT*np.arange(len(data)), data, color=color, lw=1.25, alpha=.87, label=label)
    ax.set_title("随机障碍 1009   /   实际轨迹")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.14), ncol=4, frameon=False, fontsize=8)
    top.set(ylabel="实际偏离 / m", title="距完整 A* 路线的距离")
    bottom.set(xlabel="仿真时间 / s", ylabel="角速度 / (rad/s)", title="实际角速度")
    top.margins(y=.18)
    for a in (top,bottom):
        style(a)
        a.set_xlim(left=0)
    save(fig, folder, "case_1009.png")


def horizon_plot(folder, groups):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.9), layout="constrained")
    metrics = [("successes","成功地图数 / 10"), ("safe_fraction","安全候选占比 / %"),
               ("stationary_fraction","近静止时间占比 / %"), ("decision_mean_ms","单步决策耗时 / ms")]
    for ax, (metric, label) in zip(axes.flat, metrics):
        for (kind, method), color, marker in zip(PANELS, COLORS, ("o","s","^","D")):
            items = [g for g in groups if g["experiment"]=="horizon" and
                     (g["scene"],g["method"])==(kind,method)]
            values = [g[metric] if metric=="successes" else g[metric]["mean"] for g in items]
            scale = 100 if metric.endswith("fraction") else 1
            ax.plot(HORIZONS, scale*np.array(values), color=color, label=name(kind,method),
                    marker=marker, lw=1.8, ls="--" if method=="astar_dwa" else "-",
                    markerfacecolor="none" if method=="astar_dwa" else color,
                    markersize=8 if method=="astar_dwa" else 5)
        style(ax)
        ax.set(xticks=HORIZONS, xlabel="预测时域 / s", ylabel=label)
        if metric=="successes":
            ax.set(ylim=(-.5,10.5), yticks=range(0,11,2))
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save(fig, folder, "horizon.png")


def examples(folder, scenes, routes, records):
    fig, axes = plt.subplots(2, 2, figsize=(9, 9), layout="constrained")
    for ax, (kind,method) in zip(axes.flat, PANELS):
        # First random map with different success outcomes, first seed elsewhere.
        seed = 3000
        if kind == "random":
            seed = next((s for s in range(3000,3010) if len({
                records["horizon",kind,s,method,"none",t]["success"] for t in HORIZONS
            }) > 1), seed)
        background(ax, scenes[kind,seed])
        if method == "astar_dwa":
            ax.plot(*routes[kind,seed].T, color="#828f99", lw=1.3, ls="--")
        for t, color in zip(HORIZONS, COLORS):
            r = records["horizon",kind,seed,method,"none",t]
            ax.plot(*r["xy"].T, color=color, lw=1.6, label=f"{t:g} s", alpha=.8)
            if not r["success"]:
                ax.scatter(*r["xy"][-1], marker="x", s=42, color=color, zorder=5)
        ax.set_title(f"{name(kind,method)}    /    {seed}")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside upper center", ncol=7, frameon=False)
    save(fig, folder, "horizon_examples.png")


def plot(folder, scenes, routes, records, summary):
    with plt.rc_context({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False, "font.size":10}):
        cost_plot(folder, records)
        case_plot(folder, scenes, routes, records)
        horizon_plot(folder, summary)
        examples(folder, scenes, routes, records)
