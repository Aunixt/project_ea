"""Plot full-speed PP, old and new paired EXACT-MPPI per random seed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .exact_speed_report import LABELS, SETS, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                                   "DejaVu Sans") if f in fonts]
    plt.rcParams["axes.unicode_minus"] = False
    rows = read(root / "summary.csv")
    rows = {(int(r["group"]), r["config"]): r for r in rows if r["group"].isdigit()}
    seeds = [s for _, subset in SETS.values() for s in subset]
    y = np.arange(len(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 5.3))
    fig.subplots_adjust(left=.12, right=.97, top=.72, bottom=.16, wspace=.23)
    fig.text(.044, .91, "更快的配对采样能否保留转向平稳性和净距？", fontsize=17, weight="bold")
    fig.text(.044, .84, "每行对应一个随机种子，每个点为 30 张地图的均值。虚线下方为 30 张新地图。", fontsize=10, color="#334155")
    fields = ("mean_sim_time_s", "mean_angular_rms", "mean_min_clearance_m")
    titles = ("通行时间（秒）↓", "角加速度均方根（rad/s²）↓", "最小净距（米）↑")
    styles = [("Pure Pursuit  1 m/s", "#1868ac", "s", -.16),
              ("原配对版", "#a46220", "^", 0), ("提速配对版", "#00806d", "o", .16)]
    for i, (ax, field, title) in enumerate(zip(axes, fields, titles)):
        ax.set_title(title, pad=10, fontsize=11, loc="left")
        ax.set_ylim(7.65, -.65)
        ax.axhline(4.5, ls="--", color="#94a3b8", lw=1)
        ax.grid(axis="x", color="#e2e8f0", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks(y, [str(s) for s in seeds] if i == 0 else [""] * len(y))
        ax.tick_params(axis="y", length=0, pad=9)
        ax.tick_params(axis="x", labelsize=9)
        for label, (name, color, symbol, offset) in zip(LABELS, styles):
            vals = [float(rows[s, label][field]) for s in seeds]
            ax.scatter(vals, y+offset, c=color, marker=symbol, label=name, s=42,
                       linewidths=.55, edgecolors="white", zorder=3)
        ax.margins(x=.10)
    axes[0].set_ylabel("随机种子", labelpad=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(root / "by_seed.png", dpi=160)


if __name__ == "__main__":
    main()
