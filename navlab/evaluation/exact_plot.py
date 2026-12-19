"""Visualize per-map paired differences in steering changes and duration."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .point_cloud_report import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.output / "vs_pursuit.csv")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                                   "DejaVu Sans") if f in fonts]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    fig.subplots_adjust(top=.70, bottom=.20, wspace=.27, left=.085, right=.965)
    fig.text(.06, .895, "同一条 RRT 路径上，转向变化和通行时间如何取舍？", fontsize=17, weight="bold")
    fig.text(.06, .82, "每点对应一张图，纵轴为 EXACT-MPPI 减去 Pure Pursuit（1 m/s）。负值表示转向变化更小。", fontsize=10, color="#475569")
    for ax, run, cfg, title in zip(axes, ("cpu_profiles", "cpu_paired"),
                                   ("circle-128-15-cruise", "circle-512-15-paired"),
                                   ("巡航版 · 128 条采样", "限速与左右配对版 · 512 条采样")):
        ax.set_title(title, fontsize=11, loc="left", pad=10)
        ax.axvline(0, color="#94a3b8", lw=.9)
        ax.axhline(0, color="#94a3b8", lw=.9)
        for key, name, color, marker in (("random", "随机障碍", "#0369a1", "o"),
                                         ("u_shape", "U 形", "#cf580e", "^"),
                                         ("narrow", "窄门", "#047857", "s")):
            group = [r for r in rows if r["run"] == run and r["config"] == cfg and
                     r["scene"] == key and int(r["success"]) and int(r["pp_success"])]
            assert len(group) == 10
            x, y = np.array([[float(r[f]) - float(r["pp_" + f]) for r in group]
                             for f in ("sim_time_s", "rms_angular_accel")])
            ax.scatter(x, y, color=color, marker=marker, label=name, s=43, alpha=.76,
                       edgecolors="white", linewidths=.55)
        ax.set_xlabel("通行时间差（秒）")
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    ymin, ymax = zip(*(ax.get_ylim() for ax in axes))
    for ax in axes:
        ax.set_ylim(min(ymin) - .08, max(ymax) + .03)
    axes[0].set_ylabel("角加速度均方根差（rad/s²）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(args.output / "tradeoff.png", dpi=155)


if __name__ == "__main__":
    main()
