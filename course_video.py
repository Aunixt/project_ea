"""Render a 1080p Chinese demo video directly from the audited course traces."""
from pathlib import Path
import io
from zipfile import ZipFile
import json
import math
import time

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np

from navlab.environment.worlds import RADIUS, clearance
from navlab.methods._lidar import StaticLidar

# ---------------------------------------------------------------------------
# Visual theme (consistent with course_figures.py)
# ---------------------------------------------------------------------------
ROOT = Path("output/course_final")
DATA = ROOT / "data"
RAW = ROOT / "raw"
PREVIEW_DIR = Path("tmp/course")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
OUT_VIDEO = ROOT / "演示视频.mp4"

for font_path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"):
    if Path(font_path).exists():
        fm.fontManager.addfont(font_path)

NAVY = "#102437"
NAVY_SOFT = "#19354F"
INK = "#142E46"
TEAL = "#007E75"
TEAL_LIGHT = "#34B3A8"
GOLD = "#CF721B"
ORANGE = "#D06828"
RED = "#C3474F"
BLUE = "#3465B0"
VIOLET = "#824F95"
GRAY = "#607686"
WALL_FC = "#BBCAD4"
WALL_EC = "#849BAA"
CARD_EC = "#D3DFE8"
GRID_C = "#CFDCE5"

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "text.color": INK,
    "axes.edgecolor": "#B8CAD7",
    "axes.labelcolor": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
})

W_IN, H_IN, DPI = 16.0, 9.0, 120  # exact 1920 x 1080
FPS = 24
DT = 0.1

SCENES = json.loads((DATA / "scenes.json").read_text(encoding="utf8"))


# ---------------------------------------------------------------------------
# Data loading & interpolation helpers
# ---------------------------------------------------------------------------
def load_ep(job: str) -> dict:
    row = json.loads((RAW / job / "row.json").read_text(encoding="utf8"))
    z = np.load(RAW / job / f"{row['trace_id']}.npz", allow_pickle=False)
    sc = SCENES[f"{row['scene']}_{row['seed']}"]["scene"]
    gap = clearance(z["states"][:, :2], sc["rectangles"])
    ep = {
        "row": row,
        "scene": sc,
        "states": z["states"].astype(float),
        "applied": z["applied"].astype(float),
        "decision_ms": z["decision_ms"].astype(float),
        "global_path": z["global_path"].astype(float),
        "gap": gap,
        "gap_min_cum": np.minimum.accumulate(gap),
        "goal_dist": np.linalg.norm(z["states"][:, :2] - np.asarray(sc["goal"][:2]), axis=1),
        "t_end": float(row["steps"]) * DT,
        "steps": int(row["steps"]),
    }
    if "moving_obstacles" in z:
        ep["obs"] = z["moving_obstacles"].astype(float)
    if "replan_steps" in z:
        ep["replan_steps"] = z["replan_steps"].astype(int)
    if "replan_ok" in z:
        ep["replan_ok"] = z["replan_ok"].astype(bool)
    if "cost_choices" in z:
        ep["cost_choices"] = z["cost_choices"].astype(float)
    ep["routes"] = {
        int(k.split("_")[1]): z[k].astype(float)
        for k in z.files
        if k.startswith("route_")
    }
    return ep


def interp_angle(a0: float, a1: float, alpha: float) -> float:
    diff = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    return a0 + alpha * diff


def state_at(ep: dict, t: float) -> tuple[np.ndarray, float, float, float, float, bool]:
    """Return (pose[3], v, w, gap, goal_dist, ended) at sim time t."""
    if t >= ep["t_end"] - 1e-5:
        pose = ep["states"][-1].copy()
        v, w = (ep["applied"][-1, 0], ep["applied"][-1, 1]) if len(ep["applied"]) else (0.0, 0.0)
        return pose, float(v), float(w), float(ep["gap"][-1]), float(ep["goal_dist"][-1]), True
    n = len(ep["states"]) - 1
    f = max(0.0, min(float(n), t / DT))
    i = min(int(f), n - 1)
    alpha = f - i
    s0, s1 = ep["states"][i], ep["states"][i + 1]
    pose = np.array([
        s0[0] + alpha * (s1[0] - s0[0]),
        s0[1] + alpha * (s1[1] - s0[1]),
        interp_angle(s0[2], s1[2], alpha),
    ])
    v = float(ep["applied"][i, 0]) if i < len(ep["applied"]) else 0.0
    w = float(ep["applied"][i, 1]) if i < len(ep["applied"]) else 0.0
    gap = float(ep["gap"][i] + alpha * (ep["gap"][i + 1] - ep["gap"][i]))
    gd = float(ep["goal_dist"][i] + alpha * (ep["goal_dist"][i + 1] - ep["goal_dist"][i]))
    return pose, v, w, gap, gd, False


def min_gap_at(ep: dict, t: float) -> float:
    if t >= ep["t_end"] - 1e-5:
        return float(ep["row"]["min_clearance_m"])
    idx = min(len(ep["gap_min_cum"]) - 1, max(0, int(t / DT)))
    return float(ep["gap_min_cum"][idx])


def obs_at(ep: dict, t: float) -> tuple[np.ndarray, float]:
    obs = ep["obs"][:, 0]
    n = len(obs) - 1
    f = max(0.0, min(float(n), t / DT))
    i = min(int(f), n)
    alpha = f - i
    if i >= n:
        return obs[-1, :2].copy(), float(obs[-1, 4])
    xy = obs[i, :2] + alpha * (obs[i + 1, :2] - obs[i, :2])
    return xy, float(obs[i, 4])


def traj_up_to(ep: dict, t: float) -> np.ndarray:
    if t >= ep["t_end"] - 1e-5:
        return ep["states"][:, :2]
    n = len(ep["states"]) - 1
    f = max(0.0, min(float(n), t / DT))
    i = min(int(f), n - 1)
    alpha = f - i
    p = ep["states"][i, :2] + alpha * (ep["states"][i + 1, :2] - ep["states"][i, :2])
    return np.vstack([ep["states"][:i + 1, :2], p[None, :]])


def decision_ms_at(ep: dict, t: float) -> float:
    ms = ep["decision_ms"]
    if not len(ms):
        return 0.0
    idx = min(len(ms) - 1, max(0, int(round(t / DT))))
    return float(ms[idx])


# ---------------------------------------------------------------------------
# Fast Matplotlib blitting helpers
# ---------------------------------------------------------------------------
def new_fig(bg="white"):
    return plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=bg)


def grab_static(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()


class BlitStage:
    """Cache static background once, redraw only animated artists per frame."""

    def __init__(self, fig, dynamic_items):
        self.fig = fig
        self.items = dynamic_items  # list of (owner_ax_or_fig, artist)
        for _, art in self.items:
            art.set_animated(True)
        fig.canvas.draw()
        self.bg = fig.canvas.copy_from_bbox(fig.bbox)

    def render(self, copy: bool = False) -> np.ndarray:
        canvas = self.fig.canvas
        canvas.restore_region(self.bg)
        for owner, art in self.items:
            if art.get_visible():
                owner.draw_artist(art)
        canvas.blit(self.fig.bbox)
        rgb = np.asarray(canvas.buffer_rgba())[:, :, :3]
        return rgb.copy() if copy else rgb


def write_frames(writer, img: np.ndarray, count: int):
    for _ in range(count):
        writer.append_data(img)


def save_preview(img: np.ndarray, name: str):
    imageio.imwrite(PREVIEW_DIR / f"video_preview_{name}.png", img.copy())


def draw_arena(ax, sc, lim=(0, 20), title="", subtitle="", ticks=True):
    ax.set_facecolor("#FAFBFD")
    for x, y, w, h in sc["rectangles"]:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=WALL_FC, ec=WALL_EC, lw=0.8, zorder=2))
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[0] if len(lim) == 2 else lim[2], lim[1] if len(lim) == 2 else lim[3])
    ax.set_aspect("equal")
    if ticks:
        ax.set_xticks(range(0, 21, 5))
        ax.set_yticks(range(0, 21, 5))
        ax.tick_params(labelsize=9, pad=2)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(color=GRID_C, alpha=0.55, lw=0.7)
    ax.scatter(*sc["start"][:2], s=55, color=INK, zorder=5, edgecolors="white", linewidths=0.8)
    ax.add_patch(Circle(sc["goal"][:2], 0.3, fc="#007E75", alpha=0.14, ec=TEAL, ls="--", lw=1.0, zorder=4))
    ax.scatter(*sc["goal"][:2], s=175, color=TEAL, marker="*", zorder=6, edgecolors="white", linewidths=0.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#B4C5D3")
        sp.set_linewidth(1.0)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", color=INK, pad=10 if not subtitle else 24, loc="left")
    if subtitle:
        ax.text(0.0, 1.018, subtitle, transform=ax.transAxes, fontsize=9.5, color=GRAY, va="bottom", ha="left")


def add_chrome(fig, chapter: str, title: str, caption: str, badge_right: str = ""):
    fig.patches.append(Rectangle((0, 0.915), 1, 0.085, transform=fig.transFigure, fc=NAVY, ec="none", zorder=0))
    fig.patches.append(Rectangle((0, 0.912), 1, 0.004, transform=fig.transFigure, fc=TEAL_LIGHT, ec="none", zorder=1))
    fig.text(0.032, 0.958, chapter, fontsize=10.5, fontweight="bold", color=TEAL_LIGHT, va="center")
    fig.text(0.115, 0.958, title, fontsize=16.5, fontweight="bold", color="white", va="center")
    time_txt = fig.text(0.968, 0.958, badge_right, fontsize=12, fontweight="bold", color="#D8ECF2", va="center", ha="right")
    fig.patches.append(Rectangle((0, 0), 1, 0.072, transform=fig.transFigure, fc="#EDF3F7", ec="none", zorder=0))
    fig.patches.append(Rectangle((0, 0.072), 1, 0.002, transform=fig.transFigure, fc="#CBD8E3", ec="none", zorder=1))
    fig.text(0.032, 0.036, caption, fontsize=11.5, color=INK, va="center", ha="left")
    return time_txt


def make_robot_artists(ax, color: str, lw=2.3, ls="-", label="", show_end_x=False, radius=RADIUS):
    (trail,) = ax.plot([], [], ls, color=color, lw=lw, alpha=0.92, label=label, zorder=7)
    disc = Circle((0, 0), radius, fc=color, ec="white", lw=1.2, zorder=9, visible=False)
    ax.add_patch(disc)
    (heading,) = ax.plot([], [], "-", color="white", lw=1.5, zorder=10, visible=False)
    end_marker = ax.scatter([], [], color=color, marker="X", s=110, edgecolors="white", linewidths=0.8, zorder=11, visible=False) if show_end_x else None
    return {"ax": ax, "trail": trail, "disc": disc, "heading": heading, "end": end_marker, "color": color}


def robot_blit_items(artists):
    items = [(artists["ax"], artists["trail"]), (artists["ax"], artists["disc"]), (artists["ax"], artists["heading"])]
    if artists["end"] is not None:
        items.append((artists["ax"], artists["end"]))
    return items


def update_robot(artists, ep, t, show_x_on_fail=False):
    pts = traj_up_to(ep, t)
    pose, v, w, gap, gd, ended = state_at(ep, t)
    artists["trail"].set_data(pts[:, 0], pts[:, 1])
    artists["disc"].center = (pose[0], pose[1])
    artists["disc"].set_visible(True)
    hx = pose[0] + 0.24 * math.cos(pose[2])
    hy = pose[1] + 0.24 * math.sin(pose[2])
    artists["heading"].set_data([pose[0], hx], [pose[1], hy])
    artists["heading"].set_visible(True)
    if artists["end"] is not None:
        if ended and show_x_on_fail and not ep["row"]["success"]:
            artists["end"].set_offsets([[pose[0], pose[1]]])
            artists["end"].set_visible(True)
            artists["disc"].set_visible(False)
            artists["heading"].set_visible(False)
        else:
            artists["end"].set_visible(False)
    return pose, v, w, gap, gd, ended


def add_status_pill(ax, x, y, text="", fc=TEAL, visible=False):
    return ax.text(
        x, y, text, transform=ax.transAxes, fontsize=10, fontweight="bold", color="white",
        ha="center", va="center", visible=visible, zorder=15,
        bbox=dict(boxstyle="round,pad=0.38", fc=fc, ec="white", lw=1.0, alpha=0.95),
    )


def render_dark_card(writer, num_text, title, subtitle, points, duration_s, preview_name=None, is_hero=False):
    fig = new_fig(bg=NAVY)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=NAVY)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.add_patch(Rectangle((0, 0), 0.012, 1, fc=TEAL_LIGHT, ec="none"))
    ax.add_patch(Circle((0.92, 0.16), 0.22, fc=NAVY_SOFT, ec="none", alpha=0.7))
    ax.add_patch(Circle((0.86, 0.84), 0.13, fc=NAVY_SOFT, ec="none", alpha=0.55))

    if is_hero:
        ax.text(0.08, 0.78, "具身智能与通用智能体课程期末大作业 · 题目 A", fontsize=14, color=TEAL_LIGHT, fontweight="bold")
        ax.text(0.08, 0.635, title, fontsize=30, color="white", fontweight="bold", linespacing=1.35)
        ax.text(0.08, 0.50, subtitle, fontsize=15.5, color="#C8DBE7")
        ax.plot([0.08, 0.58], [0.435, 0.435], color=TEAL_LIGHT, lw=2.5)
        for i, (k, v) in enumerate(points):
            bx = 0.08 + i * 0.29
            ax.add_patch(FancyBboxPatch((bx, 0.23), 0.26, 0.155, boxstyle="round,pad=0.012", fc=NAVY_SOFT, ec="#2F5475", lw=1.2))
            ax.text(bx + 0.02, 0.335, k, fontsize=22, fontweight="bold", color=TEAL_LIGHT, va="center")
            ax.text(bx + 0.02, 0.268, v, fontsize=11.5, color="#D6E4ED", va="center")
        ax.text(0.08, 0.115, "小组成员：蒋锦豪（DWA）  ·  石禾言（APF）  ·  肖健（点云导航）  ·  徐贤天（整体架构 / RRT / 动态避障）", fontsize=12.5, color="#E1EDF4")
        ax.text(0.08, 0.065, "IR-SIM 2.12.1    /    画面按逐步仿真记录回放。统一评测和两组激光实验分别统计。", fontsize=10.5, color="#91ABC0")
    else:
        ax.text(0.08, 0.64, num_text, fontsize=15, color=TEAL_LIGHT, fontweight="bold")
        ax.text(0.08, 0.52, title, fontsize=32, color="white", fontweight="bold")
        ax.plot([0.08, 0.42], [0.445, 0.445], color=TEAL_LIGHT, lw=2.5)
        if subtitle:
            ax.text(0.08, 0.37, subtitle, fontsize=16, color="#CFE0EB")
        for i, p in enumerate(points):
            ax.text(0.08, 0.275 - i * 0.06, f"•  {p}", fontsize=13.5, color="#B9CFDD")

    img = grab_static(fig)
    plt.close(fig)
    if preview_name:
        save_preview(img, preview_name)
    write_frames(writer, img, int(round(duration_s * FPS)))


# ---------------------------------------------------------------------------
# Clip 1: Narrow passage 42000 (APF vs DWA + 3 obstacle weights)
# ---------------------------------------------------------------------------
def render_clip1(writer):
    render_dark_card(
        writer,
        "第 1 部分  ·  正常运行与参数对照",
        "狭窄通道通行与 DWA 障碍权重对比",
        "场景：narrow 42000（门宽 1.42 m，机器人直径 0.40 m）",
        ["左图：经典 APF（纯局部受力）vs 默认 DWA（w_o = 0.4）", "右图：局部放大窄门，对比 DWA 权重 0.1 / 0.4 / 1.0 对净距与时间的影响"],
        2.2,
    )
    apf, d01, d04, d10 = load_ep("0041"), load_ep("0061"), load_ep("0042"), load_ep("0062")

    fig = new_fig()
    time_txt = add_chrome(
        fig, "CLIP 01", "狭窄通道正常运行与障碍权重对照  ·  narrow / 42000",
        "同一张窄门地图下，DWA 比 APF 更平滑、更快通过；提高障碍权重（0.1 → 1.0）会增大居中净距，代价是通行时间略增。",
    )
    ax1 = fig.add_axes([0.045, 0.135, 0.43, 0.695])
    ax2 = fig.add_axes([0.525, 0.135, 0.43, 0.695])
    draw_arena(ax1, apf["scene"], (0, 20), "经典 APF  vs  默认 DWA", "回合 0041 / 0042  ·  全程 20 m × 20 m")
    draw_arena(ax2, d04["scene"], (6.5, 13.5), "DWA 三档障碍权重（窄门局部放大）", "回合 0061 (w=0.1) / 0042 (w=0.4) / 0062 (w=1.0)", ticks=False)
    ax2.set_xticks([7, 9, 11, 13]); ax2.set_yticks([7, 9, 11, 13]); ax2.tick_params(labelsize=9, pad=2)

    r_apf = make_robot_artists(ax1, RED, label="经典 APF")
    r_dwa = make_robot_artists(ax1, BLUE, label="默认 DWA (w_o = 0.4)")
    ax1.legend(loc="upper left", fontsize=10, frameon=True, facecolor="white", edgecolor=CARD_EC)

    w01 = make_robot_artists(ax2, "#E39B38", lw=2.6, ls="-", label="w_o = 0.1")
    w04 = make_robot_artists(ax2, BLUE, lw=2.4, ls="--", label="w_o = 0.4")
    w10 = make_robot_artists(ax2, TEAL, lw=2.4, ls="-.", label="w_o = 1.0")
    ax2.legend(loc="upper left", fontsize=10, frameon=True, facecolor="white", edgecolor=CARD_EC)

    hud1 = ax1.text(0.02, 0.03, "", transform=ax1.transAxes, fontsize=9.8, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=CARD_EC, alpha=0.94))
    hud2 = ax2.text(0.02, 0.03, "", transform=ax2.transAxes, fontsize=9.6, va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=CARD_EC, alpha=0.94))
    p_apf = add_status_pill(ax1, 0.78, 0.90, "APF 已到达  23.7 s", fc=RED)
    p_dwa = add_status_pill(ax1, 0.78, 0.81, "DWA 已到达  16.2 s", fc=BLUE)
    p_w = add_status_pill(ax2, 0.70, 0.90, "最小净距：0.404 → 0.447 → 0.463 m", fc=TEAL)

    stage = BlitStage(fig, [
        *robot_blit_items(r_apf), *robot_blit_items(r_dwa),
        *robot_blit_items(w01), *robot_blit_items(w04), *robot_blit_items(w10),
        (ax1, hud1), (ax2, hud2), (ax1, p_apf), (ax1, p_dwa), (ax2, p_w),
        (fig, time_txt),
    ])

    t_max = 23.7
    play_frames = int(round(17.5 * FPS))
    hold_frames = int(round(3.0 * FPS))
    last_img = None
    for k in range(play_frames):
        t = t_max * k / max(1, play_frames - 1)
        time_txt.set_text(f"仿真时间  {t:5.1f} s  /  {t_max:.1f} s")
        _, va, _, _, _, ea = update_robot(r_apf, apf, t)
        _, vd, _, _, _, ed = update_robot(r_dwa, d04, t)
        _, _, _, _, _, e01 = update_robot(w01, d01, t)
        _, _, _, _, _, e04 = update_robot(w04, d04, t)
        _, _, _, _, _, e10 = update_robot(w10, d10, t)
        hud1.set_text(f"经典 APF:  v={va:.2f} m/s  最小净距={min_gap_at(apf, t):.3f} m\n默认 DWA: v={vd:.2f} m/s  最小净距={min_gap_at(d04, t):.3f} m")
        hud2.set_text(
            f"w=0.1:  {'16.1 s 到达' if e01 else f't={t:.1f} s'}  最小净距={min_gap_at(d01, t):.3f} m\n"
            f"w=0.4:  {'16.2 s 到达' if e04 else f't={t:.1f} s'}  最小净距={min_gap_at(d04, t):.3f} m\n"
            f"w=1.0:  {'16.6 s 到达' if e10 else f't={t:.1f} s'}  最小净距={min_gap_at(d10, t):.3f} m"
        )
        p_apf.set_visible(ea)
        p_dwa.set_visible(ed)
        p_w.set_visible(e01 and e04 and e10)
        last_img = stage.render(copy=(k == play_frames - 1))
        writer.append_data(last_img)
    save_preview(last_img, "clip1_narrow")
    write_frames(writer, last_img, hold_frames)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Clip 2: U-shape 42000 (failure vs escape & A* global guidance)
# ---------------------------------------------------------------------------
def render_clip2(writer):
    render_dark_card(
        writer,
        "第 2 部分  ·  失败与恢复核心案例",
        "U 形凹陷：纯局部卡死 vs 脱困与全局引导",
        "场景：u_shape 42000（三面墙围成死角，唯一出口在机器人背后）",
        ["左图：经典 APF（0021）与独立 DWA（0022）走一步看一步，迎面顶墙停滞至 120 s", "中图：A* + DWA（0113）、虚拟目标 APF（0112）、沿墙 APF（0111）先背离终点再绕出"],
        2.2,
    )
    apf, dwa, esc, vir, ast = load_ep("0021"), load_ep("0022"), load_ep("0111"), load_ep("0112"), load_ep("0113")

    fig = new_fig()
    time_txt = add_chrome(
        fig, "CLIP 02", "U 形凹陷失败与恢复案例  ·  u_shape / 42000",
        "走一步看一步的纯局部方法看不到背后的出口；三种改进方法都能先远离终点绕开挡墙，其中全局 A* 引导用时最短（23.0 s）。",
    )
    ax_l = fig.add_axes([0.032, 0.14, 0.30, 0.685])
    ax_m = fig.add_axes([0.358, 0.14, 0.30, 0.685])
    ax_r = fig.add_axes([0.705, 0.175, 0.265, 0.62])

    draw_arena(ax_l, apf["scene"], (0, 20), "纯局部方法（失败）", "APF (0021) / DWA (0022)")
    draw_arena(ax_m, apf["scene"], (0, 20), "脱困与全局引导（成功）", "A*+DWA / 虚拟目标 APF / 沿墙 APF")

    ax_r.set_facecolor("#FAFBFD")
    ax_r.set_xlim(0, 120)
    ax_r.set_ylim(0, 15.5)
    ax_r.set_title("距终点距离 / m（实时曲线）", fontsize=12.5, fontweight="bold", loc="left", pad=10)
    ax_r.set_xlabel("仿真时间 / s", fontsize=10.5)
    ax_r.set_ylabel("距终点 / m", fontsize=10.5)
    ax_r.grid(color=GRID_C, alpha=0.6, lw=0.7)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.axhline(0.3, color=TEAL, ls=":", lw=1.0, alpha=0.7)
    ax_r.text(118, 0.55, "到达阈值 0.3 m", fontsize=8.5, color=TEAL, ha="right")

    ra = make_robot_artists(ax_l, RED, label="经典 APF", show_end_x=True)
    rd = make_robot_artists(ax_l, BLUE, label="独立 DWA", show_end_x=True)
    ax_l.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="white", edgecolor=CARD_EC)

    re = make_robot_artists(ax_m, GOLD, label="沿墙 APF (70.0 s)")
    rv = make_robot_artists(ax_m, TEAL, label="虚拟目标 APF (51.3 s)")
    rs = make_robot_artists(ax_m, VIOLET, label="A* + DWA (23.0 s)")
    ax_m.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="white", edgecolor=CARD_EC)

    curves = {}
    curve_items = []
    for key, c, ls, lbl in [
        ("apf", RED, "-", "APF"), ("dwa", BLUE, "--", "DWA"),
        ("esc", GOLD, "-", "沿墙 APF"), ("vir", TEAL, "-", "虚拟目标"), ("ast", VIOLET, "-", "A*+DWA"),
    ]:
        (ln,) = ax_r.plot([], [], ls, color=c, lw=2.0, label=lbl)
        curves[key] = ln
        curve_items.append((ax_r, ln))
    ax_r.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor=CARD_EC, ncol=2)

    p_fail = add_status_pill(ax_l, 0.50, 0.08, "120 s 停滞超时（距终点 6.32 / 6.25 m）", fc=RED)
    p_ast = add_status_pill(ax_m, 0.72, 0.17, "A*+DWA  23.0 s", fc=VIOLET)
    p_vir = add_status_pill(ax_m, 0.72, 0.10, "虚拟目标  51.3 s", fc=TEAL)
    p_esc = add_status_pill(ax_m, 0.72, 0.035, "沿墙 APF  70.0 s", fc=GOLD)

    stage = BlitStage(fig, [
        *robot_blit_items(ra), *robot_blit_items(rd),
        *robot_blit_items(re), *robot_blit_items(rv), *robot_blit_items(rs),
        *curve_items,
        (ax_l, p_fail), (ax_m, p_ast), (ax_m, p_vir), (ax_m, p_esc),
        (fig, time_txt),
    ])

    def curve_xy(ep, t):
        i = min(len(ep["goal_dist"]) - 1, max(0, int(t / DT)))
        return np.arange(i + 1) * DT, ep["goal_dist"][:i + 1]

    f_main = int(round(29.5 * FPS))   # 0 -> 70 s
    f_tail = int(round(2.5 * FPS))    # 70 -> 120 s fast forward
    f_hold = int(round(3.0 * FPS))
    total = f_main + f_tail
    last_img = None
    for k in range(total):
        if k < f_main:
            t = 70.0 * k / max(1, f_main - 1)
            tag = "仿真时间"
        else:
            t = 70.0 + 50.0 * (k - f_main) / max(1, f_tail - 1)
            tag = "快进至超时"
        time_txt.set_text(f"{tag}  {t:5.1f} s  /  120.0 s")
        update_robot(ra, apf, t, show_x_on_fail=True)
        update_robot(rd, dwa, t, show_x_on_fail=True)
        _, _, _, _, _, ee = update_robot(re, esc, t)
        _, _, _, _, _, ev = update_robot(rv, vir, t)
        _, _, _, _, _, ea = update_robot(rs, ast, t)
        for key, ep in (("apf", apf), ("dwa", dwa), ("esc", esc), ("vir", vir), ("ast", ast)):
            curves[key].set_data(*curve_xy(ep, t))
        p_fail.set_visible(t >= 119.5)
        p_ast.set_visible(ea)
        p_vir.set_visible(ev)
        p_esc.set_visible(ee)
        last_img = stage.render(copy=(k == total - 1))
        writer.append_data(last_img)
    save_preview(last_img, "clip2_ushape")
    write_frames(writer, last_img, f_hold)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Clip 3A: Random 42008 APF collision (slow-mo last 1.2 s)
# ---------------------------------------------------------------------------
def render_clip3a(writer):
    render_dark_card(
        writer,
        "第 3A 部分  ·  碰撞失败定位",
        "经典 APF 惯性碰撞回放（慢动作）",
        "场景：random 42008 · 回合 0017（沿墙与虚拟目标版轨迹完全相同，均在 10.8 s 碰撞）",
        ["前段正常速度播放，最后 1.2 s 自动切换为 0.25× 慢动作", "直观展示：斥力突然增大，但受加减速限制小车无法瞬间刹停"],
        2.2,
    )
    ep = load_ep("0017")
    fig = new_fig()
    time_txt = add_chrome(
        fig, "CLIP 03A", "碰撞失败回放  ·  random / 42008  ·  经典 APF（回合 0017）",
        "停滞脱困模块只在卡死后触发，无法替代每步前的制动安全检查；10.4–10.8 s 速度从 0.70 急降到 0.10 m/s 仍擦碰障碍。",
    )
    ax1 = fig.add_axes([0.045, 0.135, 0.42, 0.695])
    ax2 = fig.add_axes([0.515, 0.135, 0.44, 0.695])
    draw_arena(ax1, ep["scene"], (0, 20), "全局视图（20 m × 20 m）", "红色虚框标注右侧放大区域")
    ax1.add_patch(Rectangle((3.5, 3.8), 3.0, 3.0, fill=False, ec=RED, ls="--", lw=1.4, zorder=12))
    draw_arena(ax2, ep["scene"], (3.5, 6.5), "撞墙前最后阶段（局部放大）", "最后 1.2 s 自动 0.25× 慢动作", ticks=False)
    ax2.set_xticks([3.5, 4.5, 5.5, 6.5]); ax2.set_yticks([3.8, 4.8, 5.8, 6.8]); ax2.tick_params(labelsize=9, pad=2)

    r1 = make_robot_artists(ax1, RED, show_end_x=True)
    r2 = make_robot_artists(ax2, RED, lw=2.8, show_end_x=True)
    hud = ax2.text(0.03, 0.96, "", transform=ax2.transAxes, fontsize=10.5, va="top", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=RED, lw=1.2, alpha=0.94))
    pill = add_status_pill(ax2, 0.50, 0.08, "碰撞！t = 10.8 s   净距 = −0.0046 m", fc=RED)

    stage = BlitStage(fig, [
        *robot_blit_items(r1), *robot_blit_items(r2),
        (ax2, hud), (ax2, pill), (fig, time_txt),
    ])

    f_fast = int(round(5.2 * FPS))
    f_slow = int(round(5.0 * FPS))
    f_hold = int(round(3.3 * FPS))
    total = f_fast + f_slow
    last_img = None
    for k in range(total):
        if k < f_fast:
            t = 9.6 * k / max(1, f_fast - 1)
            spd = "正常播放"
        else:
            t = 9.6 + 1.2 * (k - f_fast) / max(1, f_slow - 1)
            spd = "0.25× 慢动作"
        time_txt.set_text(f"{spd}  |  仿真时间  {t:5.2f} s  /  10.80 s")
        update_robot(r1, ep, t, show_x_on_fail=True)
        _, v, w, gap, _, ended = update_robot(r2, ep, t, show_x_on_fail=True)
        hud.set_text(f"实际线速度 v = {v:.3f} m/s\n实际角速度 ω = {w:+.3f} rad/s\n车体表面净距 = {gap:+.4f} m")
        pill.set_visible(ended)
        last_img = stage.render(copy=(k == total - 1))
        writer.append_data(last_img)
    save_preview(last_img, "clip3a_collision")
    write_frames(writer, last_img, f_hold)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Clip 3B: Shared RRT route (RRT-Connect vs NeuPAN vs EXACT-MPPI + Lidar)
# ---------------------------------------------------------------------------
def render_clip3b(writer):
    render_dark_card(
        writer,
        "第 3B 部分  ·  共享路径与点云导航对比",
        "同一条 RRT-Connect 路线上的三种控制器",
        "场景：random 42000 · 算法种子 17（左：几何跟踪  中：NeuPAN  右：EXACT-MPPI）",
        ["两个点云方法实时叠加 240 束 / 6 m 模拟激光射线（局部只看点云）", "NeuPAN 在第 280 步（距终点 1.35 m）单步耗时 1080.46 ms，触发硬预算终止"],
        2.2,
    )
    rrt, neu, mppi = load_ep("0171"), load_ep("0172"), load_ep("0173")
    lidar = StaticLidar(rrt["scene"]["rectangles"], 240, 6.0)

    fig = new_fig()
    time_txt = add_chrome(
        fig, "CLIP 03B", "共享全局路径三方对比  ·  random / 42000（种子 17）",
        "EXACT-MPPI（1 m/s 上限）最快到达（22.8 s）；NeuPAN 安全净距更大，但本机 CPU 耗时过高，第 280 步超 1000 ms 预算终止。",
    )
    axes = [
        fig.add_axes([0.025, 0.155, 0.305, 0.67]),
        fig.add_axes([0.348, 0.155, 0.305, 0.67]),
        fig.add_axes([0.671, 0.155, 0.305, 0.67]),
    ]
    specs = [
        (rrt, BLUE, "RRT-Connect 几何跟踪", "回合 0171 · 名义 0.8 m/s", False),
        (neu, VIOLET, "NeuPAN 点云优化", "回合 0172 · 模拟激光 240 束 / 6 m", True),
        (mppi, TEAL, "EXACT-MPPI 点云采样", "回合 0173 · 模拟激光 240 束 / 6 m", True),
    ]
    robots, huds, pills, rays_col, hit_pts = [], [], [], [], []
    dyn_items = []
    for ax, (ep, color, title, sub, has_lidar) in zip(axes, specs):
        draw_arena(ax, ep["scene"], (0, 20), title, sub)
        if len(ep["global_path"]):
            ax.plot(*ep["global_path"].T, ":", color=GRAY, lw=1.4, label="共享 RRT 路线", zorder=4)
        if has_lidar:
            lc = LineCollection([], colors=color, linewidths=0.55, alpha=0.22, zorder=5)
            ax.add_collection(lc)
            sc_pts = ax.scatter([], [], s=5, color=color, alpha=0.7, zorder=6)
            rays_col.append(lc); hit_pts.append(sc_pts)
            dyn_items.extend([(ax, lc), (ax, sc_pts)])
        else:
            rays_col.append(None); hit_pts.append(None)
        rb = make_robot_artists(ax, color, label=title, show_end_x=(ep is neu))
        robots.append(rb)
        dyn_items.extend(robot_blit_items(rb))
        hud = ax.text(0.02, 0.025, "", transform=ax.transAxes, fontsize=9.2, va="bottom",
                      bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=CARD_EC, alpha=0.94))
        huds.append(hud)
        pill = add_status_pill(ax, 0.50, 0.90, "", fc=color)
        pills.append(pill)
        dyn_items.extend([(ax, hud), (ax, pill)])
    dyn_items.append((fig, time_txt))

    stage = BlitStage(fig, dyn_items)

    t_max = 28.2
    play_frames = int(round(22.5 * FPS))
    hold_frames = int(round(3.8 * FPS))
    last_img = None
    for k in range(play_frames):
        t = t_max * k / max(1, play_frames - 1)
        time_txt.set_text(f"仿真时间  {t:5.1f} s  /  {t_max:.1f} s")
        for idx, (ep, _, _, _, has_lidar) in enumerate(specs):
            pose, v, _, gap, _, ended = update_robot(robots[idx], ep, t, show_x_on_fail=(ep is neu))
            ms = decision_ms_at(ep, min(t, ep["t_end"]))
            if has_lidar:
                pts = lidar.points(pose)
                if pts is not None and pts.shape[1] > 0:
                    xy = pts.T
                    sub_xy = xy[::4]
                    segs = np.stack([np.repeat(pose[:2][None, :], len(sub_xy), axis=0), sub_xy], axis=1)
                    rays_col[idx].set_segments(segs)
                    hit_pts[idx].set_offsets(xy)
                else:
                    rays_col[idx].set_segments([])
                    hit_pts[idx].set_offsets(np.empty((0, 2)))
            huds[idx].set_text(f"v={v:.2f} m/s  当前净距={gap:.3f} m\n当步耗时={ms:6.1f} ms")
            if ended:
                if ep is neu:
                    pills[idx].set_text("超预算终止!  1080.46 ms (距终点 1.35 m)")
                    pills[idx].get_bbox_patch().set_facecolor(RED)
                else:
                    pills[idx].set_text(f"已到达  {ep['t_end']:.1f} s")
                pills[idx].set_visible(True)
            else:
                pills[idx].set_visible(False)
        last_img = stage.render(copy=(k == play_frames - 1))
        writer.append_data(last_img)
    save_preview(last_img, "clip3b_pointcloud")
    write_frames(writer, last_img, hold_frames)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Clip 4A: Crossing 43000 + Permanent door closed 43000
# ---------------------------------------------------------------------------
def render_clip4a(writer):
    render_dark_card(
        writer,
        "第 4A 部分  ·  动态避障与不可达压力测试",
        "开放横穿避让与永久封门安全停等",
        "场景：crossing 43000（0711）与 door_closed 43000（0892）",
        ["左图：移动障碍不知未来计划，仅凭当前速度做 2 s 外推并主动绕让", "右图：唯一通道被永久封死时，持续安全停等而不强行撞墙"],
        2.2,
    )
    cr, cl = load_ep("0711"), load_ep("0892")

    fig = new_fig()
    time_txt = add_chrome(
        fig, "CLIP 04A", "动态避障与永久封闭压力测试  ·  种子 43000（算法种子 17）",
        "开放场地中在线 RRT 平稳避开横穿障碍（16.4 s）；永久封门下反复重规划无解后安全停等至超时，全程零碰撞。",
    )
    ax1 = fig.add_axes([0.045, 0.135, 0.43, 0.695])
    ax2 = fig.add_axes([0.525, 0.135, 0.43, 0.695])
    draw_arena(ax1, cr["scene"], (0, 20), "横穿避让  ·  crossing 43000", "在线 RRT（回合 0711）")
    draw_arena(ax2, cl["scene"], (0, 20), "永久封闭  ·  door_closed 43000", "自适应 RRT（回合 0892）· 无侧门不可达")

    for ax, ep in ((ax1, cr), (ax2, cl)):
        if len(ep["global_path"]):
            ax.plot(*ep["global_path"].T, ":", color=GRAY, lw=1.4, label="初始 RRT 路线", zorder=4)

    r1 = make_robot_artists(ax1, BLUE, label="机器人")
    r2 = make_robot_artists(ax2, ORANGE, label="机器人")
    o1_c = Circle((0, 0), 0.30, fc=RED, ec="white", lw=1.0, zorder=8)
    o2_c = Circle((0, 0), 0.37, fc=RED, ec="white", lw=1.0, zorder=8)
    ax1.add_patch(o1_c); ax2.add_patch(o2_c)
    (o1_tr,) = ax1.plot([], [], "--", color=RED, lw=1.3, alpha=0.8, label="移动障碍")
    (o2_tr,) = ax2.plot([], [], "--", color=RED, lw=1.3, alpha=0.8, label="堵门障碍")
    ax1.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", edgecolor=CARD_EC)
    ax2.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", edgecolor=CARD_EC)

    p1 = add_status_pill(ax1, 0.72, 0.90, "已到达  16.4 s  (无碰撞)", fc=TEAL)
    p2 = add_status_pill(ax2, 0.66, 0.90, "安全停等至 120 s（零碰撞）", fc=GOLD)

    stage = BlitStage(fig, [
        *robot_blit_items(r1), *robot_blit_items(r2),
        (ax1, o1_tr), (ax2, o2_tr), (ax1, o1_c), (ax2, o2_c),
        (ax1, p1), (ax2, p2), (fig, time_txt),
    ])

    f_play = int(round(10.0 * FPS))
    f_hold = int(round(2.5 * FPS))
    last_img = None
    for k in range(f_play):
        frac = k / max(1, f_play - 1)
        t1 = 16.4 * frac
        t2 = 22.0 * frac if frac < 0.8 else 22.0 + 98.0 * (frac - 0.8) / 0.2
        time_txt.set_text(f"横穿 {t1:4.1f} s  |  封门 {t2:5.1f} s")
        update_robot(r1, cr, t1)
        update_robot(r2, cl, t2)
        ox1, rad1 = obs_at(cr, t1); ox2, rad2 = obs_at(cl, t2)
        o1_c.center = ox1; o1_c.set_radius(rad1)
        o2_c.center = ox2; o2_c.set_radius(rad2)
        i1 = min(len(cr["obs"]) - 1, int(t1 / DT))
        i2 = min(len(cl["obs"]) - 1, int(t2 / DT))
        o1_tr.set_data(cr["obs"][:i1 + 1, 0, 0], cr["obs"][:i1 + 1, 0, 1])
        o2_tr.set_data(cl["obs"][:i2 + 1, 0, 0], cl["obs"][:i2 + 1, 0, 1])
        p1.set_visible(t1 >= 16.35)
        p2.set_visible(t2 >= 18.0)
        last_img = stage.render(copy=(k == f_play - 1))
        writer.append_data(last_img)
    save_preview(last_img, "clip4a_dynamic")
    write_frames(writer, last_img, f_hold)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Clip 4B: Door detour 43000 (online vs cached replanning + velocity timeline)
# ---------------------------------------------------------------------------
def render_clip4b(writer):
    render_dark_card(
        writer,
        "第 4B 部分  ·  堵门在线重规划核心对比",
        "持续堵门可绕行：固定等待 vs 自适应代价与缓存",
        "场景：door_detour 43000 · 算法种子 17（中央门被堵死，上方留有侧面出口）",
        ["在线 RRT（0831）：等待后在 8.2 s 重规划切路，24.5 s 到达", "自适应 RRT（0832）：6.7 s 暂缓切路，8.7 s 复用缓存切换，25.0 s 到达"],
        2.2,
    )
    on, ca = load_ep("0831"), load_ep("0832")

    fig = new_fig()
    time_txt = add_chrome(
        fig, "CLIP 04B", "持续堵门在线重规划对比  ·  door_detour / 43000（种子 17）",
        "两者都成功识别堵门、安全刹停并改道绕旁门到达；自适应策略因 6.7 s 估算等待代价偏低而推迟换路，整体慢约 0.5 s。",
    )
    ax1 = fig.add_axes([0.04, 0.33, 0.435, 0.505])
    ax2 = fig.add_axes([0.525, 0.33, 0.435, 0.505])
    ax_v = fig.add_axes([0.045, 0.138, 0.91, 0.14])

    draw_arena(ax1, on["scene"], (0, 20), "在线 RRT（固定等待）", "回合 0831  ·  8.2 s 切换绕行路线")
    draw_arena(ax2, ca["scene"], (0, 20), "自适应 RRT（代价权衡 + 缓存）", "回合 0832  ·  6.7 s 暂缓 → 8.7 s 切换")

    ax1.plot(*on["global_path"].T, ":", color=GRAY, lw=1.4, label="原全局路线", zorder=4)
    ax2.plot(*ca["global_path"].T, ":", color=GRAY, lw=1.4, label="原全局路线", zorder=4)
    (rt1,) = ax1.plot([], [], "--", color=BLUE, lw=2.0, alpha=0.85, label="重规划新路线", zorder=5)
    (rt2,) = ax2.plot([], [], "--", color=ORANGE, lw=2.0, alpha=0.85, label="重规划新路线", zorder=5)

    r1 = make_robot_artists(ax1, BLUE, label="在线 RRT")
    r2 = make_robot_artists(ax2, ORANGE, label="自适应 RRT")
    o1_c = Circle((0, 0), 0.37, fc=RED, ec="white", lw=1.0, zorder=8)
    o2_c = Circle((0, 0), 0.37, fc=RED, ec="white", lw=1.0, zorder=8)
    ax1.add_patch(o1_c); ax2.add_patch(o2_c)
    (o1_tr,) = ax1.plot([], [], "--", color=RED, lw=1.2, alpha=0.75)
    (o2_tr,) = ax2.plot([], [], "--", color=RED, lw=1.2, alpha=0.75)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor=CARD_EC)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor=CARD_EC)

    p1 = add_status_pill(ax1, 0.72, 0.90, "", fc=BLUE)
    p2 = add_status_pill(ax2, 0.70, 0.90, "", fc=ORANGE)

    ax_v.set_facecolor("#FAFBFD")
    ax_v.set_xlim(0, 25.5)
    ax_v.set_ylim(-0.06, 1.48)
    ax_v.set_yticks([0.0, 0.5, 1.0])
    ax_v.set_ylabel("线速度\nm/s", fontsize=9.5)
    ax_v.set_xlabel("仿真时间 / s", fontsize=9.5, labelpad=3)
    ax_v.grid(color=GRID_C, alpha=0.6, lw=0.7)
    ax_v.spines["top"].set_visible(False)
    ax_v.spines["right"].set_visible(False)
    (lv1,) = ax_v.plot([], [], color=BLUE, lw=2.0, label="在线 RRT 速度")
    (lv2,) = ax_v.plot([], [], color=ORANGE, lw=2.0, ls="--", label="自适应 RRT 速度")
    mk_67 = ax_v.axvline(6.7, color=ORANGE, ls=":", lw=1.4, visible=False)
    mk_82 = ax_v.axvline(8.2, color=BLUE, ls=":", lw=1.4, visible=False)
    mk_87 = ax_v.axvline(8.7, color=ORANGE, ls="-.", lw=1.4, visible=False)
    lbl_67 = ax_v.text(6.6, 1.42, "6.7 s 暂缓 (等16.6<绕19.1)", fontsize=8.3, color=ORANGE, ha="right", va="top", visible=False)
    lbl_82 = ax_v.text(8.12, 0.48, "8.2 s 换路", fontsize=8.3, color=BLUE, ha="right", va="center", visible=False)
    lbl_87 = ax_v.text(8.85, 1.42, "8.7 s 缓存换路 (等20.6>绕19.1)", fontsize=8.3, color=ORANGE, ha="left", va="top", visible=False)
    ax_v.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white", edgecolor=CARD_EC, ncol=2)

    stage = BlitStage(fig, [
        (ax1, rt1), (ax2, rt2),
        (ax1, o1_tr), (ax2, o2_tr), (ax1, o1_c), (ax2, o2_c),
        *robot_blit_items(r1), *robot_blit_items(r2),
        (ax1, p1), (ax2, p2),
        (ax_v, lv1), (ax_v, lv2),
        (ax_v, mk_67), (ax_v, mk_82), (ax_v, mk_87),
        (ax_v, lbl_67), (ax_v, lbl_82), (ax_v, lbl_87),
        (fig, time_txt),
    ])

    t_max = 25.0
    play_frames = int(round(24.0 * FPS))
    hold_frames = int(round(4.0 * FPS))
    mid_k = int(round(play_frames * 0.48))
    last_img = None
    for k in range(play_frames):
        t = t_max * k / max(1, play_frames - 1)
        time_txt.set_text(f"仿真时间  {t:5.1f} s  /  {t_max:.1f} s")
        _, _, _, _, _, e1 = update_robot(r1, on, t)
        _, _, _, _, _, e2 = update_robot(r2, ca, t)
        ox1, rad1 = obs_at(on, t); ox2, rad2 = obs_at(ca, t)
        o1_c.center = ox1; o1_c.set_radius(rad1)
        o2_c.center = ox2; o2_c.set_radius(rad2)
        i1 = min(len(on["obs"]) - 1, int(t / DT))
        i2 = min(len(ca["obs"]) - 1, int(t / DT))
        o1_tr.set_data(on["obs"][:i1 + 1, 0, 0], on["obs"][:i1 + 1, 0, 1])
        o2_tr.set_data(ca["obs"][:i2 + 1, 0, 0], ca["obs"][:i2 + 1, 0, 1])

        if t >= 8.2:
            rt1.set_data(on["routes"][82][:, 0], on["routes"][82][:, 1])
        if t >= 8.7:
            rt2.set_data(ca["routes"][87][:, 0], ca["routes"][87][:, 1])

        v_i1 = min(len(on["applied"]), max(0, int(t / DT)))
        v_i2 = min(len(ca["applied"]), max(0, int(t / DT)))
        lv1.set_data(np.arange(v_i1) * DT, on["applied"][:v_i1, 0])
        lv2.set_data(np.arange(v_i2) * DT, ca["applied"][:v_i2, 0])

        mk_67.set_visible(t >= 6.7); lbl_67.set_visible(t >= 6.7)
        mk_82.set_visible(t >= 8.2); lbl_82.set_visible(t >= 8.2)
        mk_87.set_visible(t >= 8.7); lbl_87.set_visible(t >= 8.7)

        if e1:
            p1.set_text("已到达  24.5 s"); p1.get_bbox_patch().set_facecolor(TEAL); p1.set_visible(True)
        elif t >= 8.2:
            p1.set_text("已重规划绕行 (route_82)"); p1.get_bbox_patch().set_facecolor(BLUE); p1.set_visible(True)
        elif t >= 5.0:
            p1.set_text("安全刹停等待中…"); p1.get_bbox_patch().set_facecolor(GOLD); p1.set_visible(True)
        else:
            p1.set_visible(False)

        if e2:
            p2.set_text("已到达  25.0 s"); p2.get_bbox_patch().set_facecolor(TEAL); p2.set_visible(True)
        elif t >= 8.7:
            p2.set_text("缓存复用换路 (route_87)"); p2.get_bbox_patch().set_facecolor(ORANGE); p2.set_visible(True)
        elif t >= 6.7:
            p2.set_text("6.7 s 暂缓切路，继续观察…"); p2.get_bbox_patch().set_facecolor(GOLD); p2.set_visible(True)
        else:
            p2.set_visible(False)

        last_img = stage.render(copy=(k == mid_k or k == play_frames - 1))
        writer.append_data(last_img)
        if k == mid_k:
            save_preview(last_img, "clip4b_detour_mid")
    save_preview(last_img, "clip4b_detour_end")
    write_frames(writer, last_img, hold_frames)
    plt.close(fig)


# ---------------------------------------------------------------------------
def render_scan_comparison(writer):
    """Replay three logged runs with the measured time of each cell update."""
    root = Path("results/cross_20261225/raw")
    variants = [
        ("course", "astar_dwa_wide_s17", "A* + DWA", "预测 3 秒", RED),
        ("short", "astar_dwa_wide_s17_h1.5_w0", "A* + DWA", "预测 1.5 秒", BLUE),
        ("course", "astar_mppi_wide_s17", "A* + EXACT-MPPI", "采样控制", TEAL),
    ]
    fig = new_fig()
    timer = add_chrome(fig, "CLIP 05", "只用激光找路，哪辆车会在转弯处绕圈？  ·  随机图 42002",
                       "灰色为尚未观测的区域，深色为已探测的障碍。虚线是当前引导路线，实线是行驶轨迹。三车均使用算法种子 17。")
    fig.text(.035, .855, "每步扫描 240 束，量程 6 米。三车起初走同一条路线，随后各自建图、重新规划。",
             fontsize=13, color=INK)
    items = []
    panels = []
    for j, (batch, tag, title, detail, color) in enumerate(variants):
        group = "cross_" + batch
        with ZipFile(root / (group + ".zip")) as archive:
            blob = archive.read(f"{group}/traces/random_42002__lidar_cross__{tag}.npz")
        with np.load(io.BytesIO(blob)) as trace:
            states, seen, hit = trace["states"], trace["first_seen"].T, trace["first_hit"].T
            guides = {int(t): trace[f"route_{t}"] for t in trace["route_ticks"]}
        scene = SCENES["random_42002"]["scene"]
        x = .034 + j * .323
        ax = fig.add_axes([x, .201, .285, .507])
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 20)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, loc="left", color=color, fontsize=14.5, fontweight="bold", pad=11)
        ax.set_title(detail, loc="right", color=GRAY, fontsize=10.3, pad=11)
        grid = np.zeros((*seen.shape, 3), dtype=np.uint8)
        current = ax.imshow(grid, origin="lower", extent=(0, 20, 0, 20), interpolation="nearest")
        goal = ax.scatter(*scene["goal"][:2], s=175, marker="*", color=TEAL, edgecolors="white")
        start = ax.scatter(*states[0, :2], s=42, color=INK)
        guide, = ax.plot([], [], "--", lw=1.7, color="#907942")
        trail, = ax.plot([], [], lw=2.4, color=color)
        dot, = ax.plot([], [], "o", ms=9, color=color, mec="white", mew=1.2)
        label = fig.text(x + .1425, .134, "", ha="center", fontsize=13.5, color=color, fontweight="bold")
        items.extend((ax, art) for art in (current, goal, start, guide, trail, dot))
        items.append((fig, label))
        panels.append((states, seen, hit, guides, grid, current, guide, trail, dot, label))
    items.append((fig, timer))
    stage = BlitStage(fig, items)
    for frame in range(int(16.5 * FPS) + 1):
        elapsed = frame / FPS
        t = 2.5 * elapsed if elapsed <= 12 else 30 + (elapsed - 12) * 20
        timer.set_text(f"仿真 {t:5.1f} s    /    {2.5 if elapsed <= 12 else 20:g} 倍速")
        for states, seen, hit, guides, grid, current, guide, trail, dot, label in panels:
            n = min(round(t / DT), len(states) - 1)
            grid[:] = [211, 223, 231]
            grid[(seen >= 0) & (seen <= n)] = [250, 252, 254]
            grid[(hit >= 0) & (hit <= n)] = [32, 57, 78]
            current.set_data(grid)
            route = guides[max(k for k in guides if k <= n)]
            guide.set_data(*route.T[:2])
            trail.set_data(*states[:n+1, :2].T)
            dot.set_data([states[n, 0]], [states[n, 1]])
            if n == len(states) - 1:
                arrived = np.linalg.norm(states[-1, :2] - scene["goal"][:2]) < .3
                label.set_text(f"{'到达' if arrived else '超时'}    {n*DT:.1f} 秒")
                guide.set_visible(False)
            else:
                label.set_text(f"已观测场地    {np.mean((seen >= 0) & (seen <= n)):.0%}")
        image = stage.render(copy=True)
        writer.append_data(image)
        if frame in (0, 6 * FPS, 12 * FPS, int(16.5 * FPS)):
            save_preview(image, f"scan_{frame}")
    write_frames(writer, image, 2 * FPS - 1)
    plt.close(fig)


# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.perf_counter()
    writer = imageio.get_writer(
        str(OUT_VIDEO),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        ffmpeg_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"],
        macro_block_size=2,
    )
    try:
        render_dark_card(
            writer,
            "",
            "面向复杂静态与动态环境的\n移动机器人避障导航算法研究",
            "从已知地图避障到只用激光探索未知环境",
            [
                ("920 回合", "统一评测  ·  11 种方法"),
                ("870 回合", "激光探索与全图对照，另测极窄门"),
                ("1,010 回合", "规划器与局部控制器交叉实验"),
            ],
            7.0,
            preview_name="intro",
            is_hero=True,
        )
        print("Rendered intro", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_clip1(writer)
        print("Rendered clip1", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_clip2(writer)
        print("Rendered clip2", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_clip3a(writer)
        print("Rendered clip3a", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_clip3b(writer)
        print("Rendered clip3b", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_clip4a(writer)
        print("Rendered clip4a", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_clip4b(writer)
        print("Rendered clip4b", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_scan_comparison(writer)
        print("Rendered scan comparison", round(time.perf_counter() - t0, 1), "s", flush=True)
        render_dark_card(
            writer,
            "总结  ·  核心发现",
            "地图信息决定了可用的导航策略",
            "第三小组    /    完整数据、源码与交互回放见提交包",
            [
                "10 张 U 形图上，两种局部基线均被困。加入绕行目标后，三种改进均全部通过。",
                "共用全图路线时，纯追踪和 EXACT-MPPI 均完成 90/90，NeuPAN 需关注决策耗时。",
                "持续堵门时，两种策略换路后走法一致，自适应版平均多等了 0.88 秒。",
                "只用激光时，A* 配合短窗 DWA 通过了 42002，却在另一张随机图 64007 上超时。",
            ],
            6.5,
            preview_name="outro",
        )
    finally:
        writer.close()

    size_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"DONE: {OUT_VIDEO} ({size_mb:.2f} MB) in {time.perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
