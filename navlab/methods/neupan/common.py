"""Shared, deterministic assignment-A geometry and planner settings."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RADIUS = 0.2
SIDES = 16
MODEL = HERE / "model" / "circle_r020_16gon.pth"


def robot_config():
    # A circumscribed polygon contains the entire simulator circle.
    angles = np.arange(SIDES) * 2 * np.pi / SIDES
    vertices = (RADIUS / np.cos(np.pi / SIDES) *
                np.column_stack([np.cos(angles), np.sin(angles)])).tolist()
    return dict(kinematics="diff", vertices=vertices, max_speed=[1.0, 1.5],
                min_speed=[0.0, -1.5], max_acce=[1.0, 3.0],
                normalize_halfspaces=True, name="circle_r020_16gon")


def planner_config():
    return dict(receding=20, step_time=0.1, ref_speed=0.8,
                device="cpu", time_print=False, collision_threshold=0.04,
                robot=robot_config(),
                ipath=dict(waypoints=[[18, 18, 0]], curve_style="line",
                           arrive_threshold=0.25, close_threshold=0.1,
                           ind_range=10, arrive_index_threshold=1),
                pan=dict(iter_num=2, dune_max_num=180, nrmp_max_num=20,
                         dune_checkpoint=str(MODEL), iter_threshold=0.01),
                adjust=dict(q_s=[0.8, 0.8, 0.05], p_u=1.0, eta=10.0, d_max=0.45,
                            d_min=0.15, ro_obs=600, bk=0.1, solver="CLARABEL"))
