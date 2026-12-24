"""Static hidden-map challenge fixtures, separate from the original 10 maps."""
from math import pi

import numpy as np

from navlab.environment.worlds import Scene, astar, generate


STRESS = ("trap", "slalom", "detour")
FORKS = ("fork_top", "fork_middle", "fork_bottom")


def fixture(kind, seed):
    if kind not in STRESS + FORKS:
        return generate(kind, seed)
    rng = np.random.default_rng(seed)
    if kind in FORKS:
        # Three worlds share the same corridor geometry and initial scans.
        # Only the remote wall changes. Do not couple the algorithm seed to kind.
        x, entry = rng.uniform(13., 14.), rng.uniform(4.4, 5.1)
        gap, half = rng.uniform(2.2, 3.), rng.uniform(1.65, 2.05)
        walls = [[(x+entry)/2, 10.+d*half, x-entry, .6] for d in (-1, 1)]
        lo = dict(fork_top=20.-gap, fork_bottom=0., fork_middle=10.-gap/2)[kind]
        hi = lo + gap
        if lo > 1.e-6:
            walls.append([x, lo/2, .6, lo])
        if hi < 20.-1.e-6:
            walls.append([x, (hi+20.)/2, .6, 20.-hi])
        start, goal = [2., 10., 0.], [18., 10., 0.]
    elif kind == "trap":
        # Deep blind pocket. The exit is behind the start and out of laser range.
        x = rng.uniform(8.8, 11.2)
        w = rng.uniform(3.6, 6.)
        bottom, top = rng.uniform(2., 3.5), rng.uniform(13., 14.)
        walls = [[x, top, w+.6, .6],
                 *[[x+d*w/2, (top+bottom)/2, .6, top-bottom] for d in (-1, 1)]]
        start, goal = [x+rng.uniform(-.5, .5), 11., pi/2], [x, 18., 0.]
    elif kind == "slalom":
        # Full-height screens have single alternating openings out of direct sight.
        walls = []
        for j, x in enumerate((5., 10., 15.)):
            y = rng.uniform(4., 6.)
            y = 20-y if (seed+j) % 2 else y
            gap = rng.uniform(1.8, 2.6)
            lo, hi = y-gap/2, y+gap/2
            walls.extend([[x, lo/2, .8, lo], [x, (hi+20)/2, .8, 20-hi]])
        start, goal = [1.5, 10., 0.], [18.5, 10., 0.]
    else:
        # A tempting central hallway ends blindly. A bypass is accessible
        # BEFORE entering it. Alternate which side of the barrier is open.
        x, entry = rng.uniform(12., 14.), rng.uniform(4.2, 5.2)
        gap, half = rng.uniform(2., 3.4), rng.uniform(1.4, 2.2)
        walls = [[x, (20-gap)/2, .6, 20-gap],
                 *[[(x+entry)/2, 10.+d*half, x-entry, .6] for d in (-1, 1)]]
        if seed % 2:
            walls = [[cx, 20-y, w, h] for cx, y, w, h in walls]
        start, goal = [2., 10., 0.], [18., 10., 0.]
    scene = Scene(kind, seed, start, goal, walls)
    astar(scene)  # Test construction only; the returned path is never used.
    return scene
