"""Development fixtures, unseen layouts and paired method order for the RRT follow-up."""
import math

import numpy as np

from navlab.environment.obstacles import DYNAMIC_KINDS
from navlab.environment.worlds import Scene, generate
from navlab.evaluation.p1_maps import gates, moving_case
from navlab.evaluation.runner import KINDS
from navlab.methods import load_method
from navlab.observation import MovingObstacle


def triple(i, *, holdout=False):
    if holdout:
        rng = np.random.default_rng(8100+i)
        xs = [5., 10., 15.] + rng.uniform(-.4, .4, 3)
        ys = rng.uniform([10., 4., 11.], [15., 8., 16.])
        widths = rng.uniform(.86, 1.20, 3)
        thicknesses = rng.uniform(.6, 1.3, 3)
    else:
        xs = [5., 10., 15.]
        ys = [13+.33*i, 6.3-.31*i, 12.8+.26*i]
        widths = [.88+(i%5)*.06]*3
        thicknesses = [1.]*3
    rectangles = []
    for x, y, width, thickness in zip(xs, ys, widths, thicknesses):
        low, high = y-width/2, y+width/2
        rectangles.extend([[x, low/2, thickness, low], [x, (20+high)/2, thickness, 20-high]])
    rectangles = np.asarray(rectangles, dtype=float).tolist()
    start, goal = [1.5, 2., 0.], [18.5, 2., 0.]
    if i%2:
        rectangles = [[20-y, x, h, w] for x, y, w, h in rectangles]
        start, goal = [18., 1.5, math.pi/2], [18., 18.5, math.pi/2]
    if holdout:
        return Scene("jitter", 8100+i, start, goal, rectangles)
    return Scene("triple", 7000+i, start, goal, rectangles)


def two_crossings(i):
    rng = np.random.default_rng(8200+i)
    obstacles = []
    for j, x in enumerate((7., 13.)):
        speed = (-1)**(i+j)*rng.uniform(.35, .7)
        y = 10-speed*(x-2+.5)+rng.uniform(-.5, .5)
        obstacles.append(MovingObstacle(j, (x, y), (0., speed), .3))
    scene = Scene("two_crossings", 8200+i, [2., 10., 0.], [18., 10., 0.], [])
    return scene, tuple(obstacles)


def blocks():
    for i in range(10):
        for seed in (11, 12, 13):
            yield "double", gates(i, .9, True), (), seed
            yield "triple", triple(i), (), seed
    for i in range(15):
        yield "jitter", triple(i, holdout=True), (), 31
    for kind in KINDS:
        for seed in range(8000, 8005):
            yield "static", generate(kind, seed), (), 31
    for kind in DYNAMIC_KINDS:
        for i in range(10):
            yield "single", *moving_case(kind, i), 17
    for i in range(15):
        yield "two", *two_crossings(i), 31


def schedule():
    rng = np.random.default_rng(1712)
    for suite, scene, movers, seed in blocks():
        variants = ("rrt_predictive", "rrt_guarded") if movers else ("rrt_adaptive", "rrt_guided")
        for method in rng.permutation(variants).tolist():
            budget = 5000 if movers or suite == "static" else 200
            yield suite, scene, movers, seed, method, load_method(method).Parameters(max_iterations=budget)
