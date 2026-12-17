"""Cost-aware replanning with exact reuse while the robot and forecast are unchanged."""
from ..rrt_connect import rrt_connect
from ..rrt_cost import CostAware, Parameters


class Cached(CostAware):
    def __init__(self, *args):
        super().__init__(*args)
        self.pending = None
        self.hits = 0

    def _should_search(self, now, stopped, later):
        if self.wait_since is None:
            self.pending = None
            return False
        # Give moving traffic a chance to leave before paying for a search.
        if not stopped and now-self.wait_since < self.options.stall_seconds:
            return False
        return super()._should_search(now, stopped, later)

    def _find_route(self, snapshot, parameters, seed):
        # Goal and planning margins are fixed per controller. Include every
        # static and predicted rectangle. Never reuse a failed search.
        key = (tuple(snapshot.start), tuple(map(tuple, snapshot.rectangles)))
        if self.pending is not None and key == self.pending[0]:
            self.hits += 1
            return self.pending[1]
        self.pending = None
        path = super()._find_route(snapshot, parameters, seed)
        self.pending = (key, path)
        return path

    def _accept(self, path, reason):
        if super()._accept(path, reason):
            self.pending = None
            return True
        return False

    def navigation_metrics(self):
        return dict(super().navigation_metrics(), cache_hits=self.hits,
                    search_calls=len(self.attempts)-self.hits)


def build(scene, parameters, seed):
    seed = scene.seed if seed is None else seed
    path = rrt_connect(scene, parameters, seed, adaptive=True, guided=True)
    return Cached(scene, parameters, path, seed), path
