"""Visibility-aware passage sampling for a single RRT-Connect query."""
import math

import numpy as np


class PassageGuide:
    def __init__(self, passages, space, setback, stats):
        self.space = space
        self.stats = stats
        self.pending = [[], []]
        self.exits = [[], []]
        for a, b in passages:
            # Leave room for a turn before the narrowest section. Never extend
            # a centerline into another obstacle or beyond the world boundary.
            offset = (b-a) * (setback/math.dist(a, b))
            entry = a-offset if self.clear(a-offset, a) else a
            exit_ = b+offset if self.clear(b, b+offset) else b
            for pending in self.pending:
                pending.append((entry, exit_))

    def clear(self, a, b):
        if self.stats is not None:
            self.stats.edge_checks += 1
        return self.space.clear(a, b)

    def draw(self, tree, side, rng):
        """Choose an unvisited gate and a visible parent, or defer to uniform sampling."""
        pending = self.pending[side]
        if not pending:
            return None
        choice = int(rng.random()*len(pending))
        a, b = pending[choice]
        nodes = tree.nodes[:len(tree.parents)]
        candidates = []
        for entry, exit_ in ((a, b), (b, a)):
            dx, dy = (nodes-entry).T
            distances = dx*dx + dy*dy
            # A node on the other side of a wall can be the Euclidean nearest.
            for i in self.parents(distances, side):
                candidates.append((distances[i], int(i), entry, exit_))
        for _, parent, entry, exit_ in sorted(candidates, key=lambda item: item[0]):
            if self.clear(nodes[parent], entry):
                return parent, entry, exit_, choice
        return None

    def parents(self, distances, side):
        # Preserve recent exits even when the wall is crowded with closer,
        # blocked nodes. Bound the number of visibility tests per draw.
        return dict.fromkeys([*np.argsort(distances)[:4], *self.exits[side][-4:]])

    def connector(self, tree, side, target):
        nodes = tree.nodes[:len(tree.parents)]
        dx, dy = (nodes-target).T
        distances = dx*dx + dy*dy
        parents = sorted(self.parents(distances, side), key=distances.__getitem__)
        for i in parents:
            if self.clear(nodes[i], target):
                return i
        return parents[0]

    def crossed(self, side, choice, node):
        self.pending[side].pop(choice)
        self.exits[side].append(node)
