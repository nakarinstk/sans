import numpy as np


class SemanticTree:
    def __init__(self, codes):
        self.codes = [tuple(code) for code in np.asarray(codes).tolist()]
        self.depth = len(self.codes[0])
        self.items = {}
        self.children = {}
        for item, code in enumerate(self.codes):
            for g in range(self.depth + 1):
                self.items.setdefault(code[:g], []).append(item)
        for prefix in self.items:
            if prefix:
                self.children.setdefault(prefix[:-1], []).append(prefix)


def sparsity_adaptive_depth(interaction_counts, tree_depth):
    log_counts = np.log1p(np.asarray(interaction_counts))
    q5, q95 = np.percentile(log_counts, [5, 95])
    if q95 > q5:
        usl = 1 - np.clip((log_counts - q5) / (q95 - q5), 0, 1)
    else:
        usl = np.full(len(log_counts), 0.5)
    return np.floor((tree_depth - 1) * (1 - usl) + 0.5).astype(int)


class UserSampler:
    def __init__(self, tree, history, sad, rng):
        self.tree, self.rng = tree, rng
        self.seen = set(history)
        self.hfd, visited = self._history_filtering_depth()
        if self.hfd is None:
            return
        self.tsd = min(int(sad), self.hfd - 1)
        self.unavailable = {}
        for prefix in visited:
            for g in range(self.hfd + 1):
                self.unavailable[prefix[:g]] = self.unavailable.get(prefix[:g], 0) + len(tree.items[prefix])

    def _history_filtering_depth(self):
        for g in range(1, self.tree.depth + 1):
            visited = {self.tree.codes[item][:g] for item in self.seen}
            if sum(len(self.tree.items[prefix]) for prefix in visited) < len(self.tree.codes):
                return g, visited
        return None, None

    def _n_available(self, prefix):
        return len(self.tree.items[prefix]) - self.unavailable.get(prefix, 0)

    def _n_candidates(self, code, h):
        return self._n_available(code[:h]) - self._n_available(code[:h + 1])

    def _random_child(self, prefix, exclude=None):
        children = [child for child in self.tree.children[prefix]
                    if child != exclude and self._n_available(child) > 0]
        cumulative = np.cumsum([self._n_available(child) for child in children])
        ticket = self.rng.integers(int(cumulative[-1]))
        return children[int(np.searchsorted(cumulative, ticket, side="right"))]

    def _uniform_unseen(self):
        while True:
            item = int(self.rng.integers(len(self.tree.codes)))
            if item not in self.seen:
                return item

    def sample(self, positive):
        if self.hfd is None:
            return self._uniform_unseen()
        code = self.tree.codes[positive]
        for h in [*range(self.tsd, -1, -1), *range(self.tsd + 1, self.hfd)]:
            if self._n_candidates(code, h) > 0:
                break
        node = self._random_child(code[:h], exclude=code[:h + 1])
        while self.unavailable.get(node, 0) > 0:
            node = self._random_child(node)
        items = self.tree.items[node]
        return items[int(self.rng.integers(len(items)))]
