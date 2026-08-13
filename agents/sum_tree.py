# agents/sum_tree.py
#
# Binary sum-tree for O(log n) proportional-priority sampling and update.
# Standard structure behind Prioritized Experience Replay (Schaul et al.,
# 2016). A naive "sample proportional to priority" implementation would
# need an O(n) scan over the whole replay buffer on every train_step() call
# (BUFFER_SIZE=300000, called once per env step during training) -- the
# sum-tree keeps both sampling and priority updates at O(log n) instead.

import numpy as np


class SumTree:
    """
    Leaves (the last `capacity` slots of `tree`) hold transition priorities;
    each internal node holds the sum of its two children, so tree[0] is the
    total priority mass. Sampling a value s in [0, total) and walking down
    from the root picks the leaf whose cumulative priority range contains
    s, in O(log n), giving P(i) = priority_i / total.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        idx = self.write + self.capacity - 1

        self.data[self.write] = data
        self.update(idx, priority)

        self.write = (self.write + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    def __len__(self):
        return self.n_entries
