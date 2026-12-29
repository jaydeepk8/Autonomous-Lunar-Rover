# D* Lite on an 8-connected grid

import numpy as np
from numba import njit

ROOT2 = np.sqrt(2.0)
DR = np.array([-1, 1, 0, 0, -1, -1, 1, 1])
DC = np.array([0, 0, -1, 1, -1, 1, -1, 1])


@njit(cache=True)
def _h(a, b, w):
    dr, dc = abs(a // w - b // w), abs(a % w - b % w)
    # slightly under the true distance, otherwise rounding upsets the queue order
    return (max(dr, dc) + (ROOT2 - 1.0) * min(dr, dc)) * (1.0 - 1e-7)


@njit(cache=True)
def _edge(cost, a, k, h, w):
    """Neighbour of a in direction k and the cost of going there."""
    r, c = a // w, a % w
    r2, c2 = r + DR[k], c + DC[k]
    if r2 < 0 or c2 < 0 or r2 >= h or c2 >= w:
        return -1, np.inf
    b = r2 * w + c2
    e = 0.5 * (cost[a] + cost[b])
    if k >= 4:
        # no cutting corners
        if np.isinf(cost[r * w + c2]) or np.isinf(cost[r2 * w + c]):
            return b, np.inf
        e *= ROOT2
    return b, e


# binary heap, pos[cell] = place in the heap or -1

@njit(cache=True)
def _less(k1, k2, a, b):
    return k1[a] < k1[b] or (k1[a] == k1[b] and k2[a] < k2[b])


@njit(cache=True)
def _up(heap, pos, k1, k2, i):
    s = heap[i]
    while i > 0:
        j = (i - 1) // 2
        if not _less(k1, k2, s, heap[j]):
            break
        heap[i] = heap[j]
        pos[heap[i]] = i
        i = j
    heap[i] = s
    pos[s] = i


@njit(cache=True)
def _down(heap, pos, k1, k2, i, n):
    s = heap[i]
    while True:
        j = 2 * i + 1
        if j >= n:
            break
        if j + 1 < n and _less(k1, k2, heap[j + 1], heap[j]):
            j += 1
        if not _less(k1, k2, heap[j], s):
            break
        heap[i] = heap[j]
        pos[heap[i]] = i
        i = j
    heap[i] = s
    pos[s] = i


@njit(cache=True)
def _remove(heap, pos, k1, k2, size, s):
    i, n = pos[s], size[0] - 1
    size[0] = n
    pos[s] = -1
    if i != n:
        t = heap[n]
        heap[i] = t
        pos[t] = i
        _up(heap, pos, k1, k2, i)
        _down(heap, pos, k1, k2, pos[t], n)


@njit(cache=True)
def _queue(s, g, rhs, heap, pos, k1, k2, size, start, km, w):
    if g[s] == rhs[s]:
        if pos[s] >= 0:
            _remove(heap, pos, k1, k2, size, s)
        return
    m = min(g[s], rhs[s])
    k1[s], k2[s] = m + _h(start, s, w) + km, m
    if pos[s] < 0:
        pos[s] = size[0]
        heap[size[0]] = s
        size[0] += 1
    _up(heap, pos, k1, k2, pos[s])
    _down(heap, pos, k1, k2, pos[s], size[0])


@njit(cache=True)
def _best_next(s, cost, g, h, w):
    best, to = np.inf, -1
    for k in range(8):
        b, e = _edge(cost, s, k, h, w)
        if b >= 0 and e + g[b] < best:
            best, to = e + g[b], b
    return best, to


@njit(cache=True)
def _solve(cost, g, rhs, heap, pos, k1, k2, size, start, goal, km, h, w):
    done = 0
    while size[0] > 0:
        u = heap[0]
        m = min(g[start], rhs[start])
        a = m + km
        if not (k1[u] < a or (k1[u] == a and k2[u] < m)) and rhs[start] <= g[start]:
            break
        done += 1
        m = min(g[u], rhs[u])
        n1 = m + _h(start, u, w) + km
        if k1[u] < n1 or (k1[u] == n1 and k2[u] < m):
            # old key from before the rover moved
            _queue(u, g, rhs, heap, pos, k1, k2, size, start, km, w)
        elif g[u] > rhs[u]:
            g[u] = rhs[u]
            _remove(heap, pos, k1, k2, size, u)
            for k in range(8):
                b, e = _edge(cost, u, k, h, w)
                if b >= 0 and b != goal and e + g[u] < rhs[b]:
                    rhs[b] = e + g[u]
                    _queue(b, g, rhs, heap, pos, k1, k2, size, start, km, w)
        else:
            old = g[u]
            g[u] = np.inf
            for k in range(8):
                b, e = _edge(cost, u, k, h, w)
                if b >= 0 and b != goal and rhs[b] == e + old:
                    rhs[b] = _best_next(b, cost, g, h, w)[0]
                    _queue(b, g, rhs, heap, pos, k1, k2, size, start, km, w)
            _queue(u, g, rhs, heap, pos, k1, k2, size, start, km, w)
    return done


@njit(cache=True)
def _change(cells, new, cost, g, rhs, heap, pos, k1, k2, size, start, goal, km, h, w):
    for i in range(len(cells)):
        cost[cells[i]] = new[i]
    for s in cells:
        r, c = s // w, s % w
        for r2 in range(max(r - 1, 0), min(r + 2, h)):
            for c2 in range(max(c - 1, 0), min(c + 2, w)):
                b = r2 * w + c2
                if b != goal:
                    v = _best_next(b, cost, g, h, w)[0]
                    if v != rhs[b]:
                        rhs[b] = v
                        _queue(b, g, rhs, heap, pos, k1, k2, size, start, km, w)


@njit(cache=True)
def _walk(cost, g, start, goal, h, w):
    out = [start]
    s = start
    while s != goal and len(out) <= h * w:
        s = _best_next(s, cost, g, h, w)[1]
        if s < 0:
            break
        out.append(s)
    return np.array(out)


class DStarLite:
    """cost: 2D array, 1 = normal ground, higher = worse, inf = blocked. Nothing below 1."""

    def __init__(self, cost, start, goal):
        self.h, self.w = cost.shape
        self.cost = np.array(cost, dtype=np.float64).ravel()
        if self.cost.min() < 1.0:
            raise ValueError("costs below 1 break the distance estimate")
        n = self.cost.size
        self.start, self.goal = self._id(start), self._id(goal)
        self.last, self.km, self.expanded = self.start, 0.0, 0
        self.g, self.rhs = np.full(n, np.inf), np.full(n, np.inf)
        self.k1, self.k2 = np.zeros(n), np.zeros(n)
        self.heap, self.pos = np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64)
        self.size = np.zeros(1, dtype=np.int64)
        self.rhs[self.goal] = 0.0
        _queue(self.goal, *self._tables(), self.start, self.km, self.w)

    def _id(self, rc):
        return int(rc[0]) * self.w + int(rc[1])

    def _tables(self):
        return self.g, self.rhs, self.heap, self.pos, self.k1, self.k2, self.size

    def move(self, start):
        self.start = self._id(start)

    def update(self, rows, cols, new):
        """New costs for some cells; call plan() afterwards."""
        cells = np.asarray(rows, dtype=np.int64) * self.w + np.asarray(cols, dtype=np.int64)
        new = np.broadcast_to(np.asarray(new, dtype=np.float64), cells.shape)
        diff = self.cost[cells] != new
        if not diff.any():
            return 0
        if new.min() < 1.0:
            raise ValueError("costs below 1 break the distance estimate")
        self.km += _h(self.last, self.start, self.w)
        self.last = self.start
        _change(cells[diff], new[diff], self.cost, *self._tables(), self.start, self.goal, self.km, self.h, self.w)
        return int(diff.sum())

    def plan(self):
        """Cost from the rover to the goal, in cells; inf if there is no way."""
        self.expanded = _solve(self.cost, *self._tables(), self.start, self.goal, self.km, self.h, self.w)
        return float(self.rhs[self.start])

    def path(self):
        """Cells from the rover to the goal as (n, 2) rows and columns, or None."""
        if not np.isfinite(self.rhs[self.start]):
            return None
        s = _walk(self.cost, self.g, self.start, self.goal, self.h, self.w)
        return np.stack(np.divmod(s, self.w), axis=1) if s[-1] == self.goal else None