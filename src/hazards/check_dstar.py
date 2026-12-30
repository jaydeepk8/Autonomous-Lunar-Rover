# D* Lite against plain Dijkstra

import sys
sys.path.insert(0, "src/hazards")

import argparse
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import ground as gr
from dstar import DStarLite

SEE = 8.0            # m, same as the 4.2 range
CAUTION_COST = 5.0   # any value works for this check


def graph(cost):
    h, w = cost.shape
    idx = np.arange(h * w).reshape(h, w)
    pad = np.pad(cost, 1, constant_values=np.inf)
    rows, cols, vals = [], [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            def at(a, b):
                return pad[1 + a:1 + a + h, 1 + b:1 + b + w]
            e = np.hypot(dr, dc) * (cost + at(dr, dc)) / 2
            ok = np.isfinite(e) & np.isfinite(at(dr, 0)) & np.isfinite(at(0, dc))
            rows.append(idx[ok])
            cols.append(idx[ok] + dr * w + dc)
            vals.append(e[ok])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w))


def true_cost(cost, a, b):
    w = cost.shape[1]
    return dijkstra(graph(cost), indices=a[0] * w + a[1])[b[0] * w + b[1]]


def path_problem(path, cost, want, start, goal):
    if path is None:
        return "no path returned"
    if tuple(path[0]) != tuple(start) or tuple(path[-1]) != tuple(goal):
        return "wrong ends"
    total = 0.0
    for (r, c), (r2, c2) in zip(path[:-1], path[1:]):
        if max(abs(r2 - r), abs(c2 - c)) != 1:
            return "jump"
        if np.isinf([cost[r2, c2], cost[r, c2], cost[r2, c]]).any():
            return "through a blocked cell"
        total += np.hypot(r2 - r, c2 - c) * (cost[r, c] + cost[r2, c2]) / 2
    return None if abs(total - want) < 1e-6 * max(want, 1) else "wrong length"


def random_maps(n, seed=0):
    rng = np.random.default_rng(seed)
    checks = wrong = none = reopened = 0
    for _ in range(n):
        h, w = rng.integers(8, 45, 2)
        share = rng.uniform(0.05, 0.45)

        def draw(k):
            v = np.where(rng.random(k) < 0.3, rng.uniform(1, 20, k), 1.0)
            return np.where(rng.random(k) < share, np.inf, v)

        cost = draw(h * w).reshape(h, w)
        start, goal = (tuple(int(rng.integers(m)) for m in (h, w)) for _ in range(2))
        cost[start] = cost[goal] = 1.0
        d = DStarLite(cost, start, goal)
        lost = False
        for _ in range(12):
            got, want = d.plan(), true_cost(cost, start, goal)
            path = d.path()
            checks += 1
            if np.isinf(want):
                none += 1
                wrong += not (np.isinf(got) and path is None)
            else:
                reopened += lost
                bad = abs(got - want) > 1e-6 * max(want, 1) or path_problem(path, cost, want, start, goal)
                wrong += bool(bad)
            lost = np.isinf(want)
            late = rng.random() < 0.5
            if path is not None:
                start = tuple(int(v) for v in path[min(int(rng.integers(0, 6)), len(path) - 1)])
                if not late:
                    d.move(start)
            k = int(rng.integers(1, 40))
            r, c, v = rng.integers(h, size=k), rng.integers(w, size=k), draw(k)
            keep = ~(((r == start[0]) & (c == start[1])) | ((r == goal[0]) & (c == goal[1])))
            _, first = np.unique(r * w + c, return_index=True)
            keep &= np.isin(np.arange(k), first)
            cost[r[keep], c[keep]] = v[keep]
            d.update(r[keep], c[keep], v[keep])
            if late:
                d.move(start)
    return checks, wrong, none, reopened


def drive(kind, length, every, seed=2):
    """Drive a test strip, seeing everything within SEE metres, and time each repair."""
    g = gr.build(np.array([[0.0, 0.0], [length, 0.0]]), kind, 1.0, seed)
    res = g["res"]
    inside = g["hazard"] != gr.OUTSIDE
    rows, cols = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    cut = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    truth = np.where(g["hazard"] == gr.CAUTION, CAUTION_COST, 1.0)
    truth[gr.blocked_for_rover(g["hazard"], res)] = np.inf
    truth = truth[cut]
    r0, c0 = gr.to_cell(g, 0.0, 0.0)
    free = np.argwhere(np.isfinite(truth))
    start, goal = (tuple(free[np.hypot(*(free - (r0 - rows[0], c - cols[0])).T).argmin()].tolist())
                   for c in (c0, c0 + int(length / res)))

    known = np.where(inside[cut], 1.0, np.inf)
    k = int(SEE / res)
    dr, dc = np.mgrid[-k:k + 1, -k:k + 1]
    disc = np.hypot(dr, dc) <= k
    dr, dc = dr[disc], dc[disc]

    t = time.perf_counter()
    d = DStarLite(known, start, goal)
    d.plan()
    first = time.perf_counter() - t
    pos, repair, again, plain, cells, cells_new, wrong, driven, looks = start, [], [], [], [], [], 0, 0.0, 0
    while pos != goal:
        r, c = pos[0] + dr, pos[1] + dc
        ok = (r >= 0) & (c >= 0) & (r < truth.shape[0]) & (c < truth.shape[1])
        r, c = r[ok], c[ok]
        known[r, c] = truth[r, c]
        d.move(pos)
        t = time.perf_counter()
        d.update(r, c, known[r, c])
        got = d.plan()
        path = d.path()
        repair.append(time.perf_counter() - t)
        cells.append(d.expanded)
        if looks % every == 0:
            t = time.perf_counter()
            f = DStarLite(known, pos, goal)
            fresh = f.plan()
            again.append(time.perf_counter() - t)
            cells_new.append(f.expanded)
            G = graph(known)
            t = time.perf_counter()
            want = dijkstra(G, indices=pos[0] * known.shape[1] + pos[1])[goal[0] * known.shape[1] + goal[1]]
            plain.append(time.perf_counter() - t)
            if np.isfinite(want):
                wrong += abs(got - want) > 1e-6 * want or abs(fresh - want) > 1e-6 * want
                wrong += path_problem(path, known, want, pos, goal) is not None
            else:
                wrong += np.isfinite(got)
        looks += 1
        if path is None:
            return None
        n = min(int(1.0 / res), len(path) - 1)       # look again after about a metre
        driven += np.hypot(*np.diff(path[:n + 1], axis=0).T).sum() * res
        pos = tuple(path[n].tolist())
    ms = 1000 * np.array(repair)
    straight = np.hypot(goal[0] - start[0], goal[1] - start[1]) * res
    return dict(shape=known.shape, looks=looks, checked=len(again), wrong=int(wrong), first=1000 * first,
                typical=np.median(ms), slow=np.percentile(ms, 95), worst=ms.max(),
                again=1000 * np.median(again), plain=1000 * np.median(plain),
                cells=np.median(cells), cells_new=np.median(cells_new), extra=100 * (driven / straight - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=1000)
    ap.add_argument("--length", type=float, default=400.0, help="test strip, m")
    a = ap.parse_args()

    print("\nRANDOM MAPS, costs changed 12 times while the rover moves")
    checks, wrong, none, reopened = random_maps(a.maps)
    print(f"  {a.maps} maps, {checks} plans compared with Dijkstra")
    print(f"  {none} had no way through, {reopened} times a way opened again later")
    print(f"  different from Dijkstra: {wrong}   {'PASS' if wrong == 0 else 'FAIL'}")

    drive("typical", 60.0, 100)     # compile first, so it does not count in the times
    print(f"\nDRIVING {a.length:.0f} m, sees rocks within {SEE:.0f} m, new look every metre, one CPU core")
    ok = wrong == 0
    for kind in gr.ROCK_LAWS:
        s = drive(kind, a.length, 20)
        if s is None:
            print(f"  {kind}: no way through on this ground")
            continue
        ok &= s["wrong"] == 0
        print(f"\n  {kind} ground, {s['shape'][0]} x {s['shape'][1]} cells, {s['looks']} looks")
        print(f"    checked against Dijkstra {s['checked']} times, different: {s['wrong']}   "
              f"{'PASS' if s['wrong'] == 0 else 'FAIL'}")
        print(f"    first plan                 {s['first']:8.1f} ms")
        print(f"    D* Lite repair, typical    {s['typical']:8.2f} ms   95% under {s['slow']:.1f} ms, "
              f"slowest {s['worst']:.1f} ms")
        print(f"    planning again from zero   {s['again']:8.1f} ms   same code, nothing reused")
        print(f"    Dijkstra                   {s['plain']:8.1f} ms   scipy, whole map")
        print(f"    cells worked on            {s['cells']:8.0f}      against {s['cells_new']:.0f} from zero")
        print(f"    longer than a straight line by {s['extra']:.1f}%")
    print(f"\n  {'all checks passed' if ok else 'SOMETHING IS WRONG'}\n")


if __name__ == "__main__":
    main()