import sys
sys.path.insert(0, "src/hazards")

import argparse
import os
import time
import numpy as np
from scipy.sparse.csgraph import dijkstra

import route as rt
from route import BAD, CAREFUL, EASY, Router, floor_Wh
from battery import p as batt_p
from edges import edge_costs, to_graph
from planner import Planner, budget_Wh, home_path, outbound_path, path_cost, step_index

RESULTS = []


def verdict(name, ok):
    RESULTS.append((name, bool(ok)))
    return "PASS" if ok else "FAIL"


def targets(pl, dep, n, rng):
    ok = pl.terr["passable"].ravel() & ~dep["lit"].ravel() & pl.accepts(dep) & (dep["out"] > 0)
    cand = np.flatnonzero(ok)
    return rng.choice(cand, min(n, cand.size), replace=False) if cand.size else cand


def same_as_phase3(pl, dep, picks, hour):
    keep, rt.PARAMS["detour"]["value"] = rt.p("detour"), 1.0
    worst, wrong, full = 0.0, 0, batt_p("E_batt")
    R = Router(pl)
    for t in picks:
        out = outbound_path(dep, t)
        r = R.new_route(out[0], t, hour, full, floor_Wh(full))
        if r["action"] != "go":
            wrong += 1
            continue
        worst = max(worst, abs(r["out"] / dep["out"][t] - 1), abs(r["home"] / dep["home"][t] - 1))
    rt.PARAMS["detour"]["value"] = keep
    print(f"  {len(picks)} targets, no rocky squares: worst cost difference {worst:.1e}, refused {wrong}   "
          f"{verdict('same as Phase 3', worst < 1e-5 and wrong == 0)}")


def against_dijkstra(pl, dep, picks, hour, rng):
    worst, through, checked, shut = 0.0, 0, 0, 0
    full = batt_p("E_batt")
    for t in picks:
        path = outbound_path(dep, t)
        start = path[len(path) // 3]
        R = Router(pl)
        near = np.array(path[len(path) // 3 + 1:])
        spots = rng.choice(near, min(3, near.size), replace=False)
        rr, cc = np.divmod(spots, pl.shape[1])
        for a, b in zip(rr, cc):
            part = np.s_[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2]
            R.level[part] = rng.choice([EASY, CAREFUL, BAD, BAD], size=R.level[part].shape)
        R.level.flat[start] = EASY
        r = R.new_route(start, t, hour, full, floor_Wh(full))
        W = R.weights(R.energy(hour))
        want = dijkstra(to_graph(W + 1e-9), indices=start)[t]
        if r["out"] is None:
            shut += 1
            right = dict([("target is too rocky", R.level.flat[t] == BAD), ("no way to the target", np.isinf(want)),
                          ("no way home from the target", np.isfinite(want))])[r["reason"]]
            worst = max(worst, 0.0 if right else 1.0)
            continue
        route = r["path"] if r["action"] == "go" else None
        if route:
            checked += 1
            got = sum(W[step_index(a, b, pl.shape)][divmod(a, pl.shape[1])] for a, b in zip(route[:-1], route[1:]))
            worst = max(worst, abs(got - want) / max(want, 1.0))
            through += (R.level.flat[route] == BAD).sum() + (route[0] != start) + (route[-1] != t)
        if r["back"]:
            back = r["path"] if r["action"] == "home" else []
            through += (R.level.flat[back[1:]] == BAD).sum() if back else 0
    print(f"  {len(picks)} cases with rocky squares: {checked} new routes, {shut} targets closed off, "
          f"worst difference {worst:.1e}, bad squares used {through}   "
          f"{verdict('new routes', worst < 1e-5 and through == 0 and checked > 0)}")


def battery_rule(pl, dep, picks, hour):
    wrong, R = 0, Router(pl)
    for t in picks:
        path = outbound_path(dep, t)
        start = path[len(path) // 2]
        r = R.new_route(start, t, hour, 1e9, 0.0)
        need = r["out"] + r["home"]
        wrong += R.new_route(start, t, hour, need + 1.0, 0.0)["action"] != "go"
        low = R.new_route(start, t, hour, need - 1.0, 0.0)
        wrong += low["action"] != "home" or low["reason"] != "not enough battery"
        wrong += not np.isclose(low["back"], path_cost(home_path(dep, start), R.costs(hour)[0], pl.shape) * rt.p("detour"),
                                rtol=1e-5)
    print(f"  1 Wh more than needed goes on, 1 Wh less goes home: {wrong} wrong of {3 * len(picks)}   "
          f"{verdict('battery rule', wrong == 0)}")


def slow_ground(pl, dep, hour):
    R = Router(pl)
    fast, slow, _, lit, _ = R.costs(hour)
    ok = np.isfinite(fast) & (fast > 0)
    lit = np.broadcast_to(lit, fast.shape)
    dark = np.median((slow / np.where(ok, fast, 1))[ok & ~lit])
    same = np.array_equal(fast, edge_costs(pl.terr, pl.H, hour, pl.kappa, pl.q, pl.rate)[0])
    print(f"  half speed in shadow costs {dark:.2f} x the energy per metre   "
          f"{verdict('half speed', same and 1.0 < dark < 2.0)}")


def example(pl, dep, picks, hour, path="figures/new_route.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    full, w = batt_p("E_batt"), pl.shape[1]
    best = None
    for t in picks:
        out = outbound_path(dep, t)
        if len(out) < 8:
            continue
        i = len(out) // 2
        R = Router(pl)
        a, b = divmod(out[i + 1], w)
        R.level[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2] = BAD
        R.mark(out[:i + 1], EASY)
        used = path_cost(out[:i + 1], R.costs(hour)[0], pl.shape) * rt.p("detour")
        r = R.new_route(out[i], t, hour, full - used, floor_Wh(full))
        if r["action"] == "go" and (best is None or len(out) > len(best[1])):
            best = (R, out, i, r, used, t)
    if best is None:
        print("\n  no example route found at this hour")
        return
    R, out, i, r, used, t = best
    print(f"\nEXAMPLE, t = {hour:.0f} h, budget {budget_Wh():.0f} Wh")
    print(f"  used so far {used:.0f} Wh, new way to the target {r['out']:.0f} Wh, way home {r['home']:.0f} Wh, "
          f"left over {r['spare']:.0f} Wh")
    lit = R.costs(hour)[3]
    m = np.where(~pl.terr["passable"], 0, np.where(lit, 2, 1))
    both = np.array([divmod(v, w) for v in out + r["path"]])
    (r0, c0), (r1, c1) = both.min(0) - 5, both.max(0) + 6
    r0, c0 = max(r0, 0), max(c0, 0)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.imshow(m[r0:r1, c0:c1], cmap=ListedColormap(["#8f949b", "#c9d6e2", "#fff6dc"]), vmin=0, vmax=2,
              extent=[c0 - .5, min(c1, w) - .5, min(r1, pl.shape[0]) - .5, r0 - .5], interpolation="none")
    for a, b in np.argwhere(R.level == BAD):
        ax.add_patch(plt.Rectangle((b - .5, a - .5), 1, 1, color="#cf3f3b", alpha=0.75, lw=0))
    old, new = (np.array([divmod(v, w) for v in q]) for q in (out, r["path"]))
    ax.plot(old[:, 1], old[:, 0], color="#666666", lw=1.6, ls="--")
    ax.plot(old[:i + 1, 1], old[:i + 1, 0], color="#257de0", lw=2.2)
    ax.plot(new[:, 1], new[:, 0], color="#00b894", lw=2.2)
    ax.plot(old[i, 1], old[i, 0], "o", color="#257de0", ms=8, mec="white")
    ax.plot(old[-1, 1], old[-1, 0], "*", color="#191919", ms=13, mec="white")
    ax.set_xlabel("40 m squares")
    ax.set_ylabel("40 m squares")
    ax.tick_params(labelsize=8, length=2)
    line = plt.Line2D
    handles = [Patch(color="#fff6dc", ec="#c2c2c2", label="Sunlight"), Patch(color="#c9d6e2", label="Shadow"),
               Patch(color="#8f949b", label="Too steep"), Patch(color="#cf3f3b", alpha=0.75, label="Too rocky"),
               line([], [], color="#257de0", lw=2.2, label="Driven"),
               line([], [], color="#666666", ls="--", label="Old plan"),
               line([], [], color="#00b894", lw=2.2, label="New route"),
               line([], [], color="#191919", marker="*", ls="", ms=10, label="Target")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    os.makedirs("figures", exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    import montecarlo as mc
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour", type=float, default=360.0)
    ap.add_argument("--targets", type=int, default=25)
    a = ap.parse_args()
    inp = mc.load_inputs()
    pl = Planner("aware", inp["terr"], inp["H"], inp["q"], 1.0, "2023")
    dep = pl.departure(a.hour)
    rng = np.random.default_rng(3)
    picks = targets(pl, dep, a.targets, rng)
    if picks.size == 0:
        sys.exit("no shadow target within budget at this hour, try another --hour")
    print("\nNEW ROUTE FROM WHERE THE ROVER STANDS")
    same_as_phase3(pl, dep, picks, a.hour)
    against_dijkstra(pl, dep, picks, a.hour, rng)
    battery_rule(pl, dep, picks, a.hour)
    slow_ground(pl, dep, a.hour)
    t0 = time.time()
    R = Router(pl)
    R.new_route(outbound_path(dep, picks[0])[0], picks[0], a.hour, 1e9, 0.0)
    t1 = time.time()
    R.new_route(outbound_path(dep, picks[0])[0], picks[0], a.hour, 1e9, 0.0)
    print(f"  time for a new route: {t1 - t0:.1f} s, again in the same hour {time.time() - t1:.1f} s")
    example(pl, dep, picks, a.hour)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n  {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed" + "".join(f"\n  FAIL  {n}" for n in bad) + "\n")


if __name__ == "__main__":
    main()