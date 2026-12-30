import sys
sys.path.insert(0, "src/hazards")

import os
import time
import numpy as np

import ground as gr
import eyes as ey
from eyes import BLOCKED, CAUTION, CLEAR, NO_HEIGHT, SUSPECT, UNSEEN, Eyes, light, p
from sight import NAME, RANGE, Sight

LIGHTS = {"sunlit": light(True, 0), "low_sun": light(True, 180), "headlights": light(False, lamps=True),
          "dark": light(False)}
RESULTS = []


def verdict(name, ok):
    RESULTS.append((name, bool(ok)))
    return "PASS" if ok else "FAIL"


def flat(length, seed=1, kind="blocky", craters=0.0):
    route = np.array([[0.0, 0.0], [length, 0.0]])
    return gr.build(route, kind, craters, seed) if craters else no_craters(route, kind, seed)


def no_craters(route, kind, seed):
    g = gr.build(route, kind, 1.0, seed)
    g["relief"] = np.zeros_like(g["relief"])
    g["hazard"] = np.where(g["hazard"] == gr.CRATER, gr.FREE, g["hazard"])
    return g


def spots(length):
    # far enough apart that no rock is seen twice
    return [(x, y) for x in np.arange(0.0, length, 9.0) for y in np.arange(-30.0, 31.0, 9.0)]


def expected(s, name, away, h):
    luck = (np.arange(400) + 0.5) / 400
    q = s.chance(name, away, h)
    high = np.mean([s.reading(name, h, u) >= s.blocked_from() for u in luck], axis=0)
    return q, q * s.measured(name, away, h) * high


def rates(length=1200.0):
    print("\nROCKS IN VIEW, seen by eyes.py against the 4.2 table")
    print(f"  {'':<20s}{'rocks':>8s}{'noticed / table':>20s}{'blocked / table':>20s}{'worst z':>9s}")
    s, g = Sight(), flat(length)
    for name, mix in LIGHTS.items():
        e = Eyes(g, 3, s)
        away, h, level = [], [], []
        full = e._rocks

        def spy(i, a, m):
            full(i, a, m)
            real = e.fake[i] == 0
            away.append(a[real]); h.append(e.height[i][real]); level.append(e.level[i][real])

        e._rocks = spy
        for x, y in spots(length):
            e.look(x, y, 0.0, mix)
        away, h, level = map(np.concatenate, (away, h, level))
        q, b = expected(s, name, away, h)
        worst = 0.0
        for lo, hi in ((0, 9), (0, 0.05), (0.05, 0.15), (0.15, 9)):
            for near, far in ((2, 8), (2, 4), (4, 6), (6, 8)):
                m = (h >= lo) & (h < hi) & (away >= near) & (away < far)
                for got, want in ((level > 0, q), (level >= SUSPECT, b)):
                    sd = np.sqrt((want[m] * (1 - want[m])).sum())
                    if sd > 2:
                        worst = max(worst, abs(got[m].sum() - want[m].sum()) / sd)
        print(f"  {NAME[name]:<20s}{len(h):8d}{f'{(level > 0).mean():.1%} / {q.mean():.1%}':>20s}"
              f"{f'{(level >= SUSPECT).mean():.1%} / {b.mean():.1%}':>20s}{worst:9.1f}  "
              f"{verdict(NAME[name] + ': rocks as in the table', worst < 4)}")

    print("\nGROUND WITHOUT A HEIGHT AND FALSE ROCKS, against the same table")
    print(f"  {'':<20s}{'no height / table':>20s}{'false per 10 m2 / table':>27s}")
    for name, mix in LIGHTS.items():
        bare = dict(g, rocks={k: (v[:0] if np.ndim(v) else v) for k, v in g["rocks"].items()})
        e = Eyes(bare, 5, s)
        for x, y in spots(length):
            e.look(x, y, 0.0, mix)
        seen = e.ground > UNSEEN
        area = len(spots(length)) * np.pi * (RANGE[1] ** 2 - RANGE[0] ** 2) * p("fov") / 360
        r = np.sqrt(np.linspace(RANGE[0] ** 2, RANGE[1] ** 2, 2001))[1:]
        blind, want = (e.ground[seen] == NO_HEIGHT).mean(), s.blind(name, r - 1e-9).mean()
        made = (e.level > 0).sum()
        rate = sum(s.false_marks(name, r - 1e-9, k).mean() for k in ("caution", "blocked"))
        z = abs(made - rate * area) / np.sqrt(max(rate * area, 1))
        print(f"  {NAME[name]:<20s}{f'{blind:.1%} / {want:.1%}':>20s}"
              f"{f'{10 * made / area:.2f} / {10 * rate:.2f}':>27s}  "
              f"{verdict(NAME[name] + ': no height and false rocks', abs(blind - want) < 0.02 and z < 4)}")


def geometry():
    print("\nVIEW")
    g = no_craters(np.array([[0.0, 0.0], [60.0, 0.0]]), "typical", 1)
    g["rocks"] = {k: (v[:0] if np.ndim(v) else v) for k, v in g["rocks"].items()}
    res, H = g["res"], p("cam_height")
    e = Eyes(g, 1)
    e.look(20.0, 0.0, 30.0, LIGHTS["sunlit"])
    r, c = np.nonzero(e.ground)
    dx, dy = g["x0"] + c * res - 20.0, g["y0"] - r * res
    d, ang = np.hypot(dx, dy), np.degrees(np.arctan2(dy, dx)) - 30.0
    ok = d.min() >= 2 and d.max() <= 8 and np.abs(ang).max() <= p("fov") / 2
    area = np.pi * 60 * p("fov") / 360
    ok &= abs(len(r) * res ** 2 / area - 1) < 0.05
    print(f"  open ground: {len(r) * res ** 2:.1f} m2 in view, formula {area:.1f}, {d.min():.1f} to {d.max():.1f} m, "
          f"{np.abs(ang).max():.0f} deg to each side   {verdict('view area', ok)}")

    # a long wall 3 m ahead hides the ground up to H d / (H - h)
    ok = True
    for h in (0.3, 0.6, 0.9):
        e = Eyes(g, 1)
        wall = int(round((23.0 - g["x0"]) / res))
        e.top[:, wall] = h
        e.look(20.0, 0.0, 0.0, LIGHTS["sunlit"])
        line = e.ground[int(round(g["y0"] / res))]
        x = g["x0"] + np.arange(len(line)) * res - 20.0
        first = x[(x > 3.1) & (line > 0)]
        first, want = first.min() if len(first) else np.inf, H * 3.0 / (H - h)
        good = abs(first - want) < 1.5 * res if want < 8 else np.isinf(first)
        ok &= good
        print(f"  {h * 100:.0f} cm wall at 3 m: ground behind it visible again from "
              f"{f'{first:.2f} m' if np.isfinite(first) else 'nowhere'}, formula {want:.2f} m")
    print(f"  {verdict('hidden behind a wall', ok)}")

    # fresh 10 m crater, rim 5 m ahead
    r = np.hypot(*np.meshgrid(g["x0"] + np.arange(g["relief"].shape[1]) * res - 30.0,
                              g["y0"] - np.arange(g["relief"].shape[0]) * res)) / 5.0
    z = np.where(r < 3, 10.0 * gr.fresh_profile(np.minimum(r, 3.0), 0.11), 0.0).astype(np.float32)
    e = Eyes(dict(g, relief=z), 1)
    row = int(round(g["y0"] / res))
    at = lambda x: int(round((x - g["x0"]) / res))
    e.look(20.0, 0.0, 0.0, LIGHTS["sunlit"])
    near = e.ground[row, at(25.5):at(27.5)].copy()
    e.look(24.0, 0.0, 0.0, LIGHTS["sunlit"])
    floor = e.ground[row, at(29.5):at(31.5)]
    print(f"  fresh 10 m crater: near wall seen from 5 m before the edge {(near > 0).mean():.0%}, "
          f"floor seen from 1 m before it {(floor > 0).mean():.0%}   "
          f"{verdict('crater edge hides the near wall', (near == 0).all() and (floor > 0).all())}")


def repeat():
    print("\nLOOKING AGAIN")
    g = flat(200.0, 2, "blocky", 1.0)
    again = lost = rows = 0
    took = []
    for name, mix in LIGHTS.items():
        e = Eyes(g, 2)
        e.look(0.0, 0.0, 0.0, mix)
        for x in np.arange(0.0, 200.0):
            old = e.level > 0
            blocked = e.level >= SUSPECT
            t = time.perf_counter()
            e.look(x, 0.0, 0.0, mix)
            took.append(time.perf_counter() - t)
            lost += (old & (e.level == 0)).sum() + (blocked & (e.level < SUSPECT)).sum()
            was = e.known.copy()
            r, _ = e.look(x, 0.0, 0.0, mix)
            again += len(r)
            lost += (was != e.known).sum()
            rows += 1
        # the running counts must match a map stamped from scratch
        fresh = np.zeros_like(e.count)
        i = np.flatnonzero(e.level)
        ey._add(fresh, e.r[i], e.c[i], e.D[i] / 2 / e.res + 0.5, e.level[i], 1)
        lost += (fresh != e.count).sum()
    print(f"  {rows} looks repeated from the same spot: {again} cells changed, {lost} marks lost   "
          f"{verdict('second look shows nothing new', again == 0 and lost == 0)}")
    took = 1000 * np.array(took)
    print(f"  time for one look {np.median(took):.1f} ms, slowest {took.max():.0f} ms")


def picture(path="figures/rover_eyes.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    g = flat(60.0, 11, "blocky", 1.0)
    res, look = g["res"], 0.0
    truth = np.full(g["hazard"].shape, CLEAR)
    truth[g["hazard"] == gr.CAUTION] = CAUTION
    truth[np.isin(g["hazard"], (gr.ROCK, gr.CRATER, gr.STEEP))] = BLOCKED
    # a spot with free ground around it and something tall ahead
    nogo = gr.blocked_for_rover(g["hazard"], res)
    x = max((x for x in np.arange(0, 50, 0.5) if not nogo[gr.to_cell(g, x, 0.0)]),
            key=lambda x: (truth[gr.to_cell(g, x, 3)[0]:gr.to_cell(g, x, -3)[0],
                                 gr.to_cell(g, x + 2.5, 0)[1]:gr.to_cell(g, x + 7, 0)[1]] == BLOCKED).sum())
    views = [("True ground", truth)]
    for name, mix in LIGHTS.items():
        e = Eyes(g, 4)
        e.look(x, 0.0, look, mix)
        views.append((NAME[name], e.known))
    colors = ["#ffffff", "#c9d6e2", "#eceff1", "#f2c230", "#f47230", "#8d6e97", "#3b3f45"]
    fig, axes = plt.subplots(1, 5, figsize=(12.6, 3.5), sharey=True)
    r0, c0 = gr.to_cell(g, x, 0.0)
    k, a = int(4.5 / res), np.radians(p("fov") / 2)
    for ax, (title, m) in zip(axes, views):
        part = m[r0 - k:r0 + k + 1, c0 - 2:c0 + int(8.5 / res) + 1]
        ax.imshow(part, cmap=ListedColormap(colors), vmin=0, vmax=6, interpolation="none",
                  extent=[-2.5 * res, (part.shape[1] - 2.5) * res, -(k + 0.5) * res, (k + 0.5) * res])
        t = np.linspace(-a, a, 60)
        ax.plot(np.r_[2 * np.cos(t), 8 * np.cos(t[::-1]), 2 * np.cos(a)],
                np.r_[2 * np.sin(t), 8 * np.sin(t[::-1]), -2 * np.sin(a)], color="#257de0", lw=1)
        ax.plot(0, 0, ">", color="#257de0", ms=9, clip_on=False)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("metres ahead")
        for side in ax.spines.values():
            side.set_color("#c2c2c2")
    axes[0].set_ylabel("metres")
    names = ["Not seen", "Seen, no height", "Clear", "Caution", "Rock, height unknown", "Tall, no box", "Blocked"]
    handles = [Patch(facecolor=q, edgecolor="#9a9a9a", lw=0.5, label=n) for q, n in zip(colors, names)]
    handles.append(plt.Line2D([], [], color="#257de0", marker=">", label="Rover and its view"))
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs("figures", exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"\n  wrote {path}")


def main():
    rates()
    geometry()
    repeat()
    picture()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n  {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed"
          + "".join(f"\n  FAIL  {n}" for n in bad) + "\n")


if __name__ == "__main__":
    main()