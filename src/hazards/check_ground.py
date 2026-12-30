# checks ground.py against the published numbers it is built from

import sys
sys.path.insert(0, "src/hazards")

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import ground as gr
from ground import (ROCK_LAWS, CRATER_LAW, CRATER_CLASSES, FREE, ROCK, CAUTION, OUTSIDE,
                    build, count_law, summary, p)

TEST_ROUTE = np.array([[0.0, 0.0], [1500.0, 0.0]])   # flat test ground, 1.5 km straight
RESULTS = []


def verdict(name, ok):
    RESULTS.append((name, bool(ok)))
    return "PASS" if ok else "FAIL"


def title(text):
    print("=" * 74)
    print(text)
    print("=" * 74)


def report_params():
    title("PARAMETERS")
    for k, d in gr.PARAMS.items():
        sweep = f"  sweep {d['sweep']}" if "sweep" in d else ""
        print(f"  {k:17s} {d['value']:>6.4g} {d['unit']:<12s} [{d['tag']}]{sweep}")
        print(f"      {d['source']}")
    print()


def check_counts(name, D, law, area, sizes, top, factor=1.0, share=1.0):
    ok = True
    for d in sizes:
        want = (count_law(d, law, factor) - count_law(top, law, factor)) * area * share
        got = int((D >= d).sum())
        z = (got - want) / np.sqrt(want)
        ok &= abs(z) < 4
        print(f"  {name:<14s} >= {d:4.2f} m   expected {want:9.1f}   built {got:7d}   z {z:5.1f}")
    print(f"  {name}: {verdict(name + ' count matches the law', ok)}\n")


def check_shapes(g):
    title("ROCK HEIGHTS AND CRATER WALLS")
    ro, cr = g["rocks"], g["craters"]
    hd = ro["h"] / ro["D"]
    ok = abs(hd.mean() - 0.60) < 0.03 and abs(hd.std() - 0.28) < 0.05
    print(f"  rock height / width: mean {hd.mean():.2f}, spread {hd.std():.2f} "
          f"(NASA 0.60, 0.28)  {verdict('rock heights', ok)}\n")
    print(f"  {'NASA wall slope':>16s} {'NASA share':>11s} {'built share':>12s} {'built slope':>12s} "
          f"{'NASA depth/width':>17s} {'built':>6s}")
    ok = True
    for k, c in enumerate(CRATER_CLASSES):
        m = cr["cls"] == k
        n = m.size
        ok &= abs(m.mean() - c["share"]) < 4 * np.sqrt(c["share"] * (1 - c["share"]) / n)
        print(f"  {c['wall'][0]:6.0f}-{c['wall'][1]:2.0f} deg    {c['share']:11.1%} {m.mean():12.1%} "
              f"{cr['wall'][m].mean():8.1f} deg {c['depth'][0]:10.2f}-{c['depth'][1]:.2f} "
              f"{(cr['depth'][m] / cr['D'][m]).mean():10.3f}")
    print(f"  crater shares: {verdict('crater class shares', ok)}")
    print(f"  steepest wall a small fresh crater can have here: {gr.crater_shapes(0.10)[0][0]:.1f} deg\n")


def check_grid(g, ground):
    s = summary(g)
    ro = g["rocks"]
    # rocks in open ground: hits = count x (rover width + rock width) x length
    law = ROCK_LAWS[ground]
    rng = np.random.default_rng(5)
    D = gr.draw_sizes(400000, law, p("rock_min"), p("rock_max"), rng)
    tall = D * gr.draw_height_ratio(D.size, rng) > p("rock_limit")
    per_m2 = count_law(p("rock_min"), law) - count_law(p("rock_max"), law)
    want = per_m2 * tall.mean() * (2 * p("rover_half_width") + D[tall].mean()) * 1000.0
    z = (s["rock_hits_per_km"] - want) * s["route_km"] / np.sqrt(want * s["route_km"])
    print(f"  {ground:<8s} rocks hit per km: formula {want:6.1f}, built {s['rock_hits_per_km']:6.1f}, "
          f"z {z:4.1f}  {verdict(ground + ' hits per km', abs(z) < 4)}")
    # every tall rock inside the strip must be marked on the grid
    t = ro["h"] > p("rock_limit")
    r = np.rint((g["y0"] - ro["y"][t]) / g["res"]).astype(int)
    c = np.rint((ro["x"][t] - g["x0"]) / g["res"]).astype(int)
    ok = (r >= 0) & (c >= 0) & (r < g["hazard"].shape[0]) & (c < g["hazard"].shape[1])
    v = g["hazard"][r[ok], c[ok]]
    missed = int(((v != ROCK) & (v != OUTSIDE)).sum())
    print(f"  {ground:<8s} tall rocks missing from the obstacle map: {missed}  "
          f"{verdict(ground + ' rocks on the map', missed == 0)}")
    low = ~t
    r = np.rint((g["y0"] - ro["y"][low]) / g["res"]).astype(int)
    c = np.rint((ro["x"][low] - g["x0"]) / g["res"]).astype(int)
    ok = (r >= 0) & (c >= 0) & (r < g["hazard"].shape[0]) & (c < g["hazard"].shape[1])
    lost = int((g["hazard"][r[ok], c[ok]] == FREE).sum())
    print(f"  {ground:<8s} small rocks still marked as free ground: {lost}  "
          f"{verdict(ground + ' small rocks are caution', lost == 0)}")
    bare = np.where(g["hazard"] == CAUTION, FREE, g["hazard"])
    same = np.array_equal(gr.blocked_for_rover(bare, g["res"]), gr.blocked_for_rover(g["hazard"], g["res"]))
    print(f"  {ground:<8s} caution cells leave the no-go area as it was: "
          f"{verdict(ground + ' caution is not blocked', same)}")
    print(f"  {ground:<8s} small rocks under the rover {s['small_per_km']:.0f} per km, "
          f"caution on {s['share_caution']:.1%} of the ground")
    print(f"  {ground:<8s} tall rocks per 40 m cell {s['rocks_tall_per_cell']:.1f}, no-go area "
          f"{s['share_blocked']:.1%}, way through: {'yes' if s['way_all'] else 'NO'}\n")


def check_patches():
    title("ROCKY AREAS ON PATCHY GROUND")
    for share in (0.1, 0.2, 0.3):
        x, y = (v.ravel() for v in np.meshgrid(np.arange(0.0, 6000.0, 20.0), np.arange(0.0, 6000.0, 20.0)))
        got = np.array([(gr.rockiness(x, y, gr.rocky_areas(x, y, seed, share)) > 0).mean() for seed in range(6)])
        sd = got.std(ddof=1) / np.sqrt(got.size)
        ok = abs(got.mean() - share) < max(4 * sd, 0.01)
        print(f"  asked for {share:.0%} rocky, built {got.mean():.1%} over 6 areas of 36 km2   "
              f"{verdict(f'rocky share {share:.0%}', ok)}")
    print()

    g = build(TEST_ROUTE, "patchy", 1.0, seed=3, share=0.3)
    ro, res = g["rocks"], g["res"]
    level = gr.rockiness(ro["x"], ro["y"], g["areas"])
    r, c = np.nonzero(g["dist"] <= p("strip_half") + gr.PROFILE_R * p("crater_max") / 2.0)
    here = gr.rockiness(g["x0"] + c * res, g["y0"] - r * res, g["areas"])
    print(f"  {'':<22s}{'hectares':>9s}{'law':>9s}{'built':>8s}{'tall rocks per 40 m cell':>26s}{'z':>6s}")
    for name, lo, hi in (("outside", -1, 0), ("slightly rocky", 0, 0.5), ("very rocky", 0.5, 1)):
        m, cells = (level > lo) & (level <= hi) & ~ro["near"], (here > lo) & (here <= hi)
        law = ROCK_LAWS["typical" if name == "outside" else "blocky"]
        rate = (count_law(p("rock_min"), law) - count_law(p("rock_max"), law)) / (1.0 + gr.rim_share(1.0))
        want = rate * res ** 2 * (cells.sum() if name == "outside" else here[cells].sum())
        z = (m.sum() - want) / np.sqrt(max(want, 1))
        tall = (m & (ro["h"] > p("rock_limit"))).sum() / max(cells.sum() * res ** 2 / 1600.0, 1e-9)
        print(f"  {name:<22s}{cells.sum() * res ** 2 / 1e4:9.1f}{want:9.0f}{m.sum():8d}{tall:26.0f}{z:6.1f}   "
              f"{verdict(f'patchy: {name}', abs(z) < 4)}")
    print()


def check_same_place():
    title("SAME PLACE, SAME GROUND")
    one = build(np.array([[0.0, 0.0], [300.0, 0.0]]), "patchy", 1.0, seed=5, share=0.3)
    two = build(np.array([[150.0, -120.0], [150.3, 200.0]]), "patchy", 1.0, seed=5, share=0.3)

    def spots(g):
        r, c = np.nonzero(g["hazard"] != OUTSIDE)
        x, y = np.rint((g["x0"] / g["res"] + c)).astype(int), np.rint((g["y0"] / g["res"] - r)).astype(int)
        return {(i, j): v for i, j, v in zip(x.tolist(), y.tolist(), g["hazard"][r, c].tolist())}

    a, b = spots(one), spots(two)
    both = a.keys() & b.keys()
    wrong = sum(a[k] != b[k] for k in both)
    print(f"  two crossing routes share {len(both)} cells, different: {wrong}   "
          f"{verdict('same place, same ground', len(both) > 10000 and wrong == 0)}\n")


def plot_patches(path="figures/ground_patches.png"):
    shares = (0.1, 0.2, 0.3)
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 4.6), sharex=True)
    for ax, share in zip(axes, shares):
        g = build(np.array([[0.0, 0.0], [600.0, 0.0]]), "patchy", 1.0, seed=8, share=share)
        ro = g["rocks"]
        m = (ro["h"] > p("rock_limit")) & (np.abs(ro["y"]) < 40) & (ro["x"] > 0) & (ro["x"] < 600)
        ax.imshow(np.where(g["rocky"] > 0, g["rocky"], np.nan), cmap="Oranges", vmin=-0.1, vmax=2.2,
                  interpolation="none",
                  extent=[g["x0"], g["x0"] + g["rocky"].shape[1] * g["res"],
                          g["y0"] - g["rocky"].shape[0] * g["res"], g["y0"]])
        ax.plot(ro["x"][m], ro["y"][m], ".", color="#3b3f45", ms=1.6, mew=0)
        ax.plot([0, 600], [0, 0], color="#00b894", lw=1.4)
        ax.set_xlim(0, 600)
        ax.set_ylim(-40, 40)
        ax.set_title(f"{share:.0%} of the area is rocky", loc="left", fontsize=9.5)
        ax.set_ylabel("metres", fontsize=8.5)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("metres", fontsize=8.5)
    handles = [plt.Line2D([], [], color="#3b3f45", marker=".", ls="", label=f"Rock over {p('rock_limit') * 100:.0f} cm"),
               Patch(color="#fdd9b5", label="Rocky area, darker = more rocks"),
               plt.Line2D([], [], color="#00b894", label="Planned route")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}\n")


def compare_surveys():
    title("AGAINST REAL BOULDER AND CRATER COUNTS  (per km2; not a pass / fail test)")
    n = {k: count_law(np.array([1.0, 0.65]), v) * 1e6 for k, v in ROCK_LAWS.items()}
    print(f"  {'':<34s} {'surveyed':>14s} {'typical':>9s} {'blocky':>9s}")
    print(f"  {'Shackleton rim, peak (>= 1-4 m)':<34s} {'1800':>14s} {n['typical'][0]:9.0f} {n['blocky'][0]:9.0f}")
    print(f"  {'Shackleton map edge (>= 1-4 m)':<34s} {'1-300':>14s} {n['typical'][0]:9.0f} {n['blocky'][0]:9.0f}")
    print(f"  {'nearby ridge (>= 0.65 m)':<34s} {'116':>14s} {n['typical'][1]:9.0f} {n['blocky'][1]:9.0f}")
    print(f"  the first two rows use the laws at 1 m, the smallest boulder that survey could see")
    print(f"  Nobile craters >= 2.38 m: surveyed about {2746 / 0.25:.0f}, law "
          f"{count_law(2.38, CRATER_LAW) * 1e6:.0f}, doubled {count_law(2.38, CRATER_LAW, 2) * 1e6:.0f}\n")


def plot(grounds, path="figures/ground_strip.png"):
    colors = ["#eceff1", "#3b3f45", "#f47230", "#cf3f3b", "#f2c230"]
    fig, axes = plt.subplots(len(grounds), 1, figsize=(8.2, 3.9 * len(grounds)), squeeze=False)
    for ax, g in zip(axes[:, 0], grounds):
        res, mid = g["res"], g["route"].mean(axis=0)
        mid = g["route"][np.hypot(*(g["route"] - mid).T).argmin()] if len(g["route"]) > 2 else mid
        r, c = gr.to_cell(g, *mid)
        k, kr = int(45 / res), int(20 / res)
        r0, r1, c0, c1 = max(r - kr, 0), r + kr, max(c - k, 0), c + k
        haz = g["hazard"][r0:r1, c0:c1]
        nogo = gr.blocked_for_rover(g["hazard"], res)[r0:r1, c0:c1]
        ext = [0, haz.shape[1] * res, 0, haz.shape[0] * res]
        z = g["relief"][r0:r1, c0:c1]
        gy, gx = np.gradient(z, res)
        ax.imshow(gx - gy, cmap="gray", extent=ext, vmin=-0.6, vmax=0.6, interpolation="none")
        ax.imshow(np.ma.masked_where(~nogo | ((haz != FREE) & (haz != CAUTION)), nogo),
                  cmap=ListedColormap(["#257de0"]), alpha=0.28, extent=ext, interpolation="none")
        ax.imshow(np.ma.masked_where((haz == FREE) | (haz == OUTSIDE), haz), extent=ext, vmin=0, vmax=4,
                  cmap=ListedColormap(colors), interpolation="none")
        x = (g["route"][:, 0] - g["x0"]) - c0 * res
        y = (r1 * res) - (g["y0"] - g["route"][:, 1])
        ax.plot(x, y, color="#00b894", lw=1.6)
        ax.set_xlim(0, ext[1]); ax.set_ylim(0, ext[3])
        ax.set_title(f"{g['ground'].capitalize()} ground", loc="left", fontsize=10)
        ax.set_xlabel("metres"); ax.set_ylabel("metres")
    handles = [Patch(color=colors[1], label=f"Rock taller than {p('rock_limit') * 100:.0f} cm"),
               Patch(color=colors[4], label="Smaller rock (caution)"),
               Patch(color=colors[2], label=f"Crater wall over {p('slope_limit'):.0f} deg"),
               Patch(color="#257de0", alpha=0.28, label="Too close for the rover"),
               plt.Line2D([], [], color="#00b894", label="Planned route")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs("figures", exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}\n")


def main():
    report_params()
    built = {k: build(TEST_ROUTE, k, 1.0, seed=3) for k in ROCK_LAWS}
    title("COUNTS ON FLAT TEST GROUND  (|z| under 4 is a match)")
    for k, g in built.items():
        check_counts(f"{k} rocks", g["rocks"]["D"][~g["rocks"]["near"]], ROCK_LAWS[k], g["area"],
                     (0.1, 0.25, 0.5, 1.0), p("rock_max"), share=1.0 / (1.0 + gr.rim_share(1.0)))
    g2 = build(TEST_ROUTE, "typical", 2.0, seed=3)
    check_counts("craters", built["typical"]["craters"]["D"], CRATER_LAW, built["typical"]["area"],
                 (1.0, 2.0, 5.0, 10.0), p("crater_max"))
    check_counts("craters x2", g2["craters"]["D"], CRATER_LAW, g2["area"], (1.0, 2.0, 5.0, 10.0),
                 p("crater_max"), 2.0)
    check_shapes(g2)

    title("OBSTACLE MAP")
    for k, g in built.items():
        check_grid(g, k)
    again = build(TEST_ROUTE, "typical", 1.0, seed=3)
    other = build(TEST_ROUTE, "typical", 1.0, seed=4)
    same = np.array_equal(again["hazard"], built["typical"]["hazard"])
    diff = not np.array_equal(other["hazard"], built["typical"]["hazard"])
    print(f"  same seed gives the same ground, new seed a new one: {verdict('seeds', same and diff)}\n")

    check_patches()
    check_same_place()
    compare_surveys()
    plot(list(built.values()))
    plot_patches()
    title("RESULT")
    for name, ok in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n  {sum(ok for _, ok in RESULTS)} of {len(RESULTS)} checks passed\n")


if __name__ == "__main__":
    main()