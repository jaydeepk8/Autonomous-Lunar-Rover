import sys
sys.path.insert(0, "src/hazards")

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
import numpy as np

import route as rt
import trip as tr
from planner import budget_Wh, outbound_path
from sight import Sight
from trip import Trip, easy_start, safe_to_start

SEED = 44
MONTH = 708.7      # h
SHARES = (0.1, 0.2, 0.3)
RAW, SUMMARY = "results/test_drives.jsonl", "results/test_drives.json"
FIGURE, TRACKS, KEEP = "figures/test_drives.png", "results/trips/drive_{:02d}.json", 6
ROVERS = ("sees", "blind")
NAMES = dict(sees="Our rover", blind="Blind rover")
_W = {}


def init_worker():
    _W["world"], _W["planner"], _W["base"] = tr.inputs()
    _W["sight"] = Sight()


def pick(world, planner, i):
    rng, refused = np.random.default_rng([SEED, i]), 0
    while True:
        hour = float(rng.uniform(0.0, MONTH))
        dep = planner.departure(hour)
        ok = np.flatnonzero(planner.terr["passable"].ravel() & ~dep["lit"].ravel() & planner.accepts(dep)
                            & (planner.round_trip(dep) * rt.p("detour") <= budget_Wh()))
        if ok.size:
            target = int(rng.choice(ok))
            start = outbound_path(dep, target)[0]
            if safe_to_start(world, planner, start, target, hour):
                return hour, start, target, refused
            refused += 1


def one(i):
    if not _W:
        init_worker()
    world, planner, t0 = _W["world"], _W["planner"], time.time()
    share = SHARES[i % len(SHARES)]
    row = dict(i=i, share=share)
    try:
        hour, start, target, refused = pick(world, planner, i)
        seed = easy_start(world, start, i + 1, share)
        row.update(refused=refused, hour=round(hour, 2), start=int(start), target=target, seed=seed)
        for name in ROVERS:
            keep = name == "sees" and i < KEEP
            t = Trip(world, planner, "patchy", share, seed, _W["base"], _W["sight"], blind=name == "blind", record=keep)
            row[name] = t.fly(target, start, hour)
            if keep:
                tr.save(t, row[name], target, TRACKS.format(i), quiet=True)
    except Exception:
        row["error"] = traceback.format_exc()[-800:]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def replay(i):
    init_worker()
    share = SHARES[i % len(SHARES)]
    hour, start, target, refused = pick(_W["world"], _W["planner"], i)
    t = Trip(_W["world"], _W["planner"], "patchy", share, easy_start(_W["world"], start, i + 1, share), _W["base"],
             _W["sight"], record=True)
    print(f"\nTRIP {i}, t = {hour:.0f} h, {share:.0%} of the ground rocky"
          + (f", {refused} unsafe starts refused before it" if refused else "") + "\n")
    out = t.fly(target, start, hour)
    tr.show(t, out)
    tr.picture(t, out, target, f"figures/drive_{i:02d}.png")
    print()


def load():
    rows = {}
    if os.path.exists(RAW):
        with open(RAW) as f:
            for s in f:
                try:
                    r = json.loads(s)
                except ValueError:
                    continue
                if "error" not in r and "refused" in r:
                    rows[r["i"]] = r
    return rows


def column(rows, name, key):
    return np.array([float(r[name][key]) for r in rows])


def spread(f, n, times=4000):
    rng = np.random.default_rng(SEED)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.array([f(rng.integers(0, n, n)) for _ in range(times)])
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, (2.5, 97.5))] if len(v) else [np.nan, np.nan]


def measure(f, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(value=float(f(np.arange(n))), ci95=spread(f, n))


def text(m, digits=1, unit=""):
    return f"{m['value']:.{digits}f}{unit} [{m['ci95'][0]:.{digits}f}, {m['ci95'][1]:.{digits}f}]"


def summary(rows):
    n, out = len(rows), dict(trips=len(rows), seed=SEED, refused=sum(r["refused"] for r in rows))
    km = {k: column(rows, k, "driven") / 1000.0 for k in ROVERS}
    hits = {k: column(rows, k, "hits") for k in ROVERS}
    for k in ROVERS:
        c = {key: column(rows, k, key) for key in ("reached", "used", "new_routes", "charges", "faults", "battery_min")}
        lost = np.array([r[k]["result"] == "lost" for r in rows], dtype=float)
        out[k] = dict(
            km=float(km[k].sum()), hits=int(hits[k].sum()),
            hits_per_km=measure(lambda i, k=k: hits[k][i].sum() / km[k][i].sum(), n),
            hits_typical=measure(lambda i, k=k: np.median(hits[k][i]), n),
            no_hit=measure(lambda i, k=k: 100.0 * (hits[k][i] == 0).mean(), n),
            reached=measure(lambda i, c=c: 100.0 * c["reached"][i].mean(), n),
            lost=int(lost.sum()),
            used=measure(lambda i, c=c: c["used"][i].mean(), n),
            new_routes=measure(lambda i, c=c: c["new_routes"][i].mean(), n),
            charges=float(c["charges"].mean()), faults=float(c["faults"].mean()),
            battery_min=float(c["battery_min"].min()))
    s, b = ROVERS
    out["fewer_hits"] = measure(
        lambda i: 100.0 * (1.0 - (hits[s][i].sum() / km[s][i].sum()) / (hits[b][i].sum() / km[b][i].sum())), n)
    both = [r for r in rows if r[s]["reached"] and r[b]["reached"]]
    out["both"] = len(both)
    if both:
        for name, key in (("extra_distance", "driven"), ("extra_battery", "used")):
            x, y = column(both, s, key), column(both, b, key)
            out[name] = measure(lambda i, x=x, y=y: 100.0 * (x[i].sum() / y[i].sum() - 1.0), len(both))
    out["by_share"] = {}
    for share in SHARES:
        part = np.array([r["share"] == share for r in rows])
        if part.any():
            h, m = ({k: v[k][part] for k in ROVERS} for v in (hits, km))
            out["by_share"][str(share)] = dict(trips=int(part.sum()), **{
                k: measure(lambda i, k=k, h=h, m=m: h[k][i].sum() / m[k][i].sum(), int(part.sum())) for k in ROVERS})
    ours = [r[s] for r in rows if r[s]["reached"]]
    back = {k: [r for r in ours if r["back"] == k] for k in ("old", "new")}
    out["way_home"] = {k: dict(trips=len(v), km=sum(r["driven_back"] for r in v) / 1000.0,
                               hits=sum(r["hits_back"] for r in v)) for k, v in back.items()}
    ends = {}
    for k in ROVERS:
        for r in rows:
            why = r[k]["result"] if r[k]["reached"] or r[k]["result"] == "lost" else r[k]["reason"] or r[k]["result"]
            ends.setdefault(why, dict.fromkeys(ROVERS, 0))[k] += 1
    out["ends"] = ends
    return out


def show(o):
    s, b = (o[k] for k in ROVERS)
    print(f"\nTEST DRIVES, {o['trips']} trips, each flown by both rovers")
    print(f"  {o['refused']} more were refused before departure, no safe way back to lasting sunlight\n")
    print(f"  {'':<28s}{'our rover':>24s}{'blind rover':>24s}")

    def line(name, x, y):
        print(f"  {name:<28s}{x:>24s}{y:>24s}")
    line("driven", f"{s['km']:.1f} km", f"{b['km']:.1f} km")
    line("tall rocks hit", str(s["hits"]), str(b["hits"]))
    line("tall rocks hit per km", text(s["hits_per_km"]), text(b["hits_per_km"]))
    line("hits in a typical trip", text(s["hits_typical"]), text(b["hits_typical"]))
    line("trips without a hit, %", text(s["no_hit"], 0), text(b["no_hit"], 0))
    line("target reached, %", text(s["reached"], 0), text(b["reached"], 0))
    line("rovers lost", str(s["lost"]), str(b["lost"]))
    line("battery used per trip, Wh", text(s["used"], 0), text(b["used"], 0))
    line("lowest battery, Wh", f"{s['battery_min']:.0f}", f"{b['battery_min']:.0f}")
    line("new routes per trip", text(s["new_routes"]), text(b["new_routes"]))
    line("charges per trip", f"{s['charges']:.2f}", f"{b['charges']:.2f}")
    line("faults per trip", f"{s['faults']:.2f}", f"{b['faults']:.2f}")
    print(f"\n  hits per km, our rover against the blind one: {text(o['fewer_hits'], 0, '%')} fewer")
    if o["both"]:
        print(f"  where both reached the target ({o['both']} trips): distance {text(o['extra_distance'], 0, '%')} more, "
              f"battery {text(o['extra_battery'], 0, '%')} more")
    print("\n  hits per km by rocky share of the ground")
    for share, v in o["by_share"].items():
        print(f"    {float(share):4.0%}   {v['trips']:3d} trips   {text(v['sees']):>20s}{text(v['blind']):>24s}")
    print("\n  way home of our rover after the target")
    for k, v in o["way_home"].items():
        print(f"    {k} path   {v['trips']:3d} trips   {v['km']:5.1f} km   {v['hits']:3d} tall rocks hit")
    print("\n  how the trips ended")
    for why, v in sorted(o["ends"].items(), key=lambda e: -sum(e[1].values())):
        print(f"    {why:<32s}{v['sees']:4d}{v['blind']:6d}")
    print("\n  [ ] = 95% range over trips\n")


def picture(o, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color, mark = dict(sees="#1f6fd1", blind="#8a8f98"), dict(sees="o", blind="s")
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw=dict(width_ratios=(1.15, 1)))
        groups = [("All", dict(trips=o["trips"], **{k: o[k]["hits_per_km"] for k in ROVERS}))]
        groups += [(f"{float(s):.0%} rocky", v) for s, v in o["by_share"].items()]
        for k, dx in zip(ROVERS, (-0.09, 0.09)):
            x = np.arange(len(groups)) + dx
            v = np.array([g[k]["value"] for _, g in groups])
            lo, hi = np.array([g[k]["ci95"] for _, g in groups]).T
            ax.errorbar(x, v, yerr=(np.maximum(v - lo, 0), np.maximum(hi - v, 0)), fmt=mark[k], ms=7, lw=1.6,
                        color=color[k], label=NAMES[k])
            ax.annotate(f"{v[0]:.1f}", (x[0], v[0]), xytext=(-7 if k == "sees" else 7, 0), textcoords="offset points",
                        ha="right" if k == "sees" else "left", va="center", fontsize=9)
        ax.set_xticks(range(len(groups)), [f"{n}\n{g['trips']} trips" for n, g in groups])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_ylim(bottom=-0.03 * ax.get_ylim()[1])
        ax.set_ylabel("Tall rocks hit per km (95% range)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        kinds = ("Target reached,\nback in sunlight", "Target given up,\nback in sunlight", "Lost")

        def kind(r):
            return 2 if r["result"] not in ("done", "home without the target") else 0 if r["reached"] else 1
        for k, dy in zip(ROVERS, (-0.19, 0.19)):
            n = np.bincount([kind(r[k]) for r in rows], minlength=3)
            bx.barh(np.arange(3) + dy, n, 0.34, color=color[k], hatch="" if k == "sees" else "///", edgecolor="white", lw=0)
            for y, v in enumerate(n):
                bx.text(v + 0.012 * o["trips"], y + dy, str(v), va="center", fontsize=9)
        bx.set_yticks(range(3), kinds)
        bx.invert_yaxis()
        bx.set_xlim(0, o["trips"] * 1.05)
        bx.set_xlabel(f"Trips, out of {o['trips']}")
        handles, labels = ax.get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.legend(handles, labels, loc="lower center", ncol=2)
        os.makedirs("figures", exist_ok=True)
        fig.savefig(FIGURE, dpi=200, facecolor="white")
        plt.close(fig)
    print(f"  wrote {FIGURE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, default=99)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="forget the trips flown before")
    ap.add_argument("--show", type=int, default=None, metavar="N", help="fly only trip N and print what happens")
    ap.add_argument("--report", action="store_true", help="only print the numbers")
    a = ap.parse_args()
    if a.show is not None:
        return replay(a.show)
    os.makedirs("results", exist_ok=True)
    if a.fresh and os.path.exists(RAW):
        os.remove(RAW)
    rows = load()
    todo = [] if a.report else [i for i in range(a.trips) if i not in rows]
    failed = 0
    if todo:
        workers = min(a.workers or max(1, min(6, (os.cpu_count() or 2) - 1)), len(todo))
        print(f"\n  {len(todo)} trips to fly, {len(rows)} done before, {workers} at a time")
        t0 = time.time()
        with mp.Pool(workers, initializer=init_worker) as pool, open(RAW, "a") as f:
            for n, r in enumerate(pool.imap_unordered(one, todo), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if "error" in r:
                    failed += 1
                    print(f"  trip {r['i']:3d} FAILED\n{r['error']}", flush=True)
                    continue
                rows[r["i"]] = r
                left = (time.time() - t0) / n * (len(todo) - n) / 60.0
                print(f"  {n:3d}/{len(todo)}  trip {r['i']:3d}  hits {r['sees']['hits']:3d} against {r['blind']['hits']:3d}"
                      f"   {r['sees']['result']:<24s}{r['seconds']:6.0f} s   about {left:.0f} min left", flush=True)
    use = [rows[i] for i in sorted(rows) if i < a.trips]
    if not use:
        sys.exit("no trips flown yet")
    out = summary(use)
    show(out)
    if failed:
        print(f"  {failed} trips FAILED, run it again to retry them\n")
    with open(SUMMARY, "w") as f:
        json.dump(out, f, indent=1)
    print(f"  wrote {SUMMARY}")
    picture(out, use)
    print()


if __name__ == "__main__":
    main()
