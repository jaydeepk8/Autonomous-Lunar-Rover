import sys
sys.path.insert(0, "src/illumination")
sys.path.insert(0, "src/energy")
sys.path.insert(0, "src/planning")

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

MODEL = "results/mission_model.json"
RUNS = "results/mission_runs.csv"
OUT = "figures"
RATES = ("2023", "2024")
RATE_NAME = {"2023": "2023 fault rate (1 per km, 5 h stop)",
             "2024": "2024 fault rate (1 per 5 km, 10 h stop)"}
PLANNERS = ("blind", "blind_lit", "aware")
NAME = {"blind": "Blind, no lights", "blind_lit": "Blind + lights", "aware": "Aware"}
COLOR = {"blind": "#f47230", "blind_lit": "#257de0", "aware": "#00b894"}
MARK = {"blind": "o", "blind_lit": "s", "aware": "^"}
INK, INK2, GRID = "#191919", "#5c5c5c", "#e4e4e4"

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#b5b5b5",
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT}/{name}.png and .pdf")


def main_groups():
    with open(MODEL) as f:
        d = json.load(f)
    return {(g["rate"], g["kappa"], g["planner"]): g for g in d["groups"] if g["scenario"] == "main"}


def plot_outcomes(g, kappa=1.0):
    parts = [("within budget", "Finished within budget", "#aab4bf", INK),
             ("turned back", "Turned back safely", "#d3d9df", INK),
             ("declined", "Declined before leaving", "#f1f3f5", INK),
             ("over budget", "Over budget", "#cf3f3b", "white"),
             ("stranded", "Stranded", "#6d1010", "white")]
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 3.9), sharex=True)
    for ax, rate in zip(axes, RATES):
        for i, pl in enumerate(PLANNERS):
            p = g[(rate, kappa, pl)]["per_100_offered"]
            left = 0.0
            for key, _, col, ink in parts:
                w = p[key]
                ax.barh(i, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.7)
                if w >= 3.5:
                    ax.text(left + w / 2, i, f"{w:.1f}", ha="center", va="center", color=ink, fontsize=8)
                left += w
            fail = p["over budget"] + p["stranded"]
            ax.text(101.5, i, f"{fail:.1f} failed", va="center", fontsize=9, fontweight="bold")
        ax.set_yticks(range(len(PLANNERS)), [NAME[p] for p in PLANNERS], color=INK, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(RATE_NAME[rate], loc="left", fontsize=9, color=INK2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
    axes[1].set_xlabel("Targets out of every 100 offered")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#b5b5b5", linewidth=0.5, label=n)
                        for _, n, c, _ in parts],
               loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "mission_outcomes")


def plot_kappa(g):
    ks = sorted({k for _, k, _ in g})
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0), sharex=True, sharey="row")
    for c, rate in enumerate(RATES):
        for r, key in enumerate(("over budget", "stranded")):
            ax = axes[r, c]
            for pl in PLANNERS:
                y = [100 * g[(rate, k, pl)]["share"][key] for k in ks]
                lo, hi = zip(*[g[(rate, k, pl)]["ci95"][key] for k in ks])
                ax.fill_between(ks, 100 * np.array(lo), 100 * np.array(hi), color=COLOR[pl],
                                alpha=0.16, linewidth=0)
                ax.plot(ks, y, color=COLOR[pl], marker=MARK[pl], lw=1.8, ms=5.5,
                        markeredgecolor="white", markeredgewidth=0.8)
            ax.set_ylim(bottom=0)
            ax.set_xticks(ks)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            if r == 0:
                ax.set_title(RATE_NAME[rate], loc="left", fontsize=9, color=INK2)
            else:
                ax.set_xlabel("Link strength κ")
    axes[0, 0].set_ylabel("Over budget (% of trips)")
    axes[1, 0].set_ylabel("Stranded (% of trips)")
    fig.legend(handles=[Line2D([], [], color=COLOR[p], marker=MARK[p], lw=1.8, ms=5.5,
                               markeredgecolor="white", label=NAME[p]) for p in PLANNERS],
               loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "mission_kappa")


def pick_trip(df, rate="2023", kappa=1.0, shape=(400, 400)):
    """A typical trip where only the blind planner breaks its budget; also counts the reverse."""
    m = df[(df.scenario == "main") & (df.rate == rate) & (df.kappa == kappa)]
    w = m.pivot(index=["hour", "target", "run"], columns="planner",
                values=["outcome", "drawdown", "reached", "faults"]).dropna()
    ok = {p: (w[("outcome", p)] == "within budget") for p in PLANNERS}
    bad = {p: w[("outcome", p)].isin(["over budget", "stranded"]) for p in PLANNERS}
    only_blind = w[bad["blind"] & ok["blind_lit"] & ok["aware"]]
    reverse = int((ok["blind"] & (bad["blind_lit"] | bad["aware"])).sum())
    print(f"  trips flown by all three planners: {len(w)}")
    print(f"  only the blind planner failed: {len(only_blind)};  "
          f"blind was fine but a planner with lights failed: {reverse}")
    c = only_blind[only_blind[("outcome", "blind")] == "over budget"]
    t = c.index.get_level_values("target").to_numpy()
    r, col = t // shape[1], t % shape[1]
    edge = np.minimum.reduce([r, col, shape[0] - 1 - r, shape[1] - 1 - col])
    far = c[("drawdown", "blind")].astype(float)
    keep = (edge >= 25) & (c[("faults", "aware")].astype(int) >= 1).to_numpy()
    far = far[keep] if keep.any() else far
    if far.empty:
        return None
    return (far - far.median()).abs().idxmin()


def plot_trip(rate="2023", kappa=1.0):
    import pandas as pd
    import montecarlo as mc
    from battery import p as batt_p
    from execute import World, fly
    from planner import Planner, budget_Wh

    df = pd.read_csv(RUNS, dtype={"rate": str})
    if "blind_lit" not in set(df.planner):
        print("  no blind_lit trips saved; run montecarlo.py --only lights first")
        return
    inp = mc.load_inputs()
    terr, H, q = inp["terr"], inp["H"], inp["q"]
    shape = terr["passable"].shape
    key = pick_trip(df, rate, kappa, shape)
    if key is None:
        print("  no matching example trip")
        return
    hour, target, run = float(key[0]), int(key[1]), int(key[2])
    di = int(np.flatnonzero(np.isclose(mc.TIMES, hour))[0])
    world = World(terr, H, q, rate)
    planners = {"blind": Planner("blind", terr, H, q, 0.0, rate),
                "blind_lit": Planner("blind_lit", terr, H, q, 0.0, rate, lights_always=True),
                "aware": Planner("aware", terr, H, q, kappa, rate)}
    trips, dep = {}, None
    for name, pl in planners.items():
        d = pl.departure(hour)
        dep = d if dep is None else dep
        trips[name] = fly(world, pl, d, target, kappa,
                          rng=np.random.default_rng([mc.SEED, di, target, run]), record=True)
        saved = df[(df.scenario == "main") & (df.rate == rate) & (df.kappa == kappa) & (df.hour == hour)
                   & (df.target == target) & (df.run == run) & (df.planner == name)].iloc[0]
        same = abs(saved.drawdown - trips[name]["drawdown"]) < 0.5
        r = trips[name]
        print(f"  {NAME[name]:<18s} {r['outcome']:<14s} faults {r['faults']}  used {r['drawdown']:5.0f} Wh  "
              f"{r['hours']:4.1f} h  {'matches saved run' if same else 'DIFFERS FROM SAVED RUN'}")

    cells = {n: np.array([divmod(x[1], shape[1]) for x in t["trace"]]) for n, t in trips.items()}
    allc = np.vstack(list(cells.values()))
    mid = (allc.min(0) + allc.max(0)) / 2
    half = max((allc.max(0) - allc.min(0)).max() / 2 + 5, 14)
    layer = np.where(~terr["passable"], 2, np.where(dep["lit"], 0, 1))
    cols = ["#fdf1bf", "#c5ccd4", "#868e97"]

    fig = plt.figure(figsize=(6.8, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.08)
    for j, n in enumerate(PLANNERS):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(layer, cmap=ListedColormap(cols), vmin=-0.5, vmax=2.5, interpolation="nearest")
        rc = cells[n]
        ax.plot(rc[:, 1], rc[:, 0], color="white", lw=3.6, solid_capstyle="round")
        ax.plot(rc[:, 1], rc[:, 0], color=COLOR[n], lw=2.0, solid_capstyle="round")
        f = [k for k, x in enumerate(trips[n]["trace"]) if x[5] == "fault"]
        ax.scatter(rc[f, 1], rc[f, 0], marker="X", s=42, color=INK, edgecolor="white", linewidth=0.8, zorder=4)
        ax.scatter(rc[0, 1], rc[0, 0], marker="o", s=34, color="white", edgecolor=INK, linewidth=1.2, zorder=5)
        tr, tc = divmod(target, shape[1])
        ax.scatter(tc, tr, marker="*", s=95, color="white", edgecolor=INK, linewidth=1.0, zorder=5)
        ax.set_xlim(mid[1] - half, mid[1] + half)
        ax.set_ylim(mid[0] + half, mid[0] - half)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
        k = trips[n]["faults"]
        ax.set_title(f"{NAME[n]}\n{k} fault{'' if k == 1 else 's'}, {trips[n]['hours']:.1f} h", fontsize=9, color=INK)
        if j == 0:
            L = 5 if half < 25 else 12.5
            x0, y0 = mid[1] - half * 0.9, mid[0] + half * 0.86
            ax.plot([x0, x0 + L], [y0, y0], color=INK, lw=2)
            ax.text(x0, y0 - half * 0.06, f"{L * 40:.0f} m", fontsize=7.5, va="bottom")

    ax = fig.add_subplot(gs[1, :])
    cap = batt_p("E_batt")
    tmax = max(t["hours"] for t in trips.values())
    for n in PLANNERS:
        tr = trips[n]["trace"]
        t = np.array([x[0] - hour for x in tr]); s = np.array([x[2] for x in tr])
        # wider line and mark underneath, so identical trips both stay visible
        under = n == "blind_lit"
        ax.plot(t, s, color=COLOR[n], lw=4.6 if under else 1.8, zorder=2 if under else 3)
        ax.scatter(t[-1], s[-1], marker=MARK[n], s=110 if under else 38, color=COLOR[n], edgecolor="white", linewidth=0.8, zorder=4)
    lim = cap - budget_Wh()
    ax.axhline(lim, color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax.text(tmax * 1.04, lim, "budget limit\n(30% used)", fontsize=8, va="center", color=INK2)
    low = min(cap - t["drawdown"] for t in trips.values())
    ax.set_xlim(0, tmax * 1.02)
    ax.set_ylim(min(low, lim) - 250, cap + 120)
    ax.set_xlabel("Hours since departure")
    ax.set_ylabel("Battery charge (Wh)")
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True); ax.tick_params(length=0)

    h1 = [Patch(facecolor=c, edgecolor="#b5b5b5", linewidth=0.5, label=l)
          for c, l in zip(cols, ("Sunlit at departure", "Shadow at departure", "Too steep"))]
    h2 = [Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=6, label="Start"),
          Line2D([], [], ls="", marker="*", mfc="white", mec=INK, ms=10, label="Target"),
          Line2D([], [], ls="", marker="X", mfc=INK, mec="white", ms=7, label="Fault stop")]
    fig.legend(handles=h1 + h2, loc="lower center", bbox_to_anchor=(0.5, 0.965), ncol=6, frameon=False,
               fontsize=8, columnspacing=1.2, handletextpad=0.5)
    h3 = [Line2D([], [], color=COLOR[p], marker=MARK[p], lw=2, ms=5.5, mec="white", label=NAME[p])
          for p in PLANNERS]
    ax.legend(handles=h3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
    print(f"  example: departure t = {hour:.0f} h, target {divmod(target, shape[1])}, run {run}")
    save(fig, "mission_trip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-trip", action="store_true", help="only the two figures made from the JSON")
    a = ap.parse_args()
    g = main_groups()
    print("\nfigure 1: outcomes"); plot_outcomes(g)
    print("figure 2: link strength"); plot_kappa(g)
    if not a.skip_trip:
        print("figure 3: example trip"); plot_trip()
    print()