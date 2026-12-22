import sys
sys.path.insert(0, "src/illumination")
sys.path.insert(0, "src/energy")
sys.path.insert(0, "src/planning")

import argparse
import bisect
import math
import numpy as np
import pandas as pd

import montecarlo as mc
from planner import Planner, outbound_path, home_path, budget_Wh, NO_PRED
from execute import World, fly, settings

CELL_M = 40.0
KEY = ["scenario", "rate", "speed_cm_s", "season_deg", "hibernate_W", "kappa", "planner",
       "hour", "target", "run"]


def km(a, b, w):
    (r0, c0), (r1, c1) = divmod(int(a), w), divmod(int(b), w)
    return CELL_M * math.hypot(r1 - r0, c1 - c0) / 1000.0


def path_km(path, w):
    return sum(km(a, b, w) for a, b in zip(path[:-1], path[1:]))


def end_of(view, idx):
    pr = view["home_pred"]
    n = 0
    while pr[idx] != NO_PRED and n < pr.size:
        idx, n = int(pr[idx]), n + 1
    return idx


def replay(row, inputs, cfg):
    terr, H, q = inputs["terr"], inputs["H"], inputs["q"]
    w = terr["passable"].shape[1]
    kw = dict(v_eff=row.speed_cm_s / 100.0 if row.scenario == "speed" else None,
              season=row.season_deg if row.scenario == "season" else None,
              p_hibernate=row.hibernate_W if row.scenario == "hibernate" else None)
    di = int(np.flatnonzero(np.isclose(cfg["times"], row.hour))[0])
    with settings(**kw):
        world = World(terr, H, q, str(row.rate))
        k = float(row.kappa) if row.planner == "aware" else 0.0
        pl = Planner(row.planner, terr, H, q, k, str(row.rate))
        dep = pl.departure(row.hour)

        views = []
        orig_view_at = pl.view_at

        def view_at(hour):
            v = orig_view_at(hour)
            views.append(v)
            return v
        pl.view_at = view_at

        moves = []
        orig_move = world.move

        def move(st, b, kappa, lights):
            newest = max(views, key=lambda v: v["hour"]) if views else None
            moves.append((st.t, st.idx, b, newest))
            return orig_move(st, b, kappa, lights)
        world.move = move

        r = fly(world, pl, dep, int(row.target), float(row.kappa),
                rng=np.random.default_rng([mc.SEED, di, int(row.target), int(row.run)]), record=True)

    out_plan = outbound_path(dep, int(row.target))
    home_plan = home_path(dep, int(row.target))
    ev = [e for *_, e in r["trace"]]
    t_turn = next((t for t, *_, e in r["trace"] if e in ("target", "turn back")), None)
    out_moves = [m for m in moves if t_turn is None or m[0] < t_turn]
    home_moves = [m for m in moves if t_turn is not None and m[0] >= t_turn]
    visited, revisits = set(), 0
    for _, a, b, _ in home_moves:
        revisits += b in visited
        visited.add(b)
    dests, changes = [], 0
    for _, a, b, v in home_moves:
        d = end_of(v, a) if v is not None else -1
        if dests and d != dests[-1][1]:
            changes += 1
        dests.append((_, d))
    drive_h = sum(km(a, b, w) for _, a, b, _ in moves) * 1000.0 / (world.v * 3600.0) \
        + sum(km(a, b, w) for _, a, b, _ in moves) * 1000.0 * world.stop_s / 3600.0
    fault_h = r["faults"] * world.T_rec
    return dict(r=r, w=w, start=out_plan[0], out_plan=out_plan, home_plan=home_plan,
                out_moves=out_moves, home_moves=home_moves, revisits=revisits,
                dest_changes=changes, dests=dests, drive_h=drive_h, fault_h=fault_h,
                waits=ev.count("wait"))


def summary_line(row, d):
    r, w = d["r"], d["w"]
    out_km = sum(km(a, b, w) for _, a, b, _ in d["out_moves"])
    home_km = sum(km(a, b, w) for _, a, b, _ in d["home_moves"])
    match = abs(r["drawdown"] - row.drawdown) < 0.5
    return (f"  {row.scenario:<9s} {row.rate} {row.speed_cm_s:5.1f} {row.season_deg:5.2f} k{row.kappa:3.1f} "
            f"{row.planner:<5s} t{row.hour:3.0f} tgt{int(row.target):6d} run{int(row.run)} | "
            f"plan out/home {path_km(d['out_plan'], w):4.2f}/{path_km(d['home_plan'], w):4.2f} km | "
            f"drove out/home {out_km:4.2f}/{home_km:5.2f} km | faults {r['faults']:2d} "
            f"({d['fault_h']:4.0f} h) drive {d['drive_h']:4.1f} h total {r['hours']:4.1f} h | "
            f"revisits {d['revisits']:3d} dest changes {d['dest_changes']:3d} | "
            f"{'same as CSV' if match else 'DIFFERS FROM CSV'}")


def detail(row, d):
    r, w = d["r"], d["w"]
    print(f"\n  step by step, home leg ({len(d['home_moves'])} moves; every 5th move and every "
          f"change of the charging cell it heads for)")
    print(f"  {'t+h':>6s} {'cell':>11s} {'km from start':>14s} {'heading to':>11s} "
          f"{'km to it':>9s} {'charge Wh':>10s}")
    tr_t = [x[0] for x in r["trace"]]
    tr_soc = [x[2] for x in r["trace"]]
    last = None
    for j, ((t, a, b, v), (_, dest)) in enumerate(zip(d["home_moves"], d["dests"])):
        if j % 5 == 0 or dest != last:
            k = bisect.bisect_right(tr_t, t)
            soc = tr_soc[min(k, len(tr_soc) - 1)]
            print(f"  {t - row.hour:6.1f} {str(divmod(a, w)):>11s} {km(a, d['start'], w):14.2f} "
                  f"{str(divmod(dest, w)):>11s} {km(a, dest, w):9.2f} {soc:10.0f}")
        last = dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="read the full run's CSV instead of the quick one")
    ap.add_argument("--outcome", default="stranded")
    a = ap.parse_args()
    cfg = mc.CONFIG["full" if a.full else "quick"]
    df = pd.read_csv(cfg["runs"], dtype={"rate": str})
    rows = df[df.outcome == a.outcome].drop_duplicates(KEY)
    rows = rows.sort_values(["faults", "hours"]).reset_index(drop=True)
    print(f"\n{len(rows)} '{a.outcome}' sorties in {cfg['runs']}; budget {budget_Wh():.0f} Wh\n")
    inputs = mc.load_inputs()
    worst, worst_ratio = None, 0.0
    for row in rows.itertuples():
        d = replay(row, inputs, cfg)
        print(summary_line(row, d), flush=True)
        home_km = sum(km(x, y, d["w"]) for _, x, y, _ in d["home_moves"])
        ratio = home_km / max(path_km(d["home_plan"], d["w"]), 0.04)
        if ratio > worst_ratio:
            worst, worst_ratio = (row, d), ratio
    if worst:
        print(f"\n  longest home leg against its plan: {worst_ratio:.1f}x")
        print(summary_line(*worst))
        detail(*worst)
    print()


if __name__ == "__main__":
    main()