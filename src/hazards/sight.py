# detection odds by light, distance and rock height, used by the planner and the 3D view

import json
import os
import sys
import numpy as np

ROCKS = "results/height_rocks.csv"
CHECK = "results/height_check.json"
TABLE = "results/sight.json"
LIGHTS = ("sunlit", "low_sun", "headlights", "dark")
NAME = {"sunlit": "Sun behind or side", "low_sun": "Facing the Sun", "headlights": "Headlights", "dark": "Dark, no lights"}
RANGE = (2.0, 8.0)                  # m, tested range
HEIGHTS = (0.0, 0.05, 0.10, 0.15, 9.0)
TALL = 0.15
H_OVER_D = (0.60, 0.28)             # SLS-SPEC-159 3.4.1.4
WIDTHS = np.geomspace(0.05, 3.0, 60)
READ_STEP = 0.005
HEIGHT_GRID = np.arange(0.0025, 1.5, 0.005)
READS = np.arange(0.0, 0.1501, READ_STEP)
QUANTILES = np.linspace(0.02, 0.98, 25)
MISSED, BLOCKED = "missed", "blocked"
STILL = 20                          # min cases
SPLIT = 0.10                        # m, tall rocks have bigger height errors


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def terms(distance, height):
    return np.stack(np.broadcast_arrays(1.0, np.asarray(distance, float) - 5.0,
                                        np.log2(np.maximum(height, 0.02) / 0.10)), axis=-1)


def fit(X, y, sign):
    # logistic fit, drops a term if its sign makes no sense
    use = np.ones(X.shape[1], bool)
    while True:
        w = np.zeros(X.shape[1])
        A = X[:, use]
        for _ in range(60):
            q = sigmoid(A @ w[use])
            step = np.linalg.solve((A * (q * (1 - q))[:, None]).T @ A + 0.5 * np.eye(use.sum()),
                                   A.T @ (y - q) - 0.5 * w[use])
            w[use] += step
            if np.abs(step).max() < 1e-8:
                break
        bad = use & (np.array(sign) * w < 0)
        if not bad.any():
            return w
        use &= ~bad


def chance_table(errors, measured):
    # P(h > TALL | width, reading); last column without a reading
    h = HEIGHT_GRID
    low, high = (np.array(e) for e in errors)
    out = np.zeros((len(WIDTHS), len(READS) + 1))
    for i, w in enumerate(WIDTHS):
        prior = np.exp(-0.5 * ((h / w - H_OVER_D[0]) / H_OVER_D[1]) ** 2) * (h > 0.1 * w) * (h < 1.2 * w)
        prior = prior / max(prior.sum(), 1e-12)
        lost = prior * (1 - measured)
        out[i, -1] = lost[h > TALL].sum() / max(lost.sum(), 1e-12)
        for j, r in enumerate(READS):
            like = np.where(h[:, None] < SPLIT, r - h[:, None] - low, r - h[:, None] - high)
            like = np.exp(-0.5 * (like / 0.01) ** 2).mean(axis=1) + 0.01
            like = prior * like * measured
            out[i, j] = like[h > TALL].sum() / max(like.sum(), 1e-12)
    return out


class Sight:

    def __init__(self, path=TABLE):
        with open(path) as f:
            self.d = json.load(f)
        self.tables = {}
        self.edges = np.array(self.d["rings"]["edges_m"])

    def chance(self, light, distance, height):
        near = np.clip(distance, *RANGE)
        q = sigmoid(terms(near, height) @ np.array(self.d["notice"][light]))
        return np.where(np.asarray(distance) > RANGE[1], 0.0, q)

    def noticed_from(self, light, height, luck):
        # luck is drawn once per rock, a second look from the same spot is not a new chance
        a, b, c = self.d["notice"][light]
        height, luck = np.broadcast_arrays(np.asarray(height, float), np.asarray(luck, float))
        need = np.log(np.clip(luck, 1e-9, 1 - 1e-9) / (1 - np.clip(luck, 1e-9, 1 - 1e-9)))
        room = a + c * np.log2(np.maximum(height, 0.02) / 0.10) - need
        far = np.where(room >= 0, RANGE[1], 0.0) if b == 0 else 5.0 + room / -b
        return np.where(far < RANGE[0], 0.0, np.minimum(far, RANGE[1]))

    def measured(self, light, distance, height):
        return sigmoid(terms(np.clip(distance, *RANGE), height) @ np.array(self.d["measure"][light]))

    def reading(self, light, height, luck):
        # true height + an error sampled from the real ones
        low, high = (np.interp(luck, QUANTILES, e) for e in self.d["error_m"][light])
        return np.asarray(height) + np.where(np.asarray(height) < SPLIT, low, high)

    def boxed(self, light, height):
        low, high = self.d["boxed"][light]
        return np.where(np.asarray(height) < TALL, low, high)

    def real_share(self, light):
        return self.d["real_share"][light]

    def tall_chance(self, light, width, reading):
        if light not in self.tables:
            self.tables[light] = chance_table(self.d["error_m"][light], self.measured(light, 5.0, HEIGHT_GRID))
        i = np.abs(np.log(np.maximum(width, 0.01))[..., None] - np.log(WIDTHS)).argmin(axis=-1)
        known = np.isfinite(reading)
        j = np.clip(np.rint(np.where(known, reading, 0.0) / READ_STEP).astype(int), 0, len(READS) - 1)
        return np.where(known, self.tables[light][i, j], self.tables[light][i, -1])

    def blocked_from(self):
        return self.d["blocked_from_m"]

    def blind(self, light, distance):
        # fraction with no stereo height
        return np.asarray(self.d["blind"][light])[self._ring(distance)]

    def false_marks(self, light, distance, kind):
        # per m2, kind = caution / blocked
        return np.asarray(self.d["false_per_m2"][kind][light])[self._ring(distance)]

    def _ring(self, distance):
        return np.clip(np.searchsorted(self.edges, distance, side="right") - 1, 0, len(self.edges) - 2)


def tidy(top, bottom, least=30.0):
    # rings with little ground are pulled to the mean
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    mean = top.sum() / max(bottom.sum(), 1e-9)
    return ((top + mean * least) / (bottom + least)).round(5).tolist()


def build(d, check):
    out = dict(notice={}, measure={}, error_m={}, boxed={}, real_share={}, blind={}, false_per_m2=dict(caution={}, blocked={}), cases={},
               blocked_from_m=float(np.mean(list(check["block_from_m"].values()))),
               rings=dict(edges_m=check["rings"]["edges_m"]), tested_range_m=RANGE)
    for light in LIGHTS:
        x = d[d.light == light]
        y = (x.level != MISSED).to_numpy(float)
        out["notice"][light] = fit(terms(x.ground_m, x.laser_m), y, (0, -1, 1)).round(5).tolist()
        got = x[x.level != MISSED]
        seen = got.stereo_m.notna()
        tall = got.laser_m >= TALL
        out["boxed"][light] = [round(float((m.box.sum() + 1) / (len(m) + 1)), 4) for m in (got[~tall], got[tall])]
        bare = got[(got.box == 0) & (got.blocked == 1)]
        false = float(np.sum(check["rings"].get(light, {}).get("false_blocked", 0)))
        out["real_share"][light] = round(float(((bare.laser_m >= TALL).sum() + 1) / (len(bare) + false + 2)), 4)
        out["measure"][light] = fit(terms(got.ground_m, got.laser_m), seen.to_numpy(float), (0, -1, 0)).round(5).tolist()
        got = got[seen]
        err, high = (got.stereo_m - got.laser_m).to_numpy(), (got.laser_m >= SPLIT).to_numpy()
        out["error_m"][light] = [np.quantile(e if len(e) >= STILL else err, QUANTILES).round(4).tolist()
                                 for e in (err[~high], err[high])] if len(err) >= STILL else None
        r = check["rings"].get(light)
        if r:
            g = np.array(r["ground_m2"])
            out["blind"][light] = tidy(g - np.array(r["seen_m2"]), g, 5.0)
            out["false_per_m2"]["caution"][light] = tidy(np.array(r["false_boxes"]) + r["false_low"], g)
            out["false_per_m2"]["blocked"][light] = tidy(r["false_blocked"], g)
        out["cases"][light] = len(x)
    for light in LIGHTS:
        out["error_m"][light] = out["error_m"][light] or out["error_m"]["headlights"]
    return out


def held_out(d, check):
    # fit on 3 groups, check on the 4th
    rows = []
    for g in sorted(d.group.unique()):
        t = build(d[d.group != g], check)
        for light in LIGHTS:
            x = d[(d.group == g) & (d.light == light)]
            q = sigmoid(terms(x.ground_m, x.laser_m) @ np.array(t["notice"][light]))
            rows.append((light, g, len(x), (x.level != MISSED).mean(), q.mean()))
    return rows


def play(s, d, light, seed=0):
    # monte carlo on the real rocks
    x = d[(d.light == light) & (d.laser_m >= TALL)]
    rng = np.random.default_rng(seed)
    n = 400
    h, away = np.tile(x.laser_m, n), np.tile(x.ground_m, n)
    noticed = rng.random(len(h)) < s.chance(light, np.minimum(away, RANGE[1]), h)
    known = rng.random(len(h)) < s.measured(light, away, h)
    high = s.reading(light, h, rng.random(len(h))) >= s.blocked_from()
    return noticed.mean(), (noticed & known & high).mean()


def figure(s, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2 = "#191919", "#666666"
    color = {"sunlit": "#257de0", "low_sun": "#f47230", "headlights": "#00b894", "dark": "#666666"}
    mark = {"sunlit": "o", "low_sun": "s", "headlights": "^", "dark": "D"}
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#c2c2c2",
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True)
    parts = ((0.0, 0.05, 0.035, "Rocks under 5 cm"), (0.05, 0.15, 0.09, "Rocks 5 to 15 cm"),
             (TALL, 9, 0.20, "Rocks 15 cm or taller"))
    away = np.linspace(*RANGE, 100)
    for ax, (lo, hi, show, title) in zip(axes, parts):
        for light in LIGHTS:
            x = d[(d.light == light) & (d.laser_m >= lo) & (d.laser_m < hi)]
            mid = x.laser_m.median() if len(x) else show
            ax.plot(away, 100 * s.chance(light, away, mid), color=color[light], lw=2, label=NAME[light],
                    ls="--" if light == "dark" else "-")
            for a in np.arange(2, 8, 1.5):
                y = x[(x.ground_m >= a) & (x.ground_m < a + 1.5)]
                if len(y) >= 8:
                    ax.plot(y.ground_m.mean(), 100 * (y.level != MISSED).mean(), mark[light], ms=6.5, color=color[light],
                            mec="white", mew=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Distance along the ground (m)")
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 103)
        ax.set_xlim(1.8, 8.2)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Rocks the rover notices (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.04, "Points: measured on NASA photos of unseen terrains. Lines: the curves the planner uses.",
             color=ink2)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/what_it_sees.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    print("  wrote figures/what_it_sees.png and .pdf")


def main():
    import pandas as pd
    d = pd.read_csv(ROCKS, dtype={"terrain": str})
    if "level" not in d:
        sys.exit("run the new height_check.py first")
    with open(CHECK) as f:
        check = json.load(f)
    every = len(d)
    d = d[d.laser_m.notna() & d.ground_m.notna()].copy()
    print(f"\n{len(d)} of {every} rock cases have a laser height and distance\n")

    print("ROCKS NOTICED, measured (cases)")
    print(f"  {'':<20s}{'height':<14s}" + "".join(f"{f'{a} to {a + 1} m':>14s}" for a in range(2, 8)))
    for light in LIGHTS:
        for lo, hi in zip(HEIGHTS, HEIGHTS[1:]):
            x = d[(d.light == light) & (d.laser_m >= lo) & (d.laser_m < hi)]
            text = ""
            for a in range(2, 8):
                y = x[(x.ground_m >= a) & (x.ground_m < a + 1)]
                text += f"{(f'{(y.level != MISSED).mean():.0%} ({len(y)})' if len(y) else '-'):>14s}"
            name = f"{lo * 100:.0f} to {hi * 100:.0f} cm" if hi < 1 else f"over {lo * 100:.0f} cm"
            print(f"  {NAME[light] if lo == 0 else '':<20s}{name:<14s}{text}")

    table = build(d, check)
    with open(TABLE, "w") as f:
        json.dump(table, f, indent=1)
    s = Sight()

    print("\nCAN WE TRUST THE CURVES? made from three groups, asked about the fourth (measured / curve)")
    rows = held_out(d, check)
    groups = sorted({r[1] for r in rows})
    print(f"  {'':<20s}" + "".join(f"{'group ' + g:>16s}" for g in groups))
    for light in LIGHTS:
        print(f"  {NAME[light]:<20s}" + "".join(f"{f'{r[3]:.0%} / {r[4]:.0%}':>16s}" for r in rows if r[0] == light))

    print("\nTALL ROCKS SENT THROUGH THE TABLE (measured / table)")
    print(f"  {'':<20s}{'noticed':>16s}{'blocked':>16s}")
    for light in LIGHTS:
        x = d[(d.light == light) & (d.laser_m >= TALL)]
        a, b = play(s, d, light)
        print(f"  {NAME[light]:<20s}{f'{(x.level != MISSED).mean():.0%} / {a:.0%}':>16s}"
              f"{f'{(x.level == BLOCKED).mean():.0%} / {b:.0%}':>16s}")

    print("\nWHAT THE PLANNER WILL USE")
    for a in (("9 of 10 tall rocks", "9 of 10 small rocks", "ground without a", "false caution", "false blocked"),
              ("(20 cm) noticed at", "(5 cm) noticed at", "height, 3 to 7 m", "per 10 m2", "per 10 m2")):
        print(f"  {'':<20s}{a[0]:>20s}{a[1]:>21s}{a[2]:>18s}{a[3]:>15s}{a[4]:>15s}")
    mid = np.arange(3.5, 7)
    for light in LIGHTS:
        tall, low = (float(s.noticed_from(light, h, 0.9)) for h in (0.20, 0.05))
        say = lambda v: f"{v:.1f} m" if v else "never"
        soft, hard = (10 * s.false_marks(light, mid, k).mean() for k in ("caution", "blocked"))
        print(f"  {NAME[light]:<20s}{say(tall):>20s}{say(low):>21s}{s.blind(light, mid).mean():18.0%}{soft:15.2f}{hard:15.2f}")
    print("\n  noticed tall rocks that also had a detector box: " + ", ".join(
        f"{NAME[k].lower()} {table['boxed'][k][1]:.0%}" for k in LIGHTS))
    print("  tall things without a box that are really a rock over 15 cm: " + ", ".join(
        f"{NAME[k].lower()} {table['real_share'][k]:.0%}" for k in LIGHTS))
    print(f"\n  blocked from {s.blocked_from() * 100:.1f} cm; tested from {RANGE[0]:.0f} to {RANGE[1]:.0f} m, "
          "nothing is promised beyond that")
    print(f"  wrote {TABLE}")
    figure(s, d)
    print()


if __name__ == "__main__":
    main()