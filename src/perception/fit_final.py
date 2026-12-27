# turns the stereo measurements into the perception quality q used by the energy model and planners

import json
import os
import numpy as np
import pandas as pd

CSV = os.path.join("results", "perception_binned.csv")
OUT = os.path.join("results", "q_model.json")

LOW_MAX = 105.0    # highest phase angle observed in the low band
HIGH_MIN = 170.0   # lowest phase angle observed in the high band
NOSUN_MIN_MS = 2048    # same rule as the first version; leaves out Terrain 1, which has only 1 s or less
FIRST_FIVE = ("Terrain01_LargeOnly", "Terrain03_MeanDistr", "Terrain06_Smooth",
              "Terrain11_FreshCrater", "Terrain12_OldCrater")
KEY = ["terrain", "position", "lighting", "depth_bin_mm"]


def best_exposure(d):
    # the exposure that leaves the fewest pixels too dark or too bright; longest one on a tie
    d = d.sort_values("exposure_ms", ascending=False, kind="stable").reset_index(drop=True)
    usable = 1 - d.frame_frac_dark - d.frame_frac_sat
    return d.loc[usable.groupby([d[k] for k in KEY]).idxmax()]


def usable_rows(d):
    return d[(d.lighting != "NoSun") | (d.groupby(["terrain", "position", "lighting"]).exposure_ms
                                        .transform("max") >= NOSUN_MIN_MS)]


def bands(a):
    s = a[(a.lighting != "NoSun") & a.phase_deg.notna()]
    n = a[a.lighting == "NoSun"]
    return dict(low=s[s.phase_deg <= LOW_MAX], high=s[s.phase_deg >= HIGH_MIN],
                headlight=n[n.lights == "Lon"], dark=n[n.lights == "Loff"])


def terrain_range(g, runs=4000):
    """95% range of the mean when the terrains, not the photos, are the independent samples."""
    parts = [x.coverage.to_numpy() for _, x in g.groupby("terrain")]
    rng = np.random.default_rng(1)
    total, count = np.array([x.sum() for x in parts]), np.array([x.size for x in parts])
    pick = rng.integers(len(parts), size=(runs, len(parts)))
    m = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return [round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])]


def band_report(name, g):
    ci = terrain_range(g)
    print(f"\n{name}:  n {len(g)}  mean {g.coverage.mean():.3f}  "
          f"95% range {ci[0]:.3f}-{ci[1]:.3f}  sd {g.coverage.std():.3f}")
    for t, gg in g.groupby("terrain"):
        print(f"    {t:32s} n {len(gg):3d}  mean {gg.coverage.mean():.3f}")
    return {
        "coverage": float(g.coverage.mean()), "ci95_by_terrain": ci, "sd": float(g.coverage.std()),
        "n": int(len(g)),
        "per_terrain": {t: round(float(gg.coverage.mean()), 4) for t, gg in g.groupby("terrain")},
    }


def by_exposure(d):
    print("\nWITHOUT SUN, BY EXPOSURE TIME  (mean coverage)")
    print(f"    {'exposure':>9s} {'headlights':>11s} {'dark':>7s}")
    out = {}
    n = d[d.lighting == "NoSun"]
    for e, g in n.groupby("exposure_ms"):
        h, k = g[g.lights == "Lon"].coverage.mean(), g[g.lights == "Loff"].coverage.mean()
        print(f"    {e:6d} ms {h:11.3f} {k:7.3f}")
        out[str(e)] = dict(headlight=round(float(h), 4), dark=round(float(k), 4))
    return out


def changes(d, new):
    """What moved since the old model, and why."""
    if not os.path.exists(OUT):
        return
    with open(OUT) as f:
        m = json.load(f)
    old = dict(low=m["sunlit"]["low_band"]["coverage"], high=m["sunlit"]["high_band"]["coverage"],
               headlight=m["headlight"]["coverage"], dark=m["dark"]["coverage"])
    five = d[d.terrain.isin(FIRST_FIVE) & ((d.lighting != "NoSun") | (d.exposure_ms >= 2048))]
    five = {k: g.coverage.mean() for k, g in bands(best_exposure(five)).items()}
    print("\nWHAT CHANGED")
    print(f"    {'':<10s} {'saved before':>13s} {'5 terrains, lights fixed':>25s} {'all terrains':>13s}")
    for k in old:
        print(f"    {k:<10s} {old[k]:13.3f} {five[k]:25.3f} {new[k].coverage.mean():13.3f}")


def main():
    d = pd.read_csv(CSV)
    if "folder" not in d:
        raise SystemExit("perception_binned.csv is the old version, run extract_binned.py first")
    left = d[~d.index.isin(usable_rows(d).index)]
    for (t, pos), x in left.groupby(["terrain", "position"]):
        err = x.med_err_mm.median()
        print(f"left out: {t} {pos} without sun, longest exposure {x.exposure_ms.max()} ms, "
              f"coverage {x.coverage.mean():.3f}" + (f", depth wrong by {err / 1000:.1f} m" if err > 1000 else ""))
    d = usable_rows(d)
    g = bands(best_exposure(d))
    low, high, head, dark = g["low"], g["high"], g["headlight"], g["dark"]
    terrains = sorted(d.terrain.unique())
    swapped = sorted({(r.terrain, r.pos_key) for r in d[["terrain", "pos_key", "folder", "lights"]]
                     .drop_duplicates().itertuples() if not r.folder.endswith("_" + r.lights)})
    print(f"terrains: {len(terrains)}")
    for t, pos in swapped:
        print(f"  lights corrected: {t} {pos}")

    print("\nLOW BAND flatness (linear trend within band):")
    slopes = {}
    for t, x in low.groupby("terrain"):
        slopes[t] = round(float(np.polyfit(x.phase_deg, x.coverage, 1)[0]), 6)
        print(f"    {t:32s} slope {slopes[t]:+.5f}/deg")
    sl_all = float(np.polyfit(low.phase_deg, low.coverage, 1)[0])
    print(f"    {'ALL':32s} slope {sl_all:+.5f}/deg")

    low_d = band_report("SUNLIT low  (phase <= 105)", low)
    high_d = band_report("SUNLIT high (phase >= 170)", high)
    head_d = band_report("HEADLIGHT (no sun, lights on)", head)
    dark_d = band_report("DARK (no sun, no lights)", dark)
    exposure = by_exposure(d)
    changes(d, g)

    low_d.update(phase_deg_max=LOW_MAX,
                 phases_observed=sorted(float(p) for p in low.phase_deg.unique()),
                 trend_slope_per_deg=round(sl_all, 6), trend_slope_per_terrain=slopes)
    high_d.update(phase_deg_min=HIGH_MIN,
                  phases_observed=sorted(float(p) for p in high.phase_deg.unique()))
    spread = head_d["per_terrain"].values()

    model = {
        "target": "stereo coverage: fraction of ground-truth pixels reconstructed",
        "q": "q = coverage",
        "d_of_q": "d = 1 - q, clipped to [0, 1]",
        "terrains": terrains,
        "sunlit": {
            "form": "piecewise constant over two observed phase-angle bands",
            "low_band": low_d,
            "high_band": high_d,
            "unobserved_band_deg": [LOW_MAX, HIGH_MIN],
            "unobserved_note": "the dataset contains no lighting geometry between "
                               "105 and 174 deg. The shape of the transition is "
                               "unknown. Interpolate linearly only as an explicit "
                               "modelling assumption, not as a fitted result.",
        },
        "headlight": head_d,
        "dark": dark_d,
        "no_sun_by_exposure_ms": exposure,
        "lights_corrected": [f"{t} {pos}" for t, pos in swapped],
        "limitations": [
            "Sunlit model is two measured constants, not a curve. Only 12 distinct "
            "sun-camera geometries exist, 10 of them below 105 deg phase.",
            "The high band rests on two phase angles (173.9, 174.8), both from the "
            "Sun_180 lamp, though seen from two camera positions.",
            "No range term. In-frame depth correlates with image row at -0.954 for "
            "a fixed downward-pitched stereo pair, so range and viewing geometry "
            "cannot be separated in this dataset.",
            "Depth accuracy is not modelled; geometry does not predict it "
            "out-of-sample.",
            f"Headlight coverage varies by terrain ({min(spread):.2f} to {max(spread):.2f}).",
            "The lights-on and lights-off folders are swapped in the source data for "
            + ", ".join(f"{t} {pos}" for t, pos in swapped) + ". This is shown by the photo "
            "brightness without sun and with sun; the labels are corrected here. An earlier "
            "version read one of them as a light leak, which made headlight coverage too low.",
            "Without sun the best photo is usually an 8 s exposure, which needs a stationary "
            "rover. Coverage at shorter exposures is listed in no_sun_by_exposure_ms.",
            "The dark photos still hold a little stray light from the lab, so real darkness "
            "is worse.",
            "Terrain 1 is left out of the headlight and dark values: its no-sun photos are 1 s or "
            "less, and in its lights-on photos stereo depth is wrong by 2 to 3 m, so the left and "
            "right photos do not seem to belong together.",
            "Coverage counts a pixel as measured if stereo gives any depth in range. In a few "
            "distance bins, mostly at position B, that depth is off by 0.5 to 1 m.",
            "Central-ROI mask applied (top 10%, bottom 30%, 10% each side) per the "
            "dataset readme, to exclude the sandbox lip.",
            "Stereo computed at half resolution for tractability; coverage is a "
            "ratio and is insensitive to this, absolute depth error is not.",
        ],
        "provenance": f"NASA POLAR stereo dataset, per-depth-bin labels, {len(terrains)} terrains "
                      f"in sunlight, {head.terrain.nunique()} without sun",
    }
    with open(OUT, "w") as f:
        json.dump(model, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()