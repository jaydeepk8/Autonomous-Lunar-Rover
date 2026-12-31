import sys
sys.path.insert(0, "src/hazards")

import argparse
import numpy as np

import trip as tr
from export import share_of_sun, sun_height


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, nargs="+", default=[0, 100, 200, 300, 400, 500, 600, 700])
    a = ap.parse_args()
    w = tr.inputs()[0]
    print("\n  hour    day    sunlit part of the site")
    for h in a.hours:
        el, az = w.sun(h)
        lit = share_of_sun(sun_height(w, el, az), w.H, az) > 0.0
        print(f"  {h:4.0f}    {int(h // 24) + 1:3d}    {100 * np.mean(lit):5.1f}%")
    print("\n  move the time slider to the same hour, the page must show the same number\n")


if __name__ == "__main__":
    main()
