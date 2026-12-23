# downloads the POLAR terrains that are missing from data/polar; safe to stop and run again

import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

URL = os.environ.get("POLAR_URL", "https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_download/")
ROOT = os.path.realpath("data/polar")
ZIPS = os.path.join(ROOT, "_zips")
TERRAINS = [
    "Terrain09_MediumOnly", "Terrain07_LargeSmallRocksSide", "Terrain08_1BigRock",
    "Terrain02_1BigRock", "Terrain04_MeanDistr", "Terrain05_MeanDistr", "Terrain10_MediumOnly",
]
MIN_FREE_GB = 4.0
TRIES = 8


def free_gb():
    return shutil.disk_usage(ROOT).free / 1e9


def fetch(name):
    path = os.path.join(ZIPS, name + ".zip")
    part = path + ".part"
    if os.path.exists(path):
        return path
    for attempt in range(TRIES):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(URL + name + ".zip", headers={"User-Agent": "Mozilla/5.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:      # server cannot resume, start again
                    have = 0
                length = r.headers.get("Content-Length")
                total = have + int(length) if length else None
                t0, start = time.time(), have
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        speed = (have - start) / 1e6 / max(time.time() - t0, 1e-3)
                        size = f" of {total / 1e6:.0f}" if total else ""
                        print(f"\r  {name}: {have / 1e6:6.0f}{size} MB  {speed:5.1f} MB/s   ",
                              end="", flush=True)
            print()
            if total and have < total:
                raise OSError("connection closed early")
            os.replace(part, path)
            return path
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:            # the saved part does not fit, start again
                os.remove(part)
                continue
            if e.code in (403, 404):
                raise
            print(f"\n  server error {e.code}, trying again")
        except OSError as e:
            print(f"\n  {e}, trying again from {have / 1e6:.0f} MB")
        time.sleep(min(2 ** attempt, 30))
    raise OSError(f"gave up on {name} after {TRIES} tries; run the script again to continue")


def unpack(name, path):
    tmp = os.path.join(ZIPS, name)
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise zipfile.BadZipFile("damaged file inside")
        z.extractall(tmp)
    # the terrain folder is the one that holds the PosA_... folders
    for d, dirs, _ in os.walk(tmp):
        if any(x.startswith("PosA_") for x in dirs):
            shutil.move(d, os.path.join(ROOT, name))
            shutil.rmtree(tmp, ignore_errors=True)
            os.remove(path)
            return
    raise OSError(f"no PosA folder found in {path}; look inside {tmp}")


def main():
    if not os.path.isdir(ROOT):
        sys.exit("data/polar not found, run this from the project folder")
    names = [n for n in TERRAINS if not os.path.isdir(os.path.join(ROOT, n))]
    print(f"\nsaving to {ROOT}  ({free_gb():.0f} GB free)")
    print(f"{len(TERRAINS) - len(names)} already here, {len(names)} to download\n")
    os.makedirs(ZIPS, exist_ok=True)
    failed = []
    for name in names:
        if free_gb() < MIN_FREE_GB:
            sys.exit(f"stopping: under {MIN_FREE_GB:.0f} GB free")
        try:
            path = fetch(name)
            print(f"  {name}: unpacking")
            unpack(name, path)
        except zipfile.BadZipFile:
            os.remove(os.path.join(ZIPS, name + ".zip"))
            failed.append((name, "damaged download, removed"))
        except OSError as e:
            failed.append((name, str(e)))
    if not os.listdir(ZIPS):
        os.rmdir(ZIPS)

    print("\nterrains in data/polar:")
    for n in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, n)
        if n.startswith("Terrain") and os.path.isdir(d):
            count = sum(f.endswith(".png") for _, _, fs in os.walk(d) for f in fs)
            print(f"  {n:<32s} {count:5d} images")
    for name, why in failed:
        print(f"  FAILED {name}: {why}")
    print()


if __name__ == "__main__":
    main()