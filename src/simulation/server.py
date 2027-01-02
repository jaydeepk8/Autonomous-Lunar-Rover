import sys
sys.path.insert(0, "src/hazards")

import json
import os
import queue
import secrets
import shutil
import socket
import subprocess
import threading
import time
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from live import Planner
from solver import CHANCES

PORT = 8000
WEB = "web"
VITE = "node_modules/vite/bin/vite.js"
app = FastAPI()
planner, one_at_a_time = None, threading.Lock()


class Place(BaseModel):
    cell: int = Field(ge=0)
    hour: float = Field(ge=0.0, le=800.0)
    after: str | None = None


class Done(BaseModel):
    trip: str


class Stay(BaseModel):
    trip: str
    hours: float = Field(ge=0.0, le=48.0)


def running(name):
    t = planner.trip
    if t is None or t.name != name:
        raise HTTPException(410, "This trip was stopped.")
    return t


def rested(name):
    if planner.rest is None or planner.rest["name"] != name:
        raise HTTPException(410, "The rover is not there any more. Start a new trip.")


def look(at):
    if at.after is None:
        return planner.check(at.cell, at.hour)
    rested(at.after)
    try:
        return planner.check_onward(at.cell, at.hour)
    except ValueError as e:
        return dict(ok=False, why=str(e))


def right(cell):
    if cell >= planner.world.shape[0] * planner.world.shape[1]:
        raise HTTPException(400, "This place is outside the map.")


def body(info, pack):
    head = json.dumps(dict(info, arrays=pack.list), default=float).encode()
    head += b" " * (-(len(head) + 4) % 4)
    return Response(len(head).to_bytes(4, "little") + head + b"".join(pack.parts), media_type="application/octet-stream")


@app.get("/api/ready")
def ready():
    return dict(ready=True, shape=planner.world.shape)


@app.get("/api/places")
def places(hour: float, after: str | None = None):
    planner.hurry()
    with one_at_a_time:
        if after is None:
            mask, battery = planner.places(hour % 800.0), planner.world.cap
        else:
            rested(after)
            try:
                battery, _, mask, _ = planner.onward(hour % 800.0)
            except ValueError as e:
                raise HTTPException(409, str(e))
        return Response(mask.astype("u1").tobytes(), media_type="application/octet-stream", headers={"x-battery": f"{battery:.0f}"})


@app.post("/api/check")
def check(at: Place):
    right(at.cell)
    planner.hurry()
    with one_at_a_time:
        return look(at)


@app.post("/api/trip")
def begin(at: Place):
    right(at.cell)
    with one_at_a_time:
        found = look(at)
        if not found["ok"]:
            raise HTTPException(400, found["why"])
        info = planner.begin(at.cell, found["start"], at.hour, luck=secrets.randbelow(10 ** 6), onward=at.after is not None)
        planner.trip.name = secrets.token_hex(4)
        return dict(info, trip=planner.trip.name, path=found["path"])


@app.get("/api/trip/{name}/next")
def following(name: str):
    t, end = running(name), time.time() + 20.0
    while time.time() < end:
        try:
            return body(*t.parts.get(timeout=0.25))
        except queue.Empty:
            if t.error:
                raise HTTPException(500, f"The planner stopped: {t.error}")
            running(name)
    return Response(status_code=204)


@app.post("/api/home")
def home(stay: Stay):
    t = running(stay.trip)
    if not t.reached:
        raise HTTPException(409, "The rover is not at the target.")
    t.hours = stay.hours
    t.go.set()
    return dict(ok=True)


@app.post("/api/continue")
def go_on(done: Done):
    with one_at_a_time:
        t = running(done.trip)
        if t.out is None or t.out["result"] not in ("done", "home without the target"):
            raise HTTPException(409, "The rover cannot continue from here.")
        return planner.stay()


@app.post("/api/stop")
def stop():
    planner.hurry()
    with one_at_a_time:
        planner.end()
    return dict(ok=True)


def ready_to_start():
    if not shutil.which("node"):
        sys.exit("  Node.js was not found, install it first")
    if not os.path.exists(os.path.join(WEB, VITE)):
        sys.exit("  run 'npm install' once in the web folder first")
    if not os.path.exists(CHANCES):
        sys.exit("  run 'python src/mdp/chances.py' once first, the rover needs its numbers")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit("  it is already running in another terminal, close that one first")


def main():
    global planner
    ready_to_start()
    print("\n  loading the map ...", flush=True)
    planner = Planner()
    print("  ready, the page opens now. Keep this window open, stop with Ctrl+C", flush=True)
    page = subprocess.Popen([shutil.which("node"), VITE, "--open"], cwd=WEB, stdin=subprocess.PIPE)
    try:
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", timeout_graceful_shutdown=1)
    except KeyboardInterrupt:
        pass
    finally:
        planner.end()
        page.terminate()
        page.wait()
        print("\n  stopped", flush=True)


if __name__ == "__main__":
    main()
