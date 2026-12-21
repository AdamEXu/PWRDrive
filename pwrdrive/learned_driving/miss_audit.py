"""Every trip version 5 misses behind its filter, sorted by what stopped it, and where the time of
the trips it makes goes against the best possible.

    uv run python -m pwrdrive.learned_driving.miss_audit --game 2026 --episodes 6000
    uv run python -m pwrdrive.learned_driving.miss_audit --game 2025 --episodes 3000

Matches are `eval_v5`'s, on seeds of the "validation" block from `--first-seed` on, which no other
tool uses. Trips are played to LIMIT_S + EXTRA_S while the driver is shown the time left as if
the limit were LIMIT_S, so the first LIMIT_S are the trip as evaluated and the rest show which
misses would have arrived later.

The oracle is `route_eval.traffic_delay`'s search in space and time through the other robots'
recorded paths: its best time is the alone-on-the-field best plus what those paths cost it. A
miss is truly blocked when that is past the limit. Other misses are classed by the trip's tail,
from the last time it got PROGRESS_M nearer along its route than ever before: at the target
(DOCK_M) without meeting the arrival rule, held up by robots, stalled or dithering with nothing
in the way, or still making progress when the clock ran out.

Time of arrived trips: each decision loses its length less the distance covered at top speed,
and is put in one bucket, the first that holds, in the order of LOSS_BUCKETS. The gap to the best
time is those losses, plus the extra distance driven at top speed, less the best profile's own
acceleration and corner time.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .arena import ArenaEnv
from .arena_config import HUMAN_MATCH, MAX_ROBOTS, Role
from .arena_kernel import OBS_HINT
from .config import TICK, Outcome, seeds_for
from .eval_v5 import config as eval_config
from .field import REPO_ROOT, FieldArrays
from .geometry import in_zone, keepout_cast, njit
from .kernel import OBS_TARGET_YAW, OBS_TIME
from .route_eval import GRID_EVERY, GRID_M, _grid_time, best_time, free_grid, polyline
from .shield import NONE
from .shield_eval import make

OUT = REPO_ROOT / "runs" / "learned_driving" / "v5" / "diag"
SPLIT = "validation"
FIRST_SEED = 700_000
LIMIT_S = 15.0
EXTRA_S = 15.0
GRAVITY = 9.81
DOCK_M = 0.3
PROGRESS_M = 0.3
STALL_MPS = 0.2
CONTACT_M = 0.05
CLOSE_M = 0.3
NEAR_ROBOT_M = 1.0
TURNED_BACK_M = 2.0
LANE_PAD_M = 0.3
NEAR_STRUCTURE_M = 0.3
NEAR_LANE_M = 0.5
MATE_ON_TARGET_M = 0.7
GOAL_M = 0.2
STRICT = 1.2
LONG_TRIP_S = 7.5
LONG_ROUTE_M = 4.0
LOSS_BUCKETS = ("docking", "filter", "teammate within 0.3 m", "opponent within 0.3 m",
                "teammate 0.3-1 m away", "opponent 0.3-1 m away", "stalled", "trench",
                "near structures", "open")  # fmt: skip
STEP = ("x", "y", "speed", "w", "dist", "yaw_err", "path", "kind", "gap", "cmd", "mate_target",
        "foe_target", "foe_gap", "mate_gap", "defender_gap", "cover", "room")  # fmt: skip
WHY = ("off the route", "asked slow: target near", "asked slow: robot near",
       "asked slow: structure ahead", "asked slow: clear", "speeding up")  # fmt: skip
ASKED_SLOW = 0.7
ROOM_REACH_M = 3.0
SEE_M = 1.5


def play(controller: str, game_name: str, seeds: np.ndarray, threads: int):
    cfg = replace(eval_config(game_name), timeout_s=LIMIT_S + EXTRA_S)
    env = ArenaEnv(len(seeds), cfg, split=SPLIT, autoreset=False, threads=threads)
    c = make(controller, None, game_name)(env.spec)
    obs = env.reset(seeds=seeds, lineups=HUMAN_MATCH)
    S = env.state
    n, dt = len(seeds), cfg.decision_dt
    limit_ticks = int(round(LIMIT_S / TICK))
    steps = int(math.ceil(cfg.timeout_s / dt)) + 2
    log = {k: np.full((n, steps), np.nan, np.float32) for k in STEP}
    xy = np.full((n, steps, MAX_ROBOTS, 2), np.nan, np.float32)
    team, role, mark = S["team"].copy(), S["role"].copy(), S["mark"].copy()
    live = np.arange(MAX_ROBOTS)[None, :] < S["n"][:, None]
    others = live & (np.arange(MAX_ROBOTS)[None, :] > 0)
    mate = others & (team == team[:, :1])
    foe = others & (team != team[:, :1])
    defender = foe & (role == Role.DEFENDER) & (mark == 0)
    half = S["half"].copy()
    F = env.field.arrays
    actions = np.zeros((n, MAX_ROBOTS, 3), np.float32)
    active = np.ones(n, bool)
    t = 0
    while active.any():
        o = obs[:, 0]
        o[:, OBS_TIME] = np.maximum(1.0 - (S["tick"] - S["t0"][:, 0]) / limit_ticks, 0.0)
        actions[:, 0] = c.act(o, active)
        r = np.flatnonzero(active)
        xy[r, t, :, 0], xy[r, t, :, 1] = S["x"][r], S["y"][r]
        L = {k: log[k] for k in STEP}
        L["x"][r, t], L["y"][r, t] = S["x"][r, 0], S["y"][r, 0]
        L["speed"][r, t] = np.hypot(S["vx"][r, 0], S["vy"][r, 0])
        L["w"][r, t] = S["w"][r, 0]
        tx, ty = S["tx"][r, 0], S["ty"][r, 0]
        L["dist"][r, t] = np.hypot(S["x"][r, 0] - tx, S["y"][r, 0] - ty)
        L["yaw_err"][r, t] = np.degrees(np.abs(np.arctan2(o[r, OBS_TARGET_YAW + 1],
                                                          o[r, OBS_TARGET_YAW])))  # fmt: skip
        L["path"][r, t] = o[r, OBS_HINT + 3] * 10.0
        st = getattr(getattr(c, "shield", None), "states", None)
        if st is not None and len(st) == n:
            L["kind"][r, t] = st["kind"][r]
            L["gap"][r, t] = st["gap"][r]
        L["cmd"][r, t] = np.hypot(actions[r, 0, 0], actions[r, 0, 1])
        L["room"][r, t] = room_ahead(F, S["x"][r, 0], S["y"][r, 0], S["yaw"][r, 0], half[r, 0],
                                     actions[r, 0, 0], actions[r, 0, 1])  # fmt: skip
        gap = np.hypot(S["x"][r] - S["x"][r, :1], S["y"][r] - S["y"][r, :1])
        gap = gap - half[r, :1] - half[r]
        at = np.hypot(S["x"][r] - tx[:, None], S["y"][r] - ty[:, None])
        L["mate_target"][r, t] = np.where(mate[r], at, np.inf).min(1)
        L["foe_target"][r, t] = np.where(foe[r], at, np.inf).min(1)
        L["cover"][r, t] = np.where(others[r], at - half[r] - half[r, :1], np.inf).min(1)
        L["foe_gap"][r, t] = np.where(foe[r], gap, np.inf).min(1)
        L["mate_gap"][r, t] = np.where(mate[r], gap, np.inf).min(1)
        L["defender_gap"][r, t] = np.where(defender[r], gap, np.inf).min(1)
        obs, *_ = env.step(actions)
        t += 1
        active = S["outcome"] == 0
    r = np.arange(n)
    xy[r, min(t, steps - 1), :, 0], xy[r, min(t, steps - 1), :, 1] = S["x"], S["y"]
    world = {"team": team, "role": role, "mark": mark, "half": half, "n": S["n"].copy(),
             "delay": S["delay"][:, 0].copy(), "defended": defender.any(1), "dt": dt}  # fmt: skip
    return env.records(), log, xy, world, env.field.arrays


@njit
def room_ahead(F, x, y, yaw, half, ax, ay):
    """Metres the bumpers can slide along each command before a structure or closed bump."""
    out = np.full(len(x), ROOM_REACH_M)
    for k in range(len(x)):
        size = math.hypot(ax[k], ay[k])
        if size > 0.05:
            out[k] = keepout_cast(F, x[k], y[k], yaw[k], half[k], ax[k] / size, ay[k] / size,
                                  ROOM_REACH_M)  # fmt: skip
    return out


def plant_time(F: FieldArrays, pts: np.ndarray, vtop: float, a0: float, droop: float, cof: float,
               bump_mps: float) -> float:  # fmt: skip
    """`route_eval.best_time` with the plant's motor droop and tire grip: speeding up at
    a0 - droop v, braking at a0 + droop v, both at most cof g."""
    ds = 0.02
    seg = np.diff(pts, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    keep = lengths > 1e-9
    pts, seg, lengths = np.vstack((pts[:1], pts[1:][keep])), seg[keep], lengths[keep]
    if len(lengths) == 0:
        return 0.0
    s_at = np.concatenate(([0.0], np.cumsum(lengths)))
    m = max(int(math.ceil(s_at[-1] / ds)), 1)
    s = np.linspace(0.0, s_at[-1], m + 1)
    k = np.minimum(np.searchsorted(s_at, s, side="right") - 1, len(lengths) - 1)
    xy = pts[k] + seg[k] * ((s - s_at[k]) / lengths[k])[:, None]
    cap = np.full(m + 1, vtop)
    if bump_mps > 0.0:
        for z in range(F.zone_n.shape[0]):
            inside = np.array([in_zone(F, z, x, y) for x, y in xy])
            cap[inside] = np.minimum(cap[inside], bump_mps)
    grip = cof * GRAVITY
    for v in range(1, len(lengths)):
        u0, u1 = seg[v - 1] / lengths[v - 1], seg[v] / lengths[v]
        turn = math.acos(float(np.clip(u0 @ u1, -1.0, 1.0)))
        if turn > 1e-6:
            radius = 0.15 / (1.0 / math.cos(0.5 * turn) - 1.0) if turn < math.pi else 0
            at = int(round(s_at[v] / s[-1] * m))
            cap[at] = min(cap[at], math.sqrt(min(a0, grip) * radius))
    v = cap.copy()
    v[0] = v[-1] = 0.0
    step = s[1] - s[0]
    for i in range(1, m + 1):
        a = min(max(a0 - droop * v[i - 1], 0.05), grip)
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * a * step))
    for i in range(m - 1, -1, -1):
        a = min(a0 + droop * v[i + 1], grip)
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * a * step))
    mid = 0.5 * (v[1:] + v[:-1])
    return float(np.sum(step / np.maximum(mid, 1e-3)))


def references(F: FieldArrays, e: np.ndarray, world: dict) -> dict[str, np.ndarray]:
    """Per trip: route length, the best time alone, the same with the plant's limits, command
    delay and drive lag, and the best time's last DOCK_M."""
    n = len(e)
    out = {k: np.empty(n) for k in ("route_m", "best", "plant_best", "best_dock", "via_lane")}
    out["lanes"] = np.zeros(n, np.int64)
    for i, r in enumerate(e):
        pts = polyline(F, (float(r["x0"][0]), float(r["y0"][0])),
                       (float(r["tx"][0]), float(r["ty"][0])))  # fmt: skip
        vmax = float(r["max_speed"][0])
        tau, gain, a0, droop, _, cof, _, _ = (float(v) for v in r["plant"][0])
        out["route_m"][i] = float(np.hypot(*np.diff(pts, axis=0).T).sum())
        fine = np.concatenate(
            [np.linspace(a, b, 20) for a, b in zip(pts[:-1], pts[1:], strict=True)]
        )
        out["via_lane"][i] = float(in_trench(F, fine[:, 0], fine[:, 1], 0.0).any())
        for k, b in enumerate(F.lane):
            x, y = fine[:, 0], fine[:, 1]
            if ((x >= b[4]) & (x <= b[6]) & (y >= b[5]) & (y <= b[7])).any():
                out["lanes"][i] |= 1 << k
        out["best"][i] = best_time(F, pts, vmax, a0, F.bump_mps)
        drive = plant_time(F, pts, gain * vmax, a0, droop, cof, F.bump_mps)
        out["plant_best"][i] = world["delay"][i] * TICK + tau + drive
        d = min(DOCK_M, out["route_m"][i] / 2)
        out["best_dock"][i] = math.sqrt(2.0 * d / a0)
    return out


@njit
def _reach_time(free, x0, y0, gx, gy, others, radius, step, vmax, dt, cap, goal_m):
    """`route_eval._grid_time` that must end on a cell within goal_m of the goal while the
    goal itself is clear of every other robot."""
    nx, ny = free.shape
    reach = max(int(vmax * dt / step + 0.5), 1)
    now = np.zeros((nx, ny), np.bool_)
    now[min(max(int(x0 / step), 0), nx - 1), min(max(int(y0 / step), 0), ny - 1)] = True
    T = others.shape[0]
    for t in range(1, cap):
        nxt = np.zeros((nx, ny), np.bool_)
        ot = others[min(t, T - 1)]
        for i in range(nx):
            for j in range(ny):
                if not now[i, j]:
                    continue
                for di in range(-reach, reach + 1):
                    for dj in range(-reach, reach + 1):
                        if di * di + dj * dj > reach * reach:
                            continue
                        a, b = i + di, j + dj
                        if a < 0 or b < 0 or a >= nx or b >= ny or nxt[a, b] or not free[a, b]:
                            continue
                        px, py = (a + 0.5) * step, (b + 0.5) * step
                        ok = True
                        for k in range(ot.shape[0]):
                            if (px - ot[k, 0]) ** 2 + (py - ot[k, 1]) ** 2 < radius[k] ** 2:
                                ok = False
                                break
                        if ok:
                            nxt[a, b] = True
        clear = True
        for k in range(ot.shape[0]):
            if (gx - ot[k, 0]) ** 2 + (gy - ot[k, 1]) ** 2 < radius[k] ** 2:
                clear = False
                break
        if clear:
            r = int(goal_m / step) + 1
            ci, cj = int(gx / step), int(gy / step)
            for a in range(max(ci - r, 0), min(ci + r + 1, nx)):
                for b in range(max(cj - r, 0), min(cj + r + 1, ny)):
                    if nxt[a, b] and ((a + 0.5) * step - gx) ** 2 + ((b + 0.5) * step - gy) ** 2 \
                            <= goal_m**2:  # fmt: skip
                        return t * dt
        now = nxt
    return math.nan


def _oracle_chunk(args):
    F, e, xy, half, dt, cap_s = args
    free = free_grid(F, float(half[0, 0]))
    step_s = dt * GRID_EVERY
    cap = int(round(cap_s / step_s)) + 1
    out = np.full((len(e), 4), math.nan)
    for i, r in enumerate(e):
        n = int(r["n"])
        others = np.ascontiguousarray(xy[i, ::GRID_EVERY, 1:n].astype(np.float64))
        radius = half[i, 1:n] + half[i, 0]
        a = (float(r["x0"][0]), float(r["y0"][0]), float(r["tx"][0]), float(r["ty"][0]))
        vmax = float(r["max_speed"][0])
        empty = others[:1] * 0.0 - 99.0
        out[i, 0] = _grid_time(free, *a, empty, radius, GRID_M, vmax, step_s, cap)
        out[i, 1] = _grid_time(free, *a, others, radius, GRID_M, vmax, step_s, cap)
        out[i, 2] = _reach_time(free, *a, empty, radius, GRID_M, vmax, step_s, cap, GOAL_M)
        out[i, 3] = _reach_time(free, *a, others, radius * STRICT, GRID_M, vmax, step_s, cap,
                                GOAL_M)  # fmt: skip
    return out


def fill_forward(xy: np.ndarray) -> np.ndarray:
    """Robots stay where they were last seen once a trip has ended."""
    out = xy.copy()
    for t in range(1, out.shape[1]):
        gone = np.isnan(out[:, t])
        out[:, t][gone] = out[:, t - 1][gone]
    return out


def oracle(F, e, xy, half, dt, workers: int, cap_s: float) -> np.ndarray:
    """(N, 4) seconds of the fastest way through, nan if none within cap_s: `route_eval`'s
    search on the empty field and through the others' recorded paths, then the strict search
    (ending on the target while it is clear, others' discs STRICT times as wide) likewise."""
    xy = fill_forward(xy)
    chunks = np.array_split(np.arange(len(e)), workers * 6)
    tasks = [(F, e[c], xy[c], half[c], dt, cap_s) for c in chunks if len(c)]
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        return np.concatenate(list(pool.map(_oracle_chunk, tasks)))


def oracle_best(best: np.ndarray, orc: np.ndarray, strict: bool) -> np.ndarray:
    """The best time alone plus what traffic cost the search; inf where it found no way."""
    e, b = (orc[:, 2], orc[:, 3]) if strict else (orc[:, 0], orc[:, 1])
    out = best + np.clip(b - e, 0.0, None)
    out = np.where(np.isfinite(b), out, np.inf)
    return np.where(np.isfinite(e), out, np.nan)


def lane_occupied(F, xy: np.ndarray, lanes: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Share of each trip's decisions with another robot's centre in or within LANE_PAD_M of a
    trench lane its route runs through."""
    x, y = xy[..., 1:, 0], xy[..., 1:, 1]
    busy = np.zeros(xy.shape[:2], bool)
    for k, b in enumerate(F.lane):
        mine = (lanes >> k) & 1 > 0
        if not mine.any():
            continue
        p = LANE_PAD_M
        inside = (x > b[4] - p) & (x < b[6] + p) & (y > b[5] - p) & (y < b[7] + p)
        busy[mine] |= inside[mine].any(-1)
    upto = np.arange(xy.shape[1])[None, :] < steps[:, None]
    return (busy & upto).sum(1) / np.maximum(steps, 1)


def in_trench(F, x: np.ndarray, y: np.ndarray, pad: float) -> np.ndarray:
    out = np.zeros(len(x), bool)
    for b in F.lane:
        out |= (x > b[4] - pad) & (x < b[6] + pad) & (y > b[5] - pad) & (y < b[7] + pad)
    return out


def waste(F, log: dict, i: int, T: int, vmax: float, dt: float) -> dict[str, float]:
    """Seconds of the trip's first T decisions not spent gaining route at top speed, by what
    our robot was doing then (the first of WASTE that holds)."""
    g = {k: log[k][i, : T + 1].astype(np.float64) for k in STEP}
    m = min(T, int(np.sum(np.isfinite(g["x"]))) - 1)
    if m < 1:
        return {}
    gain = np.clip(g["path"][:m] - g["path"][1 : m + 1], 0.0, None)
    lost = dt - np.minimum(gain / vmax, dt)
    s = {k: v[:m] for k, v in g.items()}
    near_target = s["dist"] < 1.5
    mate_nearer = s["mate_gap"] <= s["foe_gap"]
    contexts = (
        ("at target", s["dist"] < DOCK_M),
        ("teammate on target", near_target & (s["mate_target"] < MATE_ON_TARGET_M)),
        ("opponent on target", near_target & (s["foe_target"] < MATE_ON_TARGET_M)),
        ("held by defender", s["defender_gap"] < CONTACT_M),
        ("held by opponent", s["foe_gap"] < CONTACT_M),
        ("teammate within 0.3 m", (s["mate_gap"] < CLOSE_M) & mate_nearer),
        ("opponent within 0.3 m", s["foe_gap"] < CLOSE_M),
        ("filter's planner", np.nan_to_num(s["kind"]) == 3),
        ("filter", np.nan_to_num(s["kind"]) != NONE),
        ("teammate 0.3-1 m away", (s["mate_gap"] < NEAR_ROBOT_M) & mate_nearer),
        ("opponent 0.3-1 m away", s["foe_gap"] < NEAR_ROBOT_M),
        ("trench", in_trench(F, s["x"], s["y"], NEAR_LANE_M)),
        ("near structure", np.nan_to_num(s["gap"], nan=9.0) < NEAR_STRUCTURE_M),
        ("stalled in the clear", s["speed"] < STALL_MPS),
        ("moving without gain in the clear", np.ones(m, bool)),
    )
    taken = np.zeros(m, bool)
    out = {}
    for name, mask in contexts:
        use = mask & ~taken
        out[name] = float(lost[use].sum())
        taken |= use
    return out


BLOCKING = ("teammate on target", "opponent on target", "held by defender", "held by opponent",
            "teammate within 0.3 m", "opponent within 0.3 m")  # fmt: skip


def features(F, log: dict, i: int, limit: int, dt: float, arrive) -> dict:
    T = min(limit, int(np.sum(np.isfinite(log["x"][i]))))
    g = {k: log[k][i, :T].astype(np.float64) for k in STEP}
    last = slice(max(T - int(round(2.0 / dt)), 0), T)
    least = np.fmin.accumulate(g["path"])
    k0 = int(np.argmax(g["path"] <= least[-1] + PROGRESS_M))
    pos_ok = g["dist"][last] <= arrive["pos"]
    yaw_ok = g["yaw_err"][last] <= math.degrees(arrive["yaw"])
    slow_ok = (g["speed"][last] <= arrive["speed"]) & (np.abs(g["w"][last]) <= arrive["omega"])
    return {
        "no_progress_s": (T - k0) * dt,
        "turned_back_m": float(np.nanmax(g["path"] - least)),
        "path_end": float(g["path"][-1]),
        "dist_end": float(g["dist"][-1]),
        "dist_min": float(np.nanmin(g["dist"])),
        "yaw_end": float(g["yaw_err"][-1]),
        "near_s": float((g["dist"] < DOCK_M).sum() * dt),
        "near_last_share": float((g["dist"][last] < DOCK_M).mean()),
        "pos_ok_last": float(pos_ok.mean()),
        "yaw_ok_last": float(yaw_ok.mean()),
        "slow_ok_last": float(slow_ok.mean()),
        "all_but_yaw_last": float((pos_ok & slow_ok & ~yaw_ok).mean()),
        "covered_last": float(np.mean(g["cover"][last] < 0.0)),
        "robot_close_last": float(np.mean(np.fmin(g["foe_gap"], g["mate_gap"])[last] < CLOSE_M)),
        "mean_speed": float(np.nanmean(g["speed"])),
        "mean_cmd": float(np.nanmean(g["cmd"])),
    }


def classify(f: dict, w: dict, outcome: str, strict_s: float, lenient_s: float,
             cover: str) -> tuple[str, str]:  # fmt: skip
    """(class, detail) of one trip that did not arrive in time."""
    if outcome == "structure":
        return "structure crash", ""
    if not lenient_s <= LIMIT_S:
        return "truly blocked", cover
    if not strict_s <= LIMIT_S:
        return "blocked unless squeezing", cover
    if f["near_last_share"] > 0.5 or (w and max(w, key=w.get) == "at target"):
        robot = f["covered_last"] > 0.3 or f["robot_close_last"] > 0.5
        if f["all_but_yaw_last"] > 0.5:
            which = "heading only"
        elif f["pos_ok_last"] < 0.5:
            which = "short of the spot"
        elif f["slow_ok_last"] < 0.5:
            which = "still moving"
        else:
            which = "heading and more"
        return "docking", which + (", robot at target" if robot else "")
    if strict_s > LONG_TRIP_S:
        return (
            "time limit tight",
            "oracle best over 10 s" if strict_s > 10.0 else f"oracle best {LONG_TRIP_S}-10 s",
        )
    blocked = {k: v for k, v in w.items() if k in BLOCKING and k != "at target"}
    driver = {k: v for k, v in w.items() if k not in BLOCKING and k != "at target"}
    if sum(blocked.values()) > sum(driver.values()):
        return "avoidably blocked", max(blocked, key=blocked.get)
    return "driver stall or dither", max(driver, key=driver.get)


def cover_cause(log: dict, i: int, T: int, dt: float) -> str:
    g = {k: log[k][i, :T].astype(np.float64) for k in STEP}
    last = slice(max(T - int(round(3.0 / dt)), 0), T)
    if np.mean(g["mate_target"][last] < MATE_ON_TARGET_M) > 0.3:
        return "teammate on target"
    if np.mean(g["foe_target"][last] < MATE_ON_TARGET_M) > 0.3:
        return "opponent on target"
    if np.mean(g["defender_gap"][last] < CONTACT_M) > 0.3:
        return "defender on us"
    return "traffic"


def losses(F, log: dict, i: int, end: int, vmax: float, a0: float, dt: float):
    """Seconds lost per LOSS_BUCKETS and metres driven over the first `end` decisions; and the
    route seconds lost per WHY: moving off the route, a command under ASKED_SLOW of full speed
    (with the target or a robot within SEE_M, a structure within the stopping distance of full
    speed ahead, or none of these), or the robot still speeding up to a faster command."""
    g = {k: log[k][i, : end + 1].astype(np.float64) for k in STEP}
    x, y = g["x"], g["y"]
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return np.zeros(len(LOSS_BUCKETS)), 0.0, np.zeros(len(WHY))
    d = np.hypot(np.diff(x), np.diff(y))
    lost = dt - d / vmax
    m = len(d)
    which = np.full(m, LOSS_BUCKETS.index("open"))
    gap = np.nan_to_num(g["gap"][:m], nan=9.0)
    which[gap < NEAR_STRUCTURE_M] = LOSS_BUCKETS.index("near structures")
    which[in_trench(F, x[:m], y[:m], 0.0)] = LOSS_BUCKETS.index("trench")
    which[g["speed"][:m] < STALL_MPS] = LOSS_BUCKETS.index("stalled")
    foe, mate = g["foe_gap"][:m], g["mate_gap"][:m]
    nearer = mate <= foe
    which[foe < NEAR_ROBOT_M] = LOSS_BUCKETS.index("opponent 0.3-1 m away")
    which[(mate < NEAR_ROBOT_M) & nearer] = LOSS_BUCKETS.index("teammate 0.3-1 m away")
    which[foe < CLOSE_M] = LOSS_BUCKETS.index("opponent within 0.3 m")
    which[(mate < CLOSE_M) & nearer] = LOSS_BUCKETS.index("teammate within 0.3 m")
    which[np.nan_to_num(g["kind"][:m]) != NONE] = LOSS_BUCKETS.index("filter")
    which[g["dist"][:m] < DOCK_M] = LOSS_BUCKETS.index("docking")
    out = np.zeros(len(LOSS_BUCKETS))
    np.add.at(out, which, lost)
    gain = np.clip(g["path"][:m] - g["path"][1 : m + 1], 0.0, None)
    off = np.clip(d - gain, 0.0, None) / vmax
    cmd = np.minimum(g["cmd"][:m], 1.0)
    stop = vmax * 0.36 + 0.5 * vmax**2 / a0
    reason = np.full(m, WHY.index("asked slow: clear"))
    reason[g["room"][:m] < min(stop, ROOM_REACH_M)] = WHY.index("asked slow: structure ahead")
    reason[np.fmin(foe, mate) < SEE_M] = WHY.index("asked slow: robot near")
    reason[g["dist"][:m] < SEE_M] = WHY.index("asked slow: target near")
    reason[cmd >= ASKED_SLOW] = WHY.index("speeding up")
    why = np.zeros(len(WHY))
    why[WHY.index("off the route")] = off.sum()
    np.add.at(why, reason, lost)
    return out, float(d.sum()), why


def share(mask) -> float:
    return float(np.mean(mask)) if len(mask) else math.nan


def analyse(game_name: str, e, log, xy, world, F, ref, orc, arrive) -> dict:
    dt = world["dt"]
    limit_ticks = int(round(LIMIT_S / TICK))
    limit_steps = int(round(LIMIT_S / dt))
    out, tick = e["outcome"], e["tick"]
    reach = e["path0"][:, 0] < 1e8
    arrived = (out == Outcome.ARRIVED) & (tick <= limit_ticks)
    crashed = (out == Outcome.HIT_STRUCTURE) & (tick <= limit_ticks)
    late = (out == Outcome.ARRIVED) & (tick > limit_ticks)
    t = tick * TICK
    lenient = oracle_best(ref["best"], orc, strict=False)
    strict = oracle_best(ref["best"], orc, strict=True)
    lenient = np.where(np.isnan(lenient), ref["best"], lenient)
    strict = np.where(np.isnan(strict), lenient, strict)
    miss = np.flatnonzero(reach & ~arrived)
    trips = {}
    for i in miss:
        i = int(i)
        T = min(limit_steps, int(np.sum(np.isfinite(log["x"][i]))))
        f = features(F, log, i, limit_steps, dt, arrive)
        w = waste(F, log, i, T, float(e["max_speed"][i, 0]), dt)
        kind = "structure" if crashed[i] else "timeout"
        cls, why = classify(f, w, kind, float(strict[i]), float(lenient[i]),
                            cover_cause(log, i, T, dt))  # fmt: skip
        trips[i] = {"seed": int(e["seed"][i]), "class": cls, "detail": why,
                    "best": float(ref["best"][i]), "oracle_best": float(lenient[i]),
                    "oracle_best_strict": float(strict[i]),
                    "arrived_at": float(t[i]) if late[i] else None,
                    "defended": bool(world["defended"][i]), **f,
                    "waste": w}  # fmt: skip
    classes = Counter(r["class"] for r in trips.values())
    details = Counter(f"{r['class']}: {r['detail']}" for r in trips.values())
    n_reach = int(reach.sum())
    blocked = sum(1 for r in trips.values() if r["class"] == "truly blocked")
    squeezed = sum(1 for r in trips.values() if r["class"] == "blocked unless squeezing")
    achievable = n_reach - blocked
    by_class = {}
    for cls in classes:
        rows = [r for r in trips.values() if r["class"] == cls]
        names = sorted({k for r in rows for k in r["waste"]})
        by_class[cls] = {
            "n": len(rows),
            "of_reachable": len(rows) / n_reach,
            "late_by_20s": share([r["arrived_at"] is not None and r["arrived_at"] <= 20.0
                                  for r in rows]),
            "late_by_30s": share([r["arrived_at"] is not None for r in rows]),
            "best_median": float(np.median([r["best"] for r in rows])),
            "oracle_best_median": float(np.median([r["oracle_best_strict"] for r in rows])),
            "defended": share([r["defended"] for r in rows]),
            "waste_mean": {k: float(np.mean([r["waste"].get(k, 0.0) for r in rows]))
                           for k in names},
        }  # fmt: skip
    done = np.flatnonzero(reach & arrived)
    vmax = e["max_speed"][:, 0]
    lost = np.zeros((len(done), len(LOSS_BUCKETS)))
    why = np.zeros((len(done), len(WHY)))
    driven = np.zeros(len(done))
    for j, i in enumerate(done):
        end = int(round(tick[i] * TICK / dt))
        lost[j], driven[j], why[j] = losses(F, log, int(i), end, float(vmax[i]),
                                            float(e["plant"][i, 0, 2]), dt)  # fmt: skip
    td = t[done]
    best = ref["best"][done]
    overhead = best - ref["route_m"][done] / vmax[done]
    dock_m = np.minimum(DOCK_M, ref["route_m"][done] / 2)
    best_dock_lost = ref["best_dock"][done] - dock_m / vmax[done]
    detour = (driven - ref["route_m"][done]) / vmax[done]
    tb = np.where(np.isfinite(strict[done]), strict[done], lenient[done])
    tb = np.where(np.isfinite(tb), tb, best)
    plant = ref["plant_best"][done]
    floor = np.maximum(plant, plant + (tb - best))
    gap = td - best
    paths = (log["path"][i, : int(round(tick[i] * TICK / dt))] for i in done)
    back = np.array([np.nanmax(p - np.fmin.accumulate(p)) for p in paths])
    turned = back >= TURNED_BACK_M
    speed_open = open_speed(F, log, done, tick, vmax, dt, ref["route_m"], e["plant"][:, 0, 2])
    time_table = {
        "trips": len(done),
        "time_mean": float(td.mean()),
        "best_mean": float(best.mean()),
        "plant_best_mean": float(plant.mean()),
        "traffic_best_mean": float(tb.mean()),
        "gap_mean": float(gap.mean()),
        "ratio_median": float(np.median(td / np.maximum(best, 1e-3))),
        "ratio_plant_median": float(np.median(td / np.maximum(plant, 1e-3))),
        "ratio_floor_median": float(np.median(td / np.maximum(floor, 1e-3))),
        "lost_mean": {k: float(lost[:, j].mean()) for j, k in enumerate(LOSS_BUCKETS)},
        "why_mean": {k: float(why[:, j].mean()) for j, k in enumerate(WHY)},
        "best_overhead_mean": float(overhead.mean()),
        "best_dock_lost_mean": float(best_dock_lost.mean()),
        "detour_mean": float(detour.mean()),
        "detour_m_mean": float((driven - ref["route_m"][done]).mean()),
        "plant_minus_best_mean": float((plant - best).mean()),
        "traffic_minus_best_mean": float((tb - best).mean()),
        "recoverable_mean": float(np.maximum(td - floor, 0.0).mean()),
        "recoverable_share": float(np.maximum(td - floor, 0.0).sum() / max(gap.sum(), 1e-9)),
        "open_speed": speed_open,
        "turned_back_share": float(turned.mean()),
        "turned_back_gap_mean": float(gap[turned].mean()) if turned.any() else math.nan,
        "not_turned_gap_mean": float(gap[~turned].mean()),
        "turned_back_seconds_share": float(gap[turned].sum() / max(gap.sum(), 1e-9)),
        "by_length": by_length(td, best, plant, tb),
    }
    steps = np.minimum(np.round(tick * TICK / dt).astype(np.int64), limit_steps)
    occupied = lane_occupied(F, xy, ref["lanes"], steps)
    lane_trip = reach & (ref["lanes"] > 0)
    for i, row in trips.items():
        row["lane_occupied"] = float(occupied[i]) if lane_trip[i] else None
    split = {}
    for lo, hi in ((0.0, 1e-9), (1e-9, 0.2), (0.2, 0.5), (0.5, 1.01)):
        m = lane_trip & (occupied >= lo) & (occupied < hi)
        name = (
            "trench route, lane free"
            if hi < 1e-6
            else (
                f"trench route, lane occupied {100 * lo:.0f}-{min(100 * hi, 100):.0f}% of the trip"
            )
        )
        split[name] = {"trips": int(m.sum()), "arrived": share(arrived[m]),
                       "classes": dict(Counter(trips[int(i)]["class"]
                                               for i in np.flatnonzero(m & ~arrived)))}  # fmt: skip
    for name, mask in (("defended", world["defended"]), ("not defended", ~world["defended"]),
                       ("route through a trench", ref["via_lane"] > 0),
                       ("route not through a trench", ref["via_lane"] == 0)):  # fmt: skip
        m = mask & reach
        split[name] = {"trips": int(m.sum()), "arrived": share(arrived[m]),
                       "classes": dict(Counter(trips[int(i)]["class"]
                                               for i in np.flatnonzero(m & ~arrived)))}  # fmt: skip
    return {
        "game": game_name,
        "episodes": len(e),
        "split": split,
        "reachable": n_reach,
        "arrived": int(arrived[reach].sum()),
        "arrived_share": float(arrived[reach].mean()),
        "achievable": achievable,
        "achievable_strict": achievable - squeezed,
        "arrived_of_achievable_strict": float(arrived[reach].sum() / max(achievable - squeezed, 1)),
        "arrived_of_achievable": float(arrived[reach].sum() / max(achievable, 1)),
        "structure_crashes": int(crashed.sum()),
        "oracle_grid_failed": int((~np.isfinite(orc[reach, 0])).sum()),
        "oracle_strict_grid_failed": int((~np.isfinite(orc[reach, 2])).sum()),
        "classes": dict(classes.most_common()),
        "details": dict(details.most_common()),
        "by_class": by_class,
        "time": time_table,
        "trips": trips,
    }


def open_speed(F, log, done, tick, vmax, dt, route_m, a0) -> dict:
    """In open driving, away from target, robots, structures and the filter: speed and command
    over top speed, and the share of that time within 10% of top speed; on long routes the
    fastest moment of the trip against the best profile's."""
    fr, top, cmd, peak, best_peak = [], [], [], [], []
    for i in done:
        end = int(round(tick[i] * TICK / dt))
        g = {k: log[k][i, :end].astype(np.float64) for k in STEP}
        if route_m[i] >= LONG_ROUTE_M:
            peak.append(np.nanmax(g["speed"]) / vmax[i])
            best_peak.append(min(math.sqrt(a0[i] * route_m[i]), vmax[i]) / vmax[i])
        ok = ((g["dist"] > 1.0) & (np.fmin(g["foe_gap"], g["mate_gap"]) > 1.0)
              & (np.nan_to_num(g["gap"], nan=9) > 0.6) & (np.nan_to_num(g["kind"]) == NONE)
              & ~in_trench(F, g["x"], g["y"], NEAR_LANE_M))  # fmt: skip
        if ok.sum() < 3:
            continue
        r = g["speed"][ok] / vmax[i]
        fr.append(r.mean())
        top.append((r > 0.9).mean())
        cmd.append(np.minimum(g["cmd"][ok], 1.0).mean())
    return {"trips": len(fr), "speed_over_top_mean": float(np.mean(fr)),
            "share_above_90pct": float(np.mean(top)), "cmd_mean": float(np.mean(cmd)),
            "peak_long_median": float(np.median(peak)),
            "best_peak_long_median": float(np.median(best_peak))}  # fmt: skip


def by_length(td, best, plant, tb) -> list[dict]:
    rows = []
    for lo, hi in ((0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 99.0)):
        m = (best >= lo) & (best < hi)
        if m.sum() < 10:
            continue
        rows.append({"best_s": [lo, hi], "trips": int(m.sum()),
                     "ratio_median": float(np.median(td[m] / best[m])),
                     "ratio_plant_median": float(np.median(td[m] / plant[m])),
                     "ratio_traffic_median": float(np.median(td[m] / tb[m])),
                     "lost_s_mean": float((td[m] - best[m]).mean())})  # fmt: skip
    return rows


def report(r: dict) -> str:
    n = r["reachable"]
    lines = [f"## {r['game']}: {r['episodes']} trips, {n} reachable, version 5 + light filter",
             "",
             f"arrived {r['arrived']} ({100 * r['arrived_share']:.2f}% of reachable); achievable "
             f"(oracle best within {LIMIT_S:.0f} s) {r['achievable']}, arrived "
             f"{100 * r['arrived_of_achievable']:.2f}% of achievable; by the strict oracle "
             f"{r['achievable_strict']}, arrived {100 * r['arrived_of_achievable_strict']:.2f}%; "
             f"structure crashes {r['structure_crashes']}; oracle grid unusable on "
             f"{r['oracle_grid_failed']} (strict {r['oracle_strict_grid_failed']})",
             "", "| class | trips | % of reachable | arrive by 20 s | by 30 s | best s (median) "
             "| oracle best s (median) | defended |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for cls, s in sorted(r["by_class"].items(), key=lambda kv: -kv[1]["n"]):
        lines.append(f"| {cls} | {s['n']} | {100 * s['of_reachable']:.2f} | "
                     f"{100 * s['late_by_20s']:.0f}% | {100 * s['late_by_30s']:.0f}% | "
                     f"{s['best_median']:.2f} | {s['oracle_best_median']:.2f} | "
                     f"{100 * s['defended']:.0f}% |")  # fmt: skip
    lines += ["", "| class: detail | trips | % of reachable |", "|---|---|---|"]
    for k, v in r["details"].items():
        lines.append(f"| {k} | {v} | {100 * v / n:.2f} |")
    names = sorted({k for s in r["by_class"].values() for k in s["waste_mean"]})
    lines += ["", "Seconds of the 15 not spent gaining route at top speed, by what was going on "
              "(mean per trip of the class):", "",
              "| class | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]  # fmt: skip
    for cls, s in sorted(r["by_class"].items(), key=lambda kv: -kv[1]["n"]):
        lines.append(f"| {cls} | " + " | ".join(f"{s['waste_mean'].get(k, 0.0):.1f}"
                                               for k in names) + " |")  # fmt: skip
    lines += ["", "| trips | n | arrived % | misses by class (% of these trips) |",
              "|---|---|---|---|"]  # fmt: skip
    for name, v in r["split"].items():
        if not v["trips"]:
            continue
        misses = ", ".join(f"{k} {100 * c / v['trips']:.2f}" for k, c in
                           sorted(v["classes"].items(), key=lambda kv: -kv[1]))  # fmt: skip
        lines.append(f"| {name} | {v['trips']} | {100 * v['arrived']:.2f} | {misses} |")
    tt = r["time"]
    lines += ["", f"Arrived trips ({tt['trips']}): mean {tt['time_mean']:.2f} s against best "
              f"{tt['best_mean']:.2f} s (plant-limited {tt['plant_best_mean']:.2f}, with traffic "
              f"{tt['traffic_best_mean']:.2f}); median ratio {tt['ratio_median']:.2f}, against the "
              f"plant-limited best {tt['ratio_plant_median']:.2f}, against plant and traffic "
              f"{tt['ratio_floor_median']:.2f}", "",
              "| where the gap goes | s per trip |", "|---|---|"]  # fmt: skip
    for k, v in tt["lost_mean"].items():
        lines.append(f"| lost: {k} | {v:.2f} |")
    lines += [f"| extra distance at top speed ({tt['detour_m_mean']:.2f} m) | "
              f"{tt['detour_mean']:.2f} |",
              f"| less the best's own accel and corners | {-tt['best_overhead_mean']:.2f} |",
              f"| = gap to best | {tt['gap_mean']:.2f} |",
              f"| of which plant limits (droop, grip, delay, lag) | "
              f"{tt['plant_minus_best_mean']:.2f} |",
              f"| of which traffic (oracle) | {tt['traffic_minus_best_mean']:.2f} |",
              f"| recoverable (above plant and traffic) | {tt['recoverable_mean']:.2f} "
              f"({100 * tt['recoverable_share']:.0f}% of the gap) |",
              f"| best's own docking time lost | {tt['best_dock_lost_mean']:.2f} |", "",
              "| route seconds lost, by why (all decisions) | s per trip |", "|---|---|",
              *(f"| {k} | {v:.2f} |" for k, v in tt["why_mean"].items()), "",
              f"Open driving: speed {100 * tt['open_speed']['speed_over_top_mean']:.0f}% of top on "
              f"average, {100 * tt['open_speed']['share_above_90pct']:.0f}% of the time above 90%, "
              f"command {100 * tt['open_speed']['cmd_mean']:.0f}% of full; on routes of "
              f"{LONG_ROUTE_M:.0f} m or more the fastest moment is "
              f"{100 * tt['open_speed']['peak_long_median']:.0f}% of top (median), the best "
              f"profile's {100 * tt['open_speed']['best_peak_long_median']:.0f}%",
              "", f"Turned back {TURNED_BACK_M:.0f} m or more along the route on "
              f"{100 * tt['turned_back_share']:.1f}% of arrived trips, gap to best "
              f"{tt['turned_back_gap_mean']:.2f} s against {tt['not_turned_gap_mean']:.2f} s; "
              f"{100 * tt['turned_back_seconds_share']:.0f}% of all lost seconds",
              "", "| best s | trips | ratio | ratio to plant best | ratio to traffic best | "
              "lost s |", "|---|---|---|---|---|---|"]  # fmt: skip
    for b in tt["by_length"]:
        lines.append(f"| {b['best_s'][0]}-{b['best_s'][1]} | {b['trips']} | "
                     f"{b['ratio_median']:.2f} | {b['ratio_plant_median']:.2f} | "
                     f"{b['ratio_traffic_median']:.2f} | {b['lost_s_mean']:.2f} |")  # fmt: skip
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--game", default="2026")
    p.add_argument("--driver", default="v5+shield")
    p.add_argument("--episodes", type=int, default=6000)
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    seeds = seeds_for(SPLIT, HUMAN_MATCH, args.first_seed + args.episodes)[args.first_seed :]
    started = time.perf_counter()
    e, log, xy, world, F = play(args.driver, args.game, seeds, args.threads)
    print(f"played {len(e)} trips in {time.perf_counter() - started:.0f} s", flush=True)
    ref = references(F, e, world)
    print(f"references at {time.perf_counter() - started:.0f} s", flush=True)
    orc = oracle(F, e, xy, world["half"], world["dt"], args.workers, LIMIT_S + EXTRA_S)
    print(f"oracle at {time.perf_counter() - started:.0f} s", flush=True)
    cfg = eval_config(args.game)
    arrive = {"pos": cfg.arrive_pos, "yaw": cfg.arrive_yaw, "speed": cfg.arrive_speed,
              "omega": cfg.arrive_omega}  # fmt: skip
    r = analyse(args.game, e, log, xy, world, F, ref, orc, arrive)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.game}_{args.driver}_{args.first_seed}_{args.episodes}"
    (args.out / f"{tag}.json").write_text(json.dumps(r, indent=1) + "\n")
    (args.out / f"{tag}.md").write_text(report(r) + "\n")
    miss = np.array(sorted(r["trips"]), np.int64)
    np.savez_compressed(args.out / f"{tag}_misses.npz", index=miss, e=e[miss], xy=xy[miss],
                        half=world["half"][miss], team=world["team"][miss],
                        **{f"log_{k}": v[miss] for k, v in log.items()},
                        **{f"ref_{k}": v[miss] for k, v in ref.items()}, orc=orc[miss])  # fmt: skip
    print(report(r))
    print(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
