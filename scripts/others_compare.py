"""The drivers of `pwrdrive/others` on all six robots, whole matches in MuJoCo and in the fast
simulator from the same seeds, and the two side by side. No window.

    uv run python -m scripts.others_compare mujoco 0 1 2 --strength 0.5 --out DIR
    uv run python -m scripts.others_compare sim2d 0 1 2 --strength 0.5 --out DIR
    uv run python -m scripts.others_compare table DIR              # every strength found there

Everything is counted from the same `simref` frames, by the same code. taken: balls taken in.
shots: launched from the own zone; hit: % of them that dropped into the hub. passes: launched from
elsewhere; landed: % that came down in the own zone. moving: % of TELEOP over 0.1 m/s. stuck: s told
to drive at over 0.5 m/s and under 0.15 m/s for more than a second. touches: of two robots, by the
speed they closed at in m/s. pinned: the longest touch with an opponent, s.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from pwrdrive.app.cli import _controls_from_sources
from pwrdrive.config import load_config
from pwrdrive.config.models import ControlSource, OthersConfig
from pwrdrive.core.model import load_field
from pwrdrive.core.sim import Sim
from pwrdrive.fsd.rig import CONFIG
from pwrdrive.others.crew import Crew
from pwrdrive.others.mind import ROLES
from pwrdrive.sim2d import match_game as mg
from pwrdrive.sim2d.match import MatchSim
from pwrdrive.simref.api import BUMP, FIELD, FLYING, HELD, IN_HUB, ROBOT, STRUCTURE
from pwrdrive.simref.mujoco_sim import MujocoSim

DT = 0.02
WHOLE = 163.0  # s, until the last ball that can count has dropped
AUTO, TELEOP = 1, 2
SPEEDS = (0.5, 1.5, 2.5)
NEAR = 1.6  # m between the centres of two robots that touch, at most
KEYS = ("points", "taken", "shots", "hit", "passes", "landed", "clogs", "moving", "stuck",
        "pinned", "speed", "held", "wall", "bump", "damage", "t<0.5", "t0.5-1.5", "t1.5-2.5",
        "t>2.5", "touches")  # fmt: skip


def six(strength: float):
    """configs/fsd.toml with one of these drivers on every robot, all of them ordinary robots."""
    c = load_config(CONFIG)
    first = c.robots[0].model_copy(update={"control": ControlSource.SCRIPTED})
    none = {"robot": ()}
    return c.model_copy(
        update=dict(
            others=OthersConfig(strength=strength), robots=(first, *c.robots[1:]),
            our_intake=c.our_intake.model_copy(update=none),
            our_shooter=c.our_shooter.model_copy(update=none),
        )
    )  # fmt: skip


class Match:
    """Counts one match, a tick at a time."""

    def __init__(self, config, seed: int, role, skill):
        self.seed, self.strength = seed, config.others.strength
        self.red = np.array([r.alliance == "red" for r in config.robots])
        field, n = load_field(config.field_file), config.num_robots
        red, blue = field.alliance_zone("red")[0], field.alliance_zone("blue")[2]
        self.zone, self.n = np.where(self.red, red, blue), n
        self.role, self.skill = [ROLES[r] for r in role], [round(float(s), 3) for s in skill]
        f = lambda: np.zeros(n)  # noqa: E731
        self.c = {k: f() for k in ("points", "taken", "shots", "hits", "passes", "landed", "clogs",
                                   "moving", "stuck", "speed", "held", "wall", "bump")}  # fmt: skip
        self.slow, self.teleop, self.last, self.began = f(), 0, {}, {}
        self.pinned, self.kinds = f(), np.zeros((n, 4))
        self.kind = self.owner = None
        self.flight, self.fuel = {}, np.zeros(2)

    def mine(self, i, x):
        return x > self.zone[i] if self.red[i] else x < self.zone[i]

    def step(self, t, was_pose, was_vel, f) -> None:
        c, kind, owner = self.c, f["kind"], f["owner"]
        arrived = {0: [], 1: []}
        if self.kind is not None:
            for b in np.flatnonzero(kind != self.kind):
                a, z = self.kind[b], kind[b]
                if z == HELD:
                    c["taken"][owner[b]] += 1
                elif a == HELD and z == FLYING:
                    i = self.owner[b]
                    out = -1 if self.red[i] else 1
                    home = (was_pose[i, 0] - self.zone[i]) * out < 0.46
                    c["shots" if home else "passes"][i] += 1
                    self.flight[b] = i, home
                elif a == HELD and z == FIELD:
                    c["clogs"][self.owner[b]] += 1
                elif a == FLYING and b in self.flight:
                    i, home = self.flight.pop(b)
                    if z == IN_HUB:
                        c["hits"][i] += home
                        arrived[int(not self.red[i])].append((not home, i))
                    elif not home:
                        c["landed"][i] += self.mine(i, f["ball_x"][b])
        for side in (0, 1):
            for _, i in sorted(arrived[side])[: int(f["fuel"][side] - self.fuel[side])]:
                c["points"][i] += 1
        self.kind, self.owner, self.fuel = kind.copy(), owner.copy(), f["fuel"].copy()
        self.meet(t, was_pose, was_vel, f["touch"])
        speed = np.hypot(f["vel"][:, 0], f["vel"][:, 1])
        if f["state"] in (AUTO, TELEOP):
            asked = np.hypot(f["sent"][:, 0], f["sent"][:, 1])
            self.slow = np.where((asked > 0.5) & (speed < 0.15), self.slow + 1, 0)
            c["stuck"] += np.where(self.slow == 50, 1.0, np.where(self.slow > 50, DT, 0.0))
        if f["state"] == TELEOP:
            self.teleop += 1
            c["moving"] += speed > 0.1
            c["speed"] += speed
            c["held"] += np.bincount(owner[kind == HELD], minlength=self.n)
            c["wall"] += (f["touch"] & STRUCTURE) > 0
            c["bump"] += (f["touch"] & BUMP) > 0
        self.score, self.damage = f["fuel"].copy(), f["damage"].copy()

    def meet(self, t, pose, vel, touch) -> None:
        on = np.flatnonzero(touch & ROBOT)
        for k, i in enumerate(on):
            for j in on[k + 1 :]:
                way = pose[j, :2] - pose[i, :2]
                far = float(np.hypot(*way))
                if far > NEAR:
                    continue
                if t - self.last.get((i, j), -99) > 15:
                    close = max(float((vel[i, :2] - vel[j, :2]) @ way) / max(far, 1e-6), 0.0)
                    self.kinds[[i, j], np.searchsorted(SPEEDS, close)] += 1
                    self.began[i, j] = t
                self.last[i, j] = t
                if self.red[i] != self.red[j]:
                    lasted = (t - self.began[i, j]) * DT
                    self.pinned[[i, j]] = np.maximum(self.pinned[[i, j]], lasted)

    def result(self, sim: str, wall: float) -> dict:
        c, share = self.c, 100.0 / max(self.teleop, 1)
        rows = []
        for i in range(self.n):
            whole = ("points", "taken", "shots", "passes", "clogs", "stuck")
            v = {k: float(c[k][i]) for k in whole}
            v["hit"] = 100.0 * c["hits"][i] / c["shots"][i] if c["shots"][i] else None
            v["landed"] = 100.0 * c["landed"][i] / c["passes"][i] if c["passes"][i] else None
            v |= {k: float(c[k][i]) * share for k in ("moving", "wall", "bump")}
            v |= {k: float(c[k][i]) * share / 100.0 for k in ("speed", "held")}
            v |= dict(pinned=float(self.pinned[i]), damage=float(self.damage[i]))
            v |= dict(zip(KEYS[15:19], self.kinds[i].tolist(), strict=True))
            v["touches"] = float(self.kinds[i].sum())
            v = {k: x if x is None else round(x, 3) for k, x in v.items()}
            rows.append(dict(role=self.role[i], skill=self.skill[i], red=bool(self.red[i]), **v))
        return dict(sim=sim, seed=self.seed, strength=self.strength, score=self.score.tolist(),
                    robots=rows, wall=round(wall, 1))  # fmt: skip


def mujoco(seed: int, strength: float, seconds: float, keep: bool):
    config = six(strength)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = Sim(config)
        state = sim.reset(seed)
    crew = Crew(config, seed)
    sources = [crew.source(i) for i in range(config.num_robots)]
    seen = MujocoSim()
    seen.sim, seen.stand_z = sim, config.robot_params.robot_height / 2.0
    seen._touchable()
    match = Match(config, seed, crew.mind.role[0], crew.mind.skill[0])
    kept, began = [], time.time()
    sim.start_match()
    for t in range(round(seconds / DT)):
        was = state
        state = sim.step(_controls_from_sources(sources, state, config.num_robots, sources))
        f = seen._frame(state)
        match.step(t, was.robot_pose, was.robot_vel[:, [0, 1, 5]], dict(
            kind=f.ball_state, owner=f.ball_owner, ball_x=f.ball_pos[:, 0], touch=f.touch,
            vel=f.vel, sent=f.sent, state=f.match_state, damage=f.damage,
            fuel=np.asarray(f.auto_fuel + f.teleop_fuel, float),
        ))  # fmt: skip
        if keep and t % 2 == 0:
            kept.append(shot(f.pose, f.ball_pos, f.ball_state, f.held, match.score, f.elapsed,
                             crew.mind, 0))  # fmt: skip
    return [(match.result("mujoco", time.time() - began), kept)]


def shot(pose, ball, kind, held, score, elapsed, q, w) -> tuple:
    return (pose.astype(np.float32), ball.astype(np.float16), kind.astype(np.uint8),
            np.array(held, np.uint8), np.array(score, np.int16), np.float32(elapsed),
            q.mode[w].astype(np.uint8), q.goal[w].astype(np.float32))  # fmt: skip


def sim2d(seeds, strength: float, seconds: float, keep: bool):
    config = six(strength)
    sim = MatchSim(config, len(seeds))
    S, B, F, G = sim.state, sim.bots, sim.balls, sim.game
    sim.reset([r.start_pose for r in config.robots], np.array(seeds, np.uint64))
    sim.start()
    q = sim.others.mind
    matches = [Match(config, s, q.role[w], q.skill[w]) for w, s in enumerate(seeds)]
    kept, began = [[] for _ in seeds], time.time()
    for t in range(round(seconds / DT)):
        pose, vel = S.pose.copy(), S.vel.copy()
        sim.scripted()
        sim.step()
        for w, match in enumerate(matches):
            fuel = (G.fuel_auto[w] + G.fuel_teleop[w]).astype(float)
            match.step(t, pose[w], vel[w], dict(
                kind=F.state[w], owner=F.owner[w], ball_x=F.pos[w, :, 0], touch=B.touch[w],
                vel=S.vel[w], sent=S.eff[w], state=mg.state_of(G, w), damage=G.damage[w], fuel=fuel,
            ))  # fmt: skip
            if keep and t % 2 == 0:
                kept[w].append(shot(S.pose[w], F.pos[w], F.state[w], G.path_n[w], fuel,
                                    max(G.clock[w], 0) * mg.TICK, q, w))  # fmt: skip
    wall = (time.time() - began) / len(seeds)
    return [(m.result("sim2d", wall), k) for m, k in zip(matches, kept, strict=True)]


def table(folder: Path) -> None:
    runs = {}
    for file in sorted(folder.rglob("*.json")):
        r = json.loads(file.read_text())
        runs[r["strength"], r["sim"], r["seed"]] = r
    rng = np.random.default_rng(0)
    for strength in sorted({k[0] for k in runs}):
        seeds = sorted(s for x, sim, s in runs if x == strength and sim == "mujoco"
                       and (x, "sim2d", s) in runs)  # fmt: skip
        pair = [[runs[strength, sim, s] for s in seeds] for sim in ("mujoco", "sim2d")]
        print(f"\n## strength {strength}, {len(seeds)} matches in each\n")
        print("Seen: the smallest true difference this many matches show 8 times in 10.\n")
        print("| who | | MuJoCo | 2D | difference | 95% of it | seen |")
        print("|---|---|--:|--:|--:|--:|--:|")
        scores = [np.array([np.sum(r["score"]) / 2.0 for r in p]) for p in pair]
        line("alliance", "points", *scores, rng)
        for role in ("all", *ROLES):
            for k in KEYS:
                both = []
                for p in pair:
                    both.append(np.array([mean(r, role, k) for r in p]))
                line(role, k, *both, rng)


def mean(run, role, key) -> float:
    v = [r[key] for r in run["robots"] if role in ("all", r["role"]) and r[key] is not None]
    return float(np.mean(v)) if v else np.nan


def line(who, key, a, b, rng) -> None:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return
    d = b - a
    se = d.std(ddof=1) / np.sqrt(len(d))
    low, high = np.percentile(rng.choice(d, (4000, len(d))).mean(1), (2.5, 97.5))
    real = " *" if low > 0.0 or high < 0.0 else ""
    print(f"| {who} | {key} | {a.mean():.2f} | {b.mean():.2f} | {d.mean():+.2f}{real} | "
          f"{low:+.2f} to {high:+.2f} | {2.8 * se:.2f} |")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("mujoco", "sim2d", "table"))
    p.add_argument("args", nargs="+")
    p.add_argument("--strength", type=float, default=0.5)
    p.add_argument("--seconds", type=float, default=WHOLE)
    p.add_argument("--out", type=Path)
    p.add_argument("--keep", action="store_true", help="states for a film, every other tick")
    a = p.parse_args()
    if a.what == "table":
        return table(Path(a.args[0]))
    if not 0.0 < a.strength <= 1.0:
        p.error("--strength must be above 0, where these drivers play, and at most 1")
    seeds = [int(s) for s in a.args]
    done = (
        sim2d(seeds, a.strength, a.seconds, a.keep)
        if a.what == "sim2d"
        else (r for s in seeds for r in mujoco(s, a.strength, a.seconds, a.keep))
    )
    for out, log in done:
        name = f"{a.what}_{a.strength:g}_{out['seed']:03d}"
        print(name, out["score"], f"{out['wall']} s", flush=True)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"{name}.json").write_text(json.dumps(out))
            if a.keep:
                keys = ("pose", "ball", "kind", "held", "score", "elapsed", "mode", "goal")
                rows = {k: np.array(v) for k, v in zip(keys, zip(*log, strict=True), strict=True)}
                rows["role"] = [r["role"] for r in out["robots"]]
                np.savez_compressed(a.out / f"{name}.npz", **rows)


if __name__ == "__main__":
    main()
