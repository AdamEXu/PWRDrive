"""Whether a policy in MuJoCo is told what it would be told in 2D, and nothing of hidden fuel.

    uv run python -m scripts.strategist_mujoco_inputs scene --me 1
    uv run python -m scripts.strategist_mujoco_inputs hidden --driver D --policy P --seed 970901

`scene`: the same balls, places and sensor errors in both; our robot is driven past the same points
(through fuel, over a bump, against a robot and a wall) and every input is compared as it goes.
`hidden`: in a match, balls that no camera can see are moved, along with all else that no robot is
told, and the inputs of the policy and of the hand-written strategy have to stay the same bits,
as well as what the policy chooses and what the robot is then commanded.
"""

from __future__ import annotations

import argparse
import copy
import math

import numpy as np

from pwrdrive.sim2d import match_physics as mp
from pwrdrive.simref.drivers import as_state
from pwrdrive.strategist import kernel as sk
from pwrdrive.strategist.interface import Interface
from pwrdrive.strategist.mujoco_match import MujocoInterface, command_part
from pwrdrive.strategist.net import Player, load
from pwrdrive.strategist.setup import SETUPS, Dealer
from pwrdrive.strategist.watch import MAPS, NUMBERS, OTHER, OTHERS, Watch
from scripts.strategist_experiment import in_2d
from scripts.strategist_mujoco import in_mujoco

NAMES = [*NUMBERS, *(f"{k}{j}" for j in range(OTHERS) for k in OTHER)]
# x, y in the alliance's own frame, speed, intake: fuel, the bump, a push at a robot, a wall.
TOUR = ((5.6, 6.3, 1.5, 0), (7.6, 6.3, 1.8, 1), (7.9, 3.0, 1.8, 1), (7.0, 1.2, 1.8, 1),
        (6.3, 2.5, 1.5, 0), (2.8, 2.5, 1.8, 0), (1.2, 4.2, 1.5, 0), (0.2, 4.6, 1.0, 0),
        (2.2, 6.0, 1.8, 1), (2.2, 7.9, 1.0, 1))  # fmt: skip

LEG = 200  # ticks
POINTS = [(0.0, 0.0, 0.0)] + [
    (r * math.cos(t), r * math.sin(t), h)
    for r in (0.04, 0.075, 0.125) for t in np.linspace(0.0, math.tau, 12, False) for h in (0.0, r)
]  # fmt: skip


def begin(ready, base, me: int, seed: int, driver=None, errors=0):
    kit, poses = ready(me)
    sim = kit.sim
    play = base(sim, np.arange(6) == me, driver, told=driver is not None, sensing="real",
                seed=seed + errors,
                scripted=None if driver else np.zeros(6, bool))  # fmt: skip
    dealer = Dealer(SETUPS["real"], play)
    dealer.before(0, seed, int(sim.game.alliance[0, me]))
    sim.reset(poses, np.array([seed], np.uint64))
    return kit, play, dealer


def same_balls(a, b) -> None:
    """The balls of the 2D match `a` at rest where MuJoCo's of `b` lie."""
    F, H = a.balls, b.balls
    both = (F.state[0] == mp.FIELD) & (H.state[0] == mp.FIELD)
    assert both.sum() == (F.state[0] == mp.FIELD).sum(), "other balls lie on the field"
    F.pos[0, both], F.vel[0, both] = H.pos[0, both], 0.0


def scene(me: int, seed: int) -> None:
    runs = {}
    kits = [("2D", *begin(in_2d.__wrapped__, Interface, me, seed)),
            ("again", *begin(in_2d.__wrapped__, Interface, me, seed, errors=1)),
            ("MuJoCo", *begin(in_mujoco, MujocoInterface, me, seed))]  # fmt: skip
    for k in (0, 1):
        same_balls(kits[k][1].sim, kits[2][1].sim)
    who = np.arange(6)[None] == me
    for name, kit, play, dealer in kits:
        sim = kit.sim
        S, B, G, C, A = sim.state, sim.bots, sim.game, sim.command, play.brain
        sim.start()
        play.reset()
        dealer.after(0)
        A.drives[:], A.fuels[:] = False, False
        watch = Watch(play)
        watch.start()
        at, rows = 0, []
        for tick in range(1150 + LEG * len(TOUR)):
            C.chassis[0, me], C.shoot[0, me], C.aim[0, me] = 0.0, False, np.nan
            C.intake[0, me], C.arm[0, me] = False, 1
            if tick >= 1150:
                at = min((tick - 1150) // LEG, len(TOUR) - 1)
                x, y, v, takes = TOUR[at]
                d = np.array(play.turned(me, x, y)) - S.pose[0, me, :2]
                far, face = np.hypot(*d), 0.3 + 0.6 * at - S.pose[0, me, 2]
                C.chassis[0, me, :2] = d / max(far, 1e-6) * min(v, 3.0 * far)
                C.chassis[0, me, 2] = np.clip(3.0 * math.remainder(face, math.tau), -2.0, 2.0)
                C.intake[0, me], C.arm[0, me] = bool(takes), 0 if takes else 1
                C.shoot[0, me] = at in (3, 8)
            play.play(1)
            if (tick + 1) % sk.DECISION == 0:
                play.sense()
                play.look()
                watch.step()
                if tick > 1150:
                    maps, flat, _ = watch.observe(who)
                    X = play.tracks
                    v = play.V[0, G.alliance[0, me]]
                    rows.append(dict(
                        maps=maps[0].copy(), flat=flat[0].copy(), pose=S.pose[0, me].copy(),
                        vel=S.vel[0, me].copy(), wheels=np.abs(np.cos(S.az[0, me])),
                        volts=S.vbus[0, me], height=B.pos[0, me, 2] - sim.body.rest,
                        quat=B.quat[0, me].copy(), load=play.heat.load[0, me],
                        heat=play.heat.amount[0, me].copy(), push=X.push[0, me].copy(),
                        touch=(X.touch[0, me] < 0.3).any(), really=(v["touch"][me, :6] < 0.3).any(),
                        felt=A.felt[0, me], error=v["e_err"][me, :3].copy(), held=G.path_n[0, me],
                        at=at, sent=S.eff[0, me].copy(),
                    ))  # fmt: skip
        runs[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    for other, b in (("MuJoCo", runs["MuJoCo"]), ("2D with other sensor errors", runs["again"])):
        print(f"\n2D beside {other}")
        compare(me, seed, runs["2D"], b)


def compare(me: int, seed: int, a: dict, b: dict) -> None:
    print(f"place {me}, seed {seed}, {len(a['at'])} decisions")
    size = lambda x: f"{np.abs(x).mean():.3f} (95% {np.quantile(np.abs(x), 0.95):.3f})"  # noqa: E731
    for k in ("pose", "vel", "wheels", "volts", "height", "quat", "error", "push", "load", "sent"):
        print(f"  {k:7s} apart by {size(a[k] - b[k])}, itself {size(a[k])}")
    for k in ("touch", "really", "felt", "held"):
        print(f"  {k:7s} {a[k].astype(float).mean():.3f} in 2D, {b[k].astype(float).mean():.3f}")
    for q in range(0, len(a["at"]), 25):
        f = lambda r, q=q: (*np.round(r["pose"][q], 2), round(float(r["volts"][q]), 1),  # noqa: E731
                       round(float(r["heat"][q].sum()), 1))  # fmt: skip
        print(f"    {0.08 * q:5.1f} s, leg {a['at'][q]}: x, y, yaw, V, balls on the map",
              *map(float, f(a)), "|", *map(float, f(b)))  # fmt: skip
    first = slice(0, 40)
    for part, s in (("first 3 s", first), ("whole tour", slice(None))):
        x, y = a["heat"][s], b["heat"][s]
        print(f"  heat map, {part}: sums {x.sum((1, 2)).mean():.1f} and {y.sum((1, 2)).mean():.1f}"
              f" balls, alike {np.corrcoef(x.ravel(), y.ravel())[0, 1]:.3f}")  # fmt: skip
        for q, m in enumerate(MAPS):
            x, y = a["maps"][s][..., q], b["maps"][s][..., q]
            r = np.corrcoef(x.ravel(), y.ravel())[0, 1] if x.std() and y.std() else np.nan
            print(f"    map {m:10s} mean {x.mean():+.4f} {y.mean():+.4f} alike {r:.3f}")
    gap = np.abs(a["flat"] - b["flat"]).mean(0)
    for q in np.argsort(-gap)[:14]:
        print(f"    number {NAMES[q]:10s} apart by {gap[q]:.3f}, {a['flat'][:, q].mean():+.3f}"
              f" {b['flat'][:, q].mean():+.3f}")  # fmt: skip


def arrays(play, watch):
    return [x for part in (play.brain, play.heat, play.tracks, play.sight, play.stats,
                           watch.memory, play.sim.state, play.sim.bots, play.sim.balls,
                           play.sim.game, (play.V, play.cells, play.fuels))
            for x in part if isinstance(x, np.ndarray)]  # fmt: skip


def commanded(play) -> list[np.ndarray]:
    """What `acts` changes besides `arrays`."""
    return [*(x for part in play.others[1:] for x in part if isinstance(x, np.ndarray)),
            *(x for x in play.sim.command if isinstance(x, np.ndarray)), play.obs,
            play.act]  # fmt: skip


def acts(play, player, me: int, maps, flat, rng) -> list[np.ndarray]:
    """The policy's choice for these inputs, the goal it becomes and the robot's next command."""
    who = np.arange(6)[None] == me
    c, f, k = (int(v[0]) for v in player(maps, flat, copy.deepcopy(rng)))
    play.choose(who, c, f, sk.CAPS[k])
    play.drive()
    s, A, C = play.sim, play.brain, play.sim.command
    command_part(s.state, s.bots, s.game, C, play.scripted, play.others, play.V, play.F, play.R,
                 play.heat, play.tracks, A, play.stats)  # fmt: skip
    return [np.array((c, f, k)), A.goal[0, me].copy(), A.face[0, me].copy(), A.held[0, me].copy(),
            C.chassis[0, me].copy(), C.aim[0, me].copy(), C.intake[0, me].copy(),
            C.shoot[0, me].copy(), C.arm[0, me].copy()]  # fmt: skip


def blocked(cams, pose, balls, boxes):
    """(balls,): no camera has a free line to any of the `POINTS` in and round the ball. By
    itself, in plain geometry: nothing of `fuel_map` but where the cameras are."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    out = np.ones(len(balls), bool)
    for cam in cams:
        o = np.array([pose[0] + c * cam[0] - s * cam[1], pose[1] + s * cam[0] + c * cam[1], cam[2]])
        p = balls[None] + np.array(POINTS)[:, None]
        way = np.where(np.abs(p - o) < 1e-9, 1e-9, p - o)
        free = np.ones(p.shape[:2], bool)
        for x, y, hx, hy, low, top in boxes:
            lo, hi = np.array([x - hx, y - hy, low]), np.array([x + hx, y + hy, top])
            a, b = (lo - o) / way, (hi - o) / way
            enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            free &= ~((enter < np.minimum(leave, 1.0)) & (leave > 0.0))
        out &= ~free.any(0)
    return out


def other_start(play) -> Watch:
    """A watch that starts this match as if its balls had been laid out in another way."""
    F = play.sim.balls
    was = F.pos.copy(), F.state.copy()
    lying = np.flatnonzero(F.state[0] == mp.FIELD)
    F.state[0, lying[::2]] = mp.WAITING
    F.pos[0, lying, :2] += np.random.default_rng(1).uniform(-0.5, 0.5, (len(lying), 2))
    other = Watch(play)
    other.start()
    F.pos[:], F.state[:] = was
    return other


def told(play, watch, state, me: int) -> list[np.ndarray]:
    """All that a policy, and the hand-written strategy, is told now."""
    known = play.informed(state, me, watch.recall(me))
    return [*watch.observe(np.arange(play.sim.robots)[None] == me), known.fuel_pos,
            known.fuel_state, known.robot_pose, known.robot_hopper, known.robot_vel]  # fmt: skip


def hidden(driver: str, policy: str, seed: int) -> None:
    me, who = seed % 6, np.arange(6)[None] == seed % 6
    kit, play, dealer = begin(in_mujoco, MujocoInterface, me, seed, driver)
    sim, rng = kit.sim, np.random.default_rng(seed)
    G, F, H = sim.game, sim.balls, play.heat
    sim.start()
    play.reset()
    dealer.after(0)
    A, watch = play.brain, Watch(play)
    watch.start()
    other = other_start(play)
    A.drives[:], A.fuels[:] = False, False
    player = Player(load(policy), watch.static)
    boxes = H.static
    cams = H.cams[:, :3]
    moved, looks, wrong, seen_moved = [], 0, 0, 0
    acted, seen_acted, off_true, off_felt = 0, 0, [], []
    for step in range(700):
        if step == 288:
            play.engage(me)
            state = as_state(kit._frame(), int(G.tick[0]), G.left[0].copy())
            pairs = zip(told(play, watch, state, me), told(play, other, state, me), strict=True)
            first = [k for k, (x, y) in enumerate(pairs) if x.tobytes() != y.tobytes()]
        if step >= 288 and A.due[0, me]:
            maps, flat, _ = watch.observe(who)
            c, f, k = (int(v[0]) for v in player(maps, flat, rng))
            play.choose(who, c, f, sk.CAPS[k])
        before = sim.state.pose[0, me].copy()
        play.drive()
        play.play(sk.DECISION)
        play.sense()
        if step < 288:
            play.look()
            other.step()
            watch.step()
            continue
        if step > 288 and step % 7 == 0:
            both = [*arrays(play, watch), *commanded(play)]
            keep = [x.copy() for x in both]
            pose, past = sim.state.pose[0, me], H.past[0]
            places = pose.copy(), play.V[0, G.alliance[0, me]]["e_seen"][me, :2].copy()
            far = (np.hypot(*(np.nan_to_num(past[..., :2], nan=99.0)
                              - pose[:2]).transpose(2, 0, 1)) > 8.1).all(0)  # fmt: skip
            level = sim.bots.quat[0, me, 0] ** 2 + sim.bots.quat[0, me, 3] ** 2 > 0.9999
            behind = np.full(far.shape, level)
            for q in range(past.shape[0]):
                for back in np.linspace(0.0, 2.0, 9):  # an image is up to 0.16 s old
                    at = pose - back * (pose - before)
                    some = np.flatnonzero(behind & ~far)
                    balls = np.nan_to_num(past[q, some, :3], nan=99.0)
                    behind[some] = blocked(cams, at, balls, boxes)
            loose = F.state[0] == mp.FIELD
            # In an image still to come it lies in the open hopper of a robot.
            shows = (past[..., 3] >= 0.0).any(0)
            hide = loose & (far | behind) & ~shows
            show = loose & ~hide & (np.hypot(*(F.pos[0, :, :2] - pose[:2]).T) < 2.5)
            state = copy.deepcopy(as_state(kit._frame(), int(G.tick[0]), G.left[0].copy()))
            results, done = [], []
            for case in ("as it is", "hidden", "in sight"):
                for x, was in zip(both, keep, strict=True):
                    x[...] = was
                st = copy.deepcopy(state)
                if case != "as it is":
                    ids = np.flatnonzero(hide if case == "hidden" else show)
                    H.past[0, :, ids], F.pos[0, ids] = np.nan, (-50.0, -50.0, -5.0)
                    F.state[0, ids] = mp.WAITING
                if case == "hidden":
                    F.vel[0] += 3.0
                    F.owner[0, ids] = 2
                    G.path_n[0], G.fuel_teleop[0] = G.path_n[0] + 3, 999
                    G.fuel_auto[0], G.fouls[0], G.damage[0] = 555, 55, G.damage[0] + 0.3
                    G.arrives[0], G.shot_by[0] = 7, 3
                    st.fuel_pos = st.fuel_pos + 3.0
                    st.robot_hopper = st.robot_hopper + 3
                play.look()
                watch.step()
                remembered = watch.recall(me)
                known = play.informed(st, me, remembered)
                maps, flat, cells = watch.observe(who)
                results.append([maps.copy(), flat.copy(), cells.copy(), H.amount[0, me].copy(),
                                H.load[0, me].copy(), known.fuel_pos, known.robot_pose,
                                known.robot_hopper, known.robot_vel])  # fmt: skip
                done.append(acts(play, player, me, maps, flat, rng))
            eq = lambda a, b: all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))  # noqa: E731
            looks += 1
            wrong += not eq(results[0], results[1])
            acted += not eq(done[0], done[1])
            own = (results[0][1][0, :2] + 1.0) / 2.0 * (play.F.length, play.F.width)
            off_true.append(np.hypot(*(own - play.turned(me, *places[0][:2]))))
            off_felt.append(np.hypot(*(own - places[1])))
            if show.sum() > 3:
                seen_moved += not eq(results[0], results[2])
                seen_acted += not eq(done[0], done[2])
            moved.append((int(hide.sum()), int((hide & ~far).sum()), int(loose.sum()),
                          int(show.sum() > 3)))  # fmt: skip
            for x, was in zip(both, keep, strict=True):
                x[...] = was
        play.look()
        watch.step()
    m = np.array(moved)
    start = f"INPUTS CHANGED {first}" if first else "no input changed"
    print(f"seed {seed}: first decision, fuel laid out in another way: {start}")
    print(f"seed {seed}: {looks} looks, {m[:, 0].mean():.0f} hidden balls taken away at a time of "
          f"{m[:, 2].mean():.0f} lying ({m[:, 1].mean():.0f} of them near but behind something): "
          f"inputs changed in {wrong}; with those in sight taken away, in {seen_moved} of "
          f"{m[:, 3].sum()}; choice, goal or command changed in {acted}, with those in sight taken "
          f"away in {seen_acted}; its position is {np.mean(off_true):.3f} m from the true one and "
          f"{np.max(off_felt):.4f} m from the estimate", flush=True)  # fmt: skip
    if first or wrong or acted:
        raise SystemExit("something hidden shows")
    if not m[:, 0].any() or not seen_moved:
        raise SystemExit(
            "this shows nothing: no ball was hidden, or those in sight change no input"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("scene", "hidden"))
    p.add_argument("--me", type=int, default=1)
    p.add_argument("--seed", type=int, default=970901)
    p.add_argument("--driver")
    p.add_argument("--policy")
    a = p.parse_args()
    if a.what == "hidden" and not (a.driver and a.policy):
        p.error("hidden needs --driver and --policy")
    if a.what == "scene":
        scene(a.me, a.seed)
    else:
        hidden(a.driver, a.policy, a.seed)


if __name__ == "__main__":
    main()
