"""Speed-dependent intake capture.

Pins the four behaviours Adam described from driving the real robot: "you can't intake
when moving really really fast, balls just bounce off the intake sometimes, the throughput
isn't good, balls get stuck inside of the intake if you go too slowly."

Asserted as a SWEET SPOT rather than exact rates — the shape is the ground truth, the
constants are tunable by feel.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, IntakeConfig, RobotEntry
from pwrdrive.core.intake import IntakeSystem, PathState
from pwrdrive.core.sim import Controls, Sim

pytestmark = pytest.mark.old_intake

warnings.filterwarnings("ignore")


def _rates(v: float, cfg: Config | None = None) -> tuple[float, float]:
    cfg = cfg or Config()
    ik = IntakeSystem.__new__(IntakeSystem)
    ik._ic = cfg.intake
    ik._mc = cfg.mechanism
    return ik.approach_rates(v)


# -- the rate curves -------------------------------------------------------------------


def test_capture_is_full_rate_through_the_sweet_spot():
    cfg = Config()
    for v in (0.0, 0.5, 1.0, cfg.intake.capture_v_good):
        rate, _ = _rates(v)
        assert rate == pytest.approx(cfg.intake.capture_rate)


def test_capture_decays_above_the_sweet_spot():
    base = Config().intake.capture_rate
    r2 = _rates(2.0)[0]
    r35 = _rates(3.5)[0]
    assert r2 < base * 0.7, "2 m/s should already be materially harder"
    assert r35 < base * 0.2, "3.5 m/s should be nearly impossible"
    assert r35 < r2, "monotonically harder with speed"


def test_capture_never_falls_below_the_floor():
    cfg = Config()
    for v in (5.0, 10.0, 50.0):
        assert _rates(v)[0] >= cfg.intake.capture_rate_min


def test_jam_rises_as_approach_speed_falls_to_zero():
    """Nothing drives the ball through the intestine when you crawl into it."""
    cfg = Config()
    jam_still = _rates(0.0)[1]
    jam_moving = _rates(1.0)[1]
    assert jam_moving == pytest.approx(cfg.mechanism.jam_intake_rate)
    assert jam_still > jam_moving * 3.0, f"{jam_still:.3f} vs {jam_moving:.3f}"
    assert jam_still < 1.0


def test_reversing_over_fuel_captures_nothing():
    """Reversing is NOT the mirror of driving in. The roller only pulls one way, so the
    approach-angle lobe zeroes capture at 90 deg and past it — backing over a ball leaves it
    behind. The jam-at-intake penalty still tracks speed either way (it is about whether
    anything is driving the ball through, which has no sign)."""
    for v in (0.5, 2.0, 3.0):
        fwd_rate, fwd_jam = _rates(v)
        rev_rate, rev_jam = _rates(-v)
        assert fwd_rate > 0.0 and rev_rate == 0.0
        assert rev_jam == fwd_jam


# -- end to end ------------------------------------------------------------------------


def _approach(speed: float, seed: int) -> tuple[bool, bool, bool]:
    """Drive at ``speed`` into a single ball. -> (captured, bounced, jammed_at_intake)."""
    cfg = Config(
        seed=seed,
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="r0", start_pose=(6.0, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(seed)
    sim.start_match()
    qp = sim.fuel.qpos_slice(0)
    dof = sim.fuel.dof_slice(0)
    sim._data.qpos[qp.start : qp.start + 3] = [8.5, 4.0, 0.075]
    sim._data.qvel[dof.start : dof.start + 6] = 0.0

    c = Controls.zeros(1)
    c.intake_active[0] = True
    ticks = int(min(1200, 60 + 2.8 / max(speed, 0.15) / 0.02))
    bounced = False
    for _ in range(ticks):
        c.chassis[0] = [speed, 0.0, 0.0]
        s = sim.step(c)
        if s.robot_hopper[0] > 0:
            jam = sim.intake.path_state(0) is PathState.JAMMED_INTAKE
            return True, bounced, jam
        if np.linalg.norm(s.fuel_vel[0][:2]) > 0.25:
            bounced = True
        if not (5.0 < s.fuel_pos[0][0] < 12.5):
            break
    return False, bounced, False


SEEDS = range(200, 212)


def test_slow_approach_captures_reliably():
    got = sum(_approach(0.4, s)[0] for s in SEEDS)
    assert got >= len(SEEDS) - 1, f"only {got}/{len(SEEDS)} captured at 0.4 m/s"


def test_fast_approach_mostly_fails():
    """The headline: you cannot intake at full speed."""
    got = sum(_approach(3.2, s)[0] for s in SEEDS)
    assert got <= len(SEEDS) * 0.25, f"{got}/{len(SEEDS)} captured at 3.2 m/s — too easy"


def test_fast_approach_bounces_the_ball_away():
    """A failed capture must EJECT the ball. Before this, a failed roll left it in the
    mouth to be re-rolled next tick, so capture was ~88% certain within 5 ticks and
    'bouncing off' could not happen at all."""
    bounced = sum(_approach(3.2, s)[1] for s in SEEDS)
    assert bounced >= len(SEEDS) * 0.6, f"only {bounced}/{len(SEEDS)} bounced"


def test_crawling_jams_at_the_intake_more_than_the_sweet_spot():
    slow = [_approach(0.15, s) for s in SEEDS]
    good = [_approach(0.7, s) for s in SEEDS]
    slow_jam = sum(j for c, _, j in slow if c)
    good_jam = sum(j for c, _, j in good if c)
    assert slow_jam > good_jam, f"crawl {slow_jam} vs sweet-spot {good_jam} jams"


def test_capture_probability_is_not_monotonic_in_speed():
    """There is a genuine sweet spot: both crawling and charging are worse than the band
    in between. Crawling still captures, but jams; charging fails outright."""
    mid = sum(_approach(0.7, s)[0] for s in SEEDS)
    fast = sum(_approach(3.2, s)[0] for s in SEEDS)
    slow_jam = sum(j for c, _, j in (_approach(0.15, s) for s in SEEDS) if c)
    assert mid > fast
    assert slow_jam > 0, "crawling should sometimes jam"


def test_speed_dependence_can_be_disabled():
    """Setting the falloff wide and the slow penalty to zero restores flat behaviour, so
    existing tuning can be recovered."""
    flat = Config(intake=IntakeConfig(capture_v_good=99.0, jam_slow_extra=0.0, jam_slow_v=1e-6))
    base = flat.intake.capture_rate
    for v in (0.0, 1.0, 3.0, 5.0):
        rate, jam = _rates(v, flat)
        assert rate == pytest.approx(base)
        assert jam == pytest.approx(flat.mechanism.jam_intake_rate)


# -- what the mechanism looks like while it is doing it --------------------------------
#
# The four below are what a driver actually sees. They exist because all of it used to be
# wrong at once, and the sum was "intaking feels really really fake": a ball that sat dead in
# a running intake for a third of a second, then jumped, then crossed the whole robot faster
# than the robot has ever fed.


def _path_length(cfg: Config) -> float:
    from pwrdrive.core.intake import PathGeometry

    return PathGeometry(cfg.mechanism.path_points).length


def _watch(speed: float, seed: int, ticks: int = 200) -> dict:
    """Drive into one ball; record per tick where it is in the ROBOT frame, whether the
    roller is touching it, and what the path thinks of it."""
    from pwrdrive.core.intake import _dist_to_segment

    cfg = Config(
        seed=seed,
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="r0", start_pose=(1.6, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(seed)
    sim.start_match()
    pose0 = sim._robot_pose4()[0]
    qp, dof = sim.fuel.qpos_slice(0), sim.fuel.dof_slice(0)
    sim._data.qpos[qp.start : qp.start + 3] = [pose0[0] + 1.4, pose0[1], 0.075]
    sim._data.qvel[dof.start : dof.start + 6] = 0.0

    c = Controls.zeros(1)
    c.intake_active[0] = True
    c.chassis[0] = [speed, 0.0, 0.0]
    local, states, contact = [], [], []
    for _ in range(ticks):
        sim.step(c)
        pose = sim._robot_pose4()[0]
        b = sim.fuel.positions(sim._data)[0]
        cy, sy = np.cos(-pose[3]), np.sin(-pose[3])
        dx, dy = b[0] - pose[0], b[1] - pose[1]
        p = np.array([cy * dx - sy * dy, sy * dx + cy * dy, b[2] - pose[2]])
        local.append(p)
        states.append(sim.intake.path_state(0))
        a, bb = sim.intake.roller_segment(float(sim._wrist.u[0]))
        contact.append(float(_dist_to_segment(p[None, :], a, bb)[0]) <= sim.intake._grab_dist)
    return {"local": np.array(local), "state": states, "contact": np.array(contact)}


def test_a_ball_is_never_parked_in_a_running_intake():
    """The one the driver complained about. Inside the capture band the roller has the ball
    and takes it; it must not sit in roller contact, with the intake deployed and running,
    doing nothing, for anything like the time it takes to notice.

    It used to sit there for 0.36 s whenever a roll failed, because the failed-capture eject
    fired at 0.7 m/s — INSIDE the band the model calls near-certain capture — and threw the
    ball backwards into a robot that was still driving forward over it. It never separated;
    it rode the bumper for the whole refractory and was then swallowed anyway."""
    for seed in SEEDS:
        w = _watch(1.0, seed)
        held = [s is not None for s in w["state"]]
        first = held.index(True) if any(held) else len(held)
        stuck = int(w["contact"][:first].sum())
        assert stuck <= 10, f"seed {seed}: {stuck * 0.02:.2f} s dead in a running intake"


def test_capture_does_not_teleport_the_ball():
    """A ball joins the queue where it already is. Entering at a fixed s = 0 threw it to the
    mouth reference point — several centimetres AHEAD of where the roller had it — and then
    reversed: the one frame in the transit where the ball does something no ball does."""
    for seed in SEEDS:
        w = _watch(1.0, seed)
        held = [s is not None for s in w["state"]]
        if True not in held:
            continue
        k = held.index(True)
        step = float(np.linalg.norm(w["local"][k] - w["local"][k - 1]))
        assert step < 0.04, f"seed {seed}: ball jumped {step * 100:.1f} cm on capture"
        assert w["local"][k, 0] <= w["local"][k - 1, 0] + 1e-3, "and it jumped FORWARD"


def test_an_overrun_ball_leaves_the_mouth_sideways():
    """Above the band the roller cannot take the ball, and the ball has to end up somewhere.
    Backwards is not available — the robot is still driving over it — so it goes out past the
    end of the roller bar. Measured as robot-frame lateral offset growing past the bar's own
    half-length."""
    from pwrdrive.core.model import INTAKE_HALF_LEN

    cleared = 0
    for seed in SEEDS:
        w = _watch(3.2, seed)
        touched = np.flatnonzero(w["contact"])
        if not len(touched):
            continue
        if np.max(np.abs(w["local"][touched[0] :, 1])) > INTAKE_HALF_LEN:
            cleared += 1
    assert cleared >= len(SEEDS) * 0.7, f"only {cleared}/{len(SEEDS)} balls got out of the mouth"


def test_a_full_path_shoves_a_ball_aside_instead_of_bulldozing_it():
    """A robot whose path is full has nowhere to put the next ball — but the ball is still
    against a spinning roller, with the robot still driving at it, so above the band it goes
    out the side like any other overrun ball. The capture loop used to break out on a full
    path, taking no roll and no eject, so a loaded robot pushed a ball around the field for
    as long as it kept driving. Now common: the path holds three and each takes 2.2 s."""
    from pwrdrive.core.model import INTAKE_HALF_LEN

    cfg = Config(
        seed=7,
        fuel=FuelConfig(pool_size=8, depot_count=0, chute_count=0, preload=3),
        robots=(RobotEntry(name="r0", start_pose=(1.6, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(7)
    assert int(sim.state().robot_hopper[0]) == cfg.mechanism.path_capacity, "path must be full"
    loose = cfg.fuel.preload  # first ball not preloaded into the path.
    pose0 = sim._robot_pose4()[0]
    qp, dof = sim.fuel.qpos_slice(loose), sim.fuel.dof_slice(loose)
    sim._data.qpos[qp.start : qp.start + 3] = [pose0[0] + 1.4, pose0[1], 0.075]
    sim._data.qvel[dof.start : dof.start + 6] = 0.0

    c = Controls.zeros(1)
    c.intake_active[0] = True
    c.chassis[0] = [3.2, 0.0, 0.0]
    lateral = 0.0
    for _ in range(120):
        sim.step(c)
        pose = sim._robot_pose4()[0]
        b = sim.fuel.positions(sim._data)[loose]
        dx, dy = b[0] - pose[0], b[1] - pose[1]
        lateral = max(lateral, abs(np.sin(-pose[3]) * dx + np.cos(-pose[3]) * dy))
    assert lateral > INTAKE_HALF_LEN, f"ball never left the mouth ({lateral:.2f} m off axis)"


def test_the_path_cannot_feed_faster_than_the_robot_has_ever_fed():
    """``mechanism.transit_time`` and the fire-rate ceiling are not independent knobs: the
    queue is serial, so consecutive shots are one ball diameter of feed travel apart. The p05
    inter-shot gap over 395 real gaps is 0.44 s — 2.15 balls/s, and index-limited, since the
    per-ball flywheel dip is the same fraction at a 0.3-0.5 s cadence as at > 3 s
    (docs/mechanism_parameters.md §2). The sim's own queue must not beat that."""
    cfg = Config()
    gap = cfg.fuel.diameter / (_path_length(cfg) / cfg.mechanism.transit_time)
    assert gap >= 0.44 * 0.95, f"queue feeds every {gap:.2f} s; the robot's floor is 0.44"
    assert gap <= 0.44 * 1.2, f"queue feeds every {gap:.2f} s; slower than the robot manages"


def test_the_wrist_comes_up_when_the_button_is_released_even_holding_fuel():
    """IntakeCommand.execute()'s else-branch (IntakeCommand.java:78-84) raises to the
    alternate location and stops the roller the moment the button is released. It consults
    nothing about what is in the path — the index that carries the ball on is a different
    motor on a different command — so a robot carrying a ball does NOT hold the intake on the
    floor. It used to, which is a pose the hardware never adopts and one that fouls the BUMP."""
    cfg = Config(
        seed=0,
        fuel=FuelConfig(pool_size=4, depot_count=0, chute_count=0, preload=2),
        robots=(RobotEntry(name="r0", start_pose=(1.6, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    c = Controls.zeros(1)
    for _ in range(40):  # 0.8 s, past the 0.71 s MID -> BOTTOM deploy either way
        s = sim.step(c)
    assert int(s.robot_hopper[0]) > 0, "the robot has to still be holding fuel for this to mean it"
    assert not bool(s.robot_intake_down[0]), "the intake stayed deployed while carrying a ball"


# -- ledger GAME-09, GAME-11 -----------------------------------------------------------


def _ball_in_the_mouth(sim: Sim) -> None:
    """Rest ball 0 on the carpet at the deployed roller, the mouth end of the intestine."""
    x, y, _, yaw = sim._robot_pose4()[0]
    mouth = [x + 0.58 * np.cos(yaw), y + 0.58 * np.sin(yaw), 0.075]
    qp, dof = sim.fuel.qpos_slice(0), sim.fuel.dof_slice(0)
    sim._data.qpos[qp.start : qp.start + 3] = mouth
    sim._data.qvel[dof.start : dof.start + 6] = 0.0


class _Roll:
    """A random stream whose every uniform is ``u``: it turns a probability into yes or no."""

    def __init__(self, u: float):
        self.u = u
        self.rolls = 0

    def random(self) -> float:
        self.rolls += 1
        return self.u

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.u


@pytest.mark.build("box")
def test_capture_knee_is_at_the_default_1_1_mps():
    """Default capture odds per tick: 0.35 at 1.05 m/s, 0.3335 at 1.3 m/s. Each is bracketed by
    a roll just under it, which must take the ball, and one just over it, which must not."""
    cfg = Config(
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="r0", start_pose=(2.0, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    c = Controls.zeros(1)
    c.intake_active[0] = True

    def taken(speed: float, u: float) -> bool:
        sim.reset(0)
        for _ in range(cfg.intake.dwell_ticks - 1):
            _ball_in_the_mouth(sim)
            s = sim.step(c)
        assert int(s.robot_hopper[0]) == 0
        _ball_in_the_mouth(sim)
        sim._data.qvel[sim._qvel_adr[0]] = speed
        sim._rng = roll = _Roll(u)
        s = sim.step(c)
        assert roll.rolls > 0, "the ball was never rolled for"
        return int(s.robot_hopper[0]) == 1

    assert taken(1.05, 0.3495)
    assert not taken(1.05, 0.3505)
    assert taken(1.30, 0.3330)
    assert not taken(1.30, 0.3340)


@pytest.mark.build("box")
def test_one_unjammed_ball_reaches_the_muzzle_in_the_default_transit_time():
    cfg = Config(
        fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
        robots=(RobotEntry(name="r0", alliance="blue", start_pose=(2.0, 4.0, 0.0)),),
    )
    sim = Sim(cfg)
    sim.reset(1)
    _ball_in_the_mouth(sim)
    c = Controls.zeros(1)
    c.intake_active[0] = True
    travelled, exit_tick = [], None
    for t in range(300):
        s = sim.step(c)
        if s.robot_hopper[0]:
            assert sim.intake.path_state(0) is PathState.MOVING, "this seed must not jam or wait"
            travelled.append(sim.intake.path_s(0))
        if s.robot_shot_exit[0]:
            exit_tick = t
            break
    assert exit_tick is not None, "the ball never left the muzzle"
    assert s.fuel_state[0] == 2, "it left, but not in flight"
    feed_per_tick = travelled[1] - travelled[0]
    assert abs(travelled[0] - feed_per_tick) < 1e-3, "it did not enter at the mouth"
    # The tick it is captured on already feeds it, and so does the tick it leaves on.
    ticks_fed = len(travelled) + 1
    assert abs(ticks_fed * 0.02 - 2.20) <= 0.02 + 1e-9, f"transit took {ticks_fed * 0.02:.2f} s"
