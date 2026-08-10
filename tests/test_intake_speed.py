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
