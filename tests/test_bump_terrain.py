"""The BUMP as terrain: what it costs to cross, when it strands you, and what it does to a
deployed intake.

PROVISIONAL — nothing here is validated. The team's practice field has no bump and no
trench, no log in `Logs/` contains a terrain interaction, and `scripts/sim/replay.py`
therefore cannot score a single number in this file. Everything below is physics reasoning
against the field CAD plus the team lead's verbal account, and a community-field session is
the earliest it can be checked. `docs/bump_terrain.md` carries the provenance of every
constant and the list of what a field session would settle.

The lead's account, which is what these tests encode:

  * getting stuck on the bump is "incredibly common", and it "slows the robot much more
    than is shown here" — a crossing costs roughly a second, and drivers often take the
    trench instead;
  * the robot "kinda jumps" on the way down, so some airtime is real;
  * they cross with the intake at MIDDLE or TOP, and BOTTOM "probably damages the intake",
    especially the landing impact;
  * the intake is destroyed "about once a comp" and they cannot afford more than that.

The census behind the numbers is `scripts/sim/bump_census.py`; this file is a small
representative slice of it that runs in test time.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.config.models import Config, FuelConfig, MatchConfig, RobotEntry
from pwrdrive.core.sim import (
    WRIST_CMD_BOTTOM,
    WRIST_CMD_MIDDLE,
    WRIST_CMD_TOP,
    Controls,
    Sim,
)

_MINIMAL_FUEL = FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0)
# `bump_blue_low`: crest centre / height, and the flat-carpet body-centre ride height.
_CREST_X = 4.6256
_CREST_Z = 0.16542
_REST_Z = 0.25
# Lanes fully inside the bump's y-span and clear of `hub_blue` (y >= 3.438).
_LANES = (1.9, 2.4, 2.9)
_OFFSETS = (0.0, 0.11, 0.23, 0.37)
# Clear carpet for the matched comparison: below the bump's y-span, clear of the trench legs.
_FLAT_LANE = 0.8


def _sim(pose) -> Sim:
    cfg = Config(
        seed=0,
        match=MatchConfig(practice_mode=True),
        fuel=_MINIMAL_FUEL,
        robots=(RobotEntry(name="a", start_pose=pose),),
    )
    sim = Sim(cfg)
    sim.reset(0)
    return sim


def _cross(y: float, x0: float, cmd: float, wrist: int, ticks: int = 700) -> dict:
    """One straight crossing. Airtime is only counted within 1.6 m of the crest: past that
    the robot is driving into downfield furniture and any launch belongs to that, not here."""
    sim = _sim((x0, y, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    c.wrist_cmd[0] = wrist
    peak_z, w_max, v_min = 0.0, 0.0, float("inf")
    t_in = t_out = None
    for t in range(ticks):
        s = sim.step(c)
        x = float(s.robot_pose[0, 0])
        if abs(x - _CREST_X) <= 1.6:
            peak_z = max(peak_z, float(s.robot_z[0]))
            w_max = max(w_max, abs(float(s.robot_vel[0, 5])))
        if t_in is None:
            if x >= _CREST_X - 1.0:
                t_in = t
            continue
        if t_out is None:
            v_min = min(v_min, float(np.hypot(s.robot_vel[0, 0], s.robot_vel[0, 1])))
            if x >= _CREST_X + 1.0:
                t_out = t
    end_x = float(sim.state().robot_pose[0, 0])
    return {
        "x": end_x,
        "crossed": t_out is not None,
        "dt": (t_out - t_in) / 50.0 if t_out is not None else float("nan"),
        "v_min": v_min,
        "air": peak_z - (_CREST_Z + _REST_Z),
        "w_max": w_max,
        "beached": t_out is None and 3.8 < end_x < _CREST_X + 0.7,
        "frame_share": float(sim._drivetrain.frame_load_share()[0]),  # noqa: SLF001
    }


def _flat(cmd: float) -> float:
    """Seconds for the matched 2 m of clear carpet, same command and runup."""
    sim = _sim((6.0, _FLAT_LANE, 0.0))
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    t_in = None
    for t in range(700):
        x = float(sim.step(c).robot_pose[0, 0])
        if t_in is None:
            if x >= 7.65:
                t_in = t
        elif x >= 9.65:
            return (t - t_in) / 50.0
    raise AssertionError(f"the flat reference never reached x = 9.65 at cmd {cmd}")


# --------------------------------------------------------------------------------------
# Crossing
# --------------------------------------------------------------------------------------


def test_a_committed_crossing_works_at_every_wrist_pose():
    """The lead's first constraint: they cross at MIDDLE or TOP, routinely. So the wrist
    pose must not decide whether the robot gets over the bump.

    It briefly did. The bumper box sat 20 mm off the carpet, which is less than the ramp
    rises in the 75 mm before the front wheels reach it, so the FRAME grounded out at the
    foot of every bump and lifted the robot off its own wheels; on top of that the wrist
    idling at MIDDLE costs the pack 9.5 A and the crossing had no margin to spend. The
    frame clearance is now the real 60 mm and all three poses cross identically."""
    outcomes = {}
    for name, wrist in (
        ("BOTTOM", WRIST_CMD_BOTTOM),
        ("MIDDLE", WRIST_CMD_MIDDLE),
        ("TOP", WRIST_CMD_TOP),
    ):
        rows = [_cross(y, 2.5 + o, 3.5, wrist) for y in _LANES for o in _OFFSETS]
        outcomes[name] = sum(r["crossed"] for r in rows)
        assert outcomes[name] == len(rows), (
            f"a full-command crossing failed at {name}: {outcomes[name]}/{len(rows)}"
        )
    assert len({*outcomes.values()}) == 1, f"the wrist pose changed the outcome: {outcomes}"


def test_the_default_config_robot_crosses_at_a_reasonable_throttle():
    """AUTO — what a policy gets if it never touches the wrist — idles the arm at MIDDLE.
    Anything from a 1.0 m/s command up gets over."""
    for cmd in (1.0, 1.6, 2.2, 2.8, 3.5):
        rows = [_cross(y, 2.5 + o, cmd, -1) for y in _LANES for o in _OFFSETS]
        crossed = sum(r["crossed"] for r in rows)
        assert crossed == len(rows), f"cmd {cmd}: only {crossed}/{len(rows)} crossings"


def test_crossing_costs_real_time_against_matched_flat_carpet():
    """Before the realism merges, 2.00 m over the crest cost +0.060 s against 2.00 m of
    matched carpet, which is nothing — the ramp handed back everything the climb took.

    It is now +0.22 s at full command, and the shape is the interesting part: the cost is
    NOT monotone in speed. A committed crossing pays a fixed toll; a cautious one pays with
    the whole approach, because 2 m at a 1.0 m/s command takes 2.1 s against 0.58 s at full
    command, and below that it strands. That is the lead's "roughly a second" and "drivers
    often take the trench instead" — it arrives through the choice of speed, not through a
    penalty applied to a fast crossing. What a fast crossing still does NOT pay for is
    contact dissipation: the shell is condim=1 and the far ramp is elastic in energy, so a
    robot with the momentum to reach the crest coasts down the other side for free."""
    for cmd, floor in ((3.5, 0.15), (2.8, 0.08)):
        rows = [_cross(y, 2.5 + o, cmd, WRIST_CMD_MIDDLE) for y in _LANES for o in _OFFSETS]
        assert all(r["crossed"] for r in rows)
        bump_t = float(np.median([r["dt"] for r in rows]))
        flat_t = _flat(cmd)
        assert bump_t - flat_t > floor, (
            f"cmd {cmd}: the bump cost only {bump_t - flat_t:.3f} s over matched carpet "
            f"(bump {bump_t:.3f} s, flat {flat_t:.3f} s)"
        )
    # And it takes a real bite out of the speed, not just the clock.
    fast = _cross(2.4, 2.5, 3.5, WRIST_CMD_MIDDLE)
    assert fast["v_min"] < 0.75 * 3.52, f"the bump barely slowed it ({fast['v_min']:.3f} m/s)"


def test_a_crawling_approach_strands_the_robot_on_the_crest():
    """"Incredibly common", per the lead. A driver easing over at 0.5 m/s — the speed you
    use when you are trying not to launch the frame — grounds the underside on the crest
    with the wheels off the ramp, and stops.

    This is measured geometry, not a heuristic: `frame_load_share` is the fraction of the
    robot's weight MuJoCo reports on the frame box rather than on the four wheel colliders,
    and the arithmetic behind it is that a 60 mm underside astride a 0.16542 m / 15 deg
    crest leaves the ramp 64.9 mm below the frame at the 0.2921 m module offset — 4.9 mm
    more than a wheel can reach."""
    rows = [_cross(y, 2.5 + o, 0.5, WRIST_CMD_MIDDLE) for y in _LANES for o in _OFFSETS]
    stranded = [r for r in rows if r["beached"]]
    assert len(stranded) >= len(rows) // 2, (
        f"only {len(stranded)}/{len(rows)} crawling approaches stranded"
    )
    assert min(r["frame_share"] for r in stranded) > 0.5, (
        "a stranded robot is carrying its weight on its wheels: "
        f"{[round(r['frame_share'], 3) for r in stranded]}"
    )


def test_no_crossing_launches_the_robot():
    """A prior census had 6% of straight crossings throwing the robot 1-3.9 m into the air
    with |omega| up to 17.6 rad/s — solver energy injection where the bumper box met the
    thin ramp plate at the toe. Raising the box to the real 60 mm frame clearance keeps it
    off the ramp until the wheels are already astride the crest, and the injection is gone.

    "Kinda jumps" is allowed for and then some: the gate is 100 mm of air above the crest
    ride height, and nothing in the grid leaves the ground at all."""
    rows = [
        _cross(y, 2.5 + o, cmd, WRIST_CMD_MIDDLE)
        for y in _LANES
        for o in _OFFSETS
        for cmd in (1.6, 2.8, 3.5)
    ]
    worst = max(rows, key=lambda r: r["air"])
    assert worst["air"] < 0.10, (
        f"a crossing left the ground by {worst['air']:.3f} m above the crest ride height"
    )
    spin = max(r["w_max"] for r in rows)
    assert spin < 6.0, f"a crossing span the robot at {spin:.2f} rad/s"


# --------------------------------------------------------------------------------------
# The deployed intake
# --------------------------------------------------------------------------------------


def _strike(cmd: float, wrist: int) -> tuple[int, float]:
    """(intake-vs-bump contacts, damage) for one crossing, stopped well before the far wall
    so the only thing the intake can have hit is the bump."""
    import mujoco

    sim = _sim((2.5, 2.71, 0.0))
    model, data = sim.model, sim._data
    c = Controls.zeros(1)
    c.chassis[0] = [cmd, 0.0, 0.0]
    c.wrist_cmd[0] = wrist
    hits = 0
    for _ in range(400):
        s = sim.step(c)
        if float(s.robot_pose[0, 0]) > 7.5:
            break
        for k in range(data.ncon):
            names = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                for g in (data.contact.geom1[k], data.contact.geom2[k])
            ]
            hits += any("intake" in n for n in names) and any("bump" in n for n in names)
    return hits, float(sim.state().robot_intake_damage[0])


def test_a_deployed_intake_fouls_the_bump_and_a_raised_one_does_not():
    """The BUMP used to be excluded from the intake collision layer on the grounds that a
    deployed intake could not otherwise cross one. That exclusion was backwards: not being
    able to cross with the arm down is the point.

    Both halves are geometry. At BOTTOM the CAD envelope spans z [-0.020, +0.240] against a
    0.165 m crest. At MIDDLE it spans [+0.145, +0.454], which still overlaps the crest on
    LEVEL ground — the arm clears only because by the time it is over the crest the front
    wheels are up the ramp and the pitch has lifted it. That is why this test checks the
    outcome of a crossing rather than a static clearance."""
    for cmd in (1.6, 3.5):
        hits_down, dmg_down = _strike(cmd, WRIST_CMD_BOTTOM)
        assert hits_down > 0, f"cmd {cmd}: a deployed intake sailed over the bump untouched"
        assert dmg_down > 0.05, f"cmd {cmd}: fouling the bump was free ({dmg_down:.4f})"
        for wrist in (WRIST_CMD_MIDDLE, WRIST_CMD_TOP):
            hits_up, dmg_up = _strike(cmd, wrist)
            assert hits_up == 0, f"cmd {cmd}: a raised intake hit the bump {hits_up} times"
            assert dmg_up == 0.0, f"cmd {cmd}: a raised crossing cost {dmg_up:.4f} damage"


@pytest.mark.old_intake
def test_the_intake_is_written_off_at_a_rate_not_at_a_speed():
    """The calibration the lead gave is a RATE: destroyed about once a competition of hard
    use, and they cannot afford more. `MechanismConfig.bump_strikes_to_destroy` states that
    directly — a handful of BOTTOM crossings per competition, one competition per write-off
    — instead of backing it out of a guessed break speed.

    So the test is a rate too: four crossings with the arm down leave the intake alive and
    eight do not. What it does NOT assert is a speed dependence, because there is no evidence
    for the shape of one; a slow crossing grinds for three times as many ticks at much the
    same load and delivers MORE impulse, so every completed crossing costs about the same."""
    sim = _sim((2.5, 2.71, 0.0))
    c = Controls.zeros(1)
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    seen = {}
    for lap in range(4):
        for cmd, target in ((3.5, 7.5), (-3.5, 2.5)):
            c.chassis[0] = [cmd, 0.0, 0.0]
            for _ in range(400):
                x = float(sim.step(c).robot_pose[0, 0])
                if (cmd > 0 and x > target) or (cmd < 0 and x < target):
                    break
        st = sim.state()
        seen[2 * (lap + 1)] = (
            float(st.robot_intake_damage[0]),
            bool(st.robot_intake_destroyed[0]),
        )
    assert not seen[4][1], f"four bump crossings wrote the intake off ({seen[4][0]:.3f})"
    assert seen[8][1], f"eight bump crossings left the intake alive ({seen[8][0]:.3f})"


def test_ordinary_play_never_touches_the_intake():
    """The other half of a rate: it has to be roughly one write-off per competition, not one
    per match, so the manoeuvres a robot does all day must cost nothing at all.

    Crossing at MIDDLE, intaking into a wall at capture speed and driving the field are all
    free, and stay free however long they last — the arm only accrues damage when static
    geometry bears UP on it (`sim._jack_severity`), which on this field is the bump and
    nothing else."""
    sim = _sim((2.5, 2.71, 0.0))
    c = Controls.zeros(1)
    c.wrist_cmd[0] = WRIST_CMD_MIDDLE
    for cmd, target in ((3.5, 8.0), (-3.5, 2.5), (2.2, 8.0), (-2.2, 2.5)):
        c.chassis[0] = [cmd, 0.0, 0.0]
        for _ in range(500):
            x = float(sim.step(c).robot_pose[0, 0])
            if (cmd > 0 and x > target) or (cmd < 0 and x < target):
                break
    # ...and then park the deployed arm against a wall and lean on it for three seconds.
    c.wrist_cmd[0] = WRIST_CMD_BOTTOM
    c.chassis[0] = [0.0, -1.0, 0.0]
    for _ in range(250):
        sim.step(c)
    st = sim.state()
    assert float(st.robot_intake_damage[0]) == 0.0, (
        f"ordinary play damaged the intake ({float(st.robot_intake_damage[0]):.4f})"
    )
    assert not bool(st.robot_intake_destroyed[0])
