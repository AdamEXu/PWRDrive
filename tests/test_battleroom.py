"""6-robot battleroom tests (DESIGN §8 step 4, deliverable 2 + 6).

Covers the configs/battleroom.toml wiring: config loads to 6 robots (3 red / 3 blue) with
the right control sources + alliance colors, the 6-robot reset is legal (all robots rest
on the carpet, no launch/interpenetration, staging count still exact), and a 6-scripted
match re-simulates bit-identically (determinism contract, DESIGN §3.1).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from pwrdrive.config import load_config
from pwrdrive.config.models import (
    Alliance,
    Config,
    ControlSource,
    FuelConfig,
    RobotEntry,
)
from pwrdrive.core.sim import Controls, Sim

_BATTLEROOM = Path(__file__).resolve().parents[1] / "configs" / "battleroom.toml"
_REST_Z = 0.25  # robot body-center rest height (robot_height / 2)
_BUMPER = 0.9144


def _load() -> Config:
    return load_config(_BATTLEROOM)


# ---------------------------------------------------------------------------------------
# Config wiring
# ---------------------------------------------------------------------------------------


def test_battleroom_config_has_six_robots_3v3():
    cfg = _load()
    assert cfg.num_robots == 6
    reds = [r for r in cfg.robots if r.alliance == Alliance.RED]
    blues = [r for r in cfg.robots if r.alliance == Alliance.BLUE]
    assert len(reds) == 3 and len(blues) == 3
    # robot0 is human bound to pad0 (keyboard fallback if no pads).
    assert cfg.robots[0].control == ControlSource.HUMAN
    assert cfg.robots[0].pad_slot == 0
    # A sensible mix of scripted + idle for the rest.
    kinds = {r.control for r in cfg.robots}
    assert ControlSource.SCRIPTED in kinds and ControlSource.IDLE in kinds


def test_alliance_colors_applied_to_robot_geoms():
    """Red boxes get the red material, blue boxes the blue material (model.py convention)."""
    cfg = _load()
    from pwrdrive.core.model import build_model

    model = build_model(cfg)
    red = np.array([0.867, 0.067, 0.067])
    blue = np.array([0.067, 0.067, 0.867])
    for i, entry in enumerate(cfg.robots):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"robot{i}_box")
        rgb = np.array(model.geom_rgba[gid][:3])
        want = red if entry.alliance == Alliance.RED else blue
        assert np.allclose(rgb, want, atol=1e-3), f"robot{i} wrong alliance color"


# ---------------------------------------------------------------------------------------
# 6-robot reset validity
# ---------------------------------------------------------------------------------------


def test_six_robot_reset_is_legal():
    cfg = _load()
    sim = Sim(cfg)
    s = sim.reset(cfg.seed)

    # Every robot rests on the carpet (not launched, not sunk).
    assert np.all(np.abs(s.robot_z - _REST_Z) < 0.02), f"robots not at rest z: {s.robot_z}"
    # Near-zero velocity at reset (no staging pop into a field element). 1e-3 -> 5e-3: the
    # robot spawns with its wheel colliders exactly touching and then settles 1.77 mm into
    # their compliance (model.WHEEL_SOLREF), which is still moving at 1.4 mm/s here. A pop
    # off a field element is three orders of magnitude above that.
    assert float(np.abs(s.robot_vel).max()) < 5e-3, "robots moving at reset (interpenetration)"

    # No two robot bumper boxes overlap at start (centers >= a bumper-length apart, or
    # separated along one axis by a full footprint — here all poses are axis-separated).
    xy = s.robot_pose[:, :2]
    for i in range(cfg.num_robots):
        for j in range(i + 1, cfg.num_robots):
            dx = abs(xy[i, 0] - xy[j, 0])
            dy = abs(xy[i, 1] - xy[j, 1])
            assert dx >= _BUMPER - 1e-3 or dy >= _BUMPER - 1e-3, (
                f"robots {i},{j} bumpers overlap at start"
            )


def test_six_robots_hold_position_when_idle():
    """With zero command, all 6 robots stay put (proves the start poses are collision-free —
    a robot compiled inside a field element would be ejected)."""
    cfg = _load()
    sim = Sim(cfg)
    s0 = sim.reset(cfg.seed)
    start_xy = s0.robot_pose[:, :2].copy()
    c = Controls.zeros(cfg.num_robots)
    for _ in range(50):  # 1 s
        s = sim.step(c)
    drift = np.abs(s.robot_pose[:, :2] - start_xy).max()
    assert drift < 0.05, f"idle robots drifted {drift:.3f} m (start pose intersects geometry)"
    assert np.all(np.abs(s.robot_z - _REST_Z) < 0.02)


def test_six_robot_staging_count_exact():
    """Staging still stages the exact per-manual counts with 6 robots present, and every
    ball is placed in a valid state (skipping robot cells doesn't drop or duplicate balls)."""
    cfg = _load()
    sim = Sim(cfg)
    s = sim.reset(cfg.seed)
    fuel = cfg.fuel
    from pwrdrive.core.fuel import FuelState

    n_hoppered = int(np.sum(s.fuel_state == int(FuelState.HOPPERED)))
    n_chute = int(np.sum(s.fuel_state == int(FuelState.CHUTE_QUEUED)))
    n_in_play = int(np.sum(s.fuel_state == int(FuelState.IN_PLAY)))
    # Preload is clamped to the flow-through path capacity (mechanism rebuild): a robot
    # can't hold the manual's 8-ball ceiling, so the loaded count is the effective preload.
    assert n_hoppered == cfg.num_robots * cfg.effective_preload
    assert n_chute == 2 * fuel.chute_count
    assert n_in_play + n_hoppered + n_chute == fuel.pool_size
    # Depot + neutral = all IN_PLAY balls; exact total accounts for every ball.
    expected_in_play = fuel.pool_size - n_hoppered - n_chute
    assert n_in_play == expected_in_play


# ---------------------------------------------------------------------------------------
# Determinism with 6 scripted robots
# ---------------------------------------------------------------------------------------


def _six_scripted_cfg() -> Config:
    robots = tuple(
        RobotEntry(
            name=f"r{i}",
            alliance=Alliance.RED if i < 3 else Alliance.BLUE,
            control=ControlSource.SCRIPTED,
            start_pose=(14.141 if i < 3 else 2.4, 1.3 + (i % 3) * 2.7, 0.0),
        )
        for i in range(6)
    )
    return Config(seed=11, robots=robots, fuel=FuelConfig(chute_count=6, preload=2))


def _scripted_controls(t: int, n: int) -> Controls:
    c = Controls.zeros(n)
    for i in range(n):
        c.chassis[i, 0] = 2.5 * np.sin(0.04 * t + i)
        c.chassis[i, 1] = 1.5 * np.cos(0.03 * t + i * 0.5)
        c.chassis[i, 2] = 0.9 * np.sin(0.02 * t + i)
        c.intake_active[i] = True
    return c


def test_six_scripted_robots_resimulate_bit_identically():
    cfg = _six_scripted_cfg()
    sims = [Sim(cfg), Sim(cfg)]
    for sim in sims:
        sim.reset(cfg.seed)
    checks: list[list[bytes]] = [[], []]
    for t in range(300):
        for k, sim in enumerate(sims):
            sim.step(_scripted_controls(t, cfg.num_robots))
            if t % 75 == 74:
                checks[k].append(sim._data.qpos.tobytes() + sim._data.qvel.tobytes())  # noqa: SLF001
    assert checks[0] == checks[1]
    s0, s1 = sims[0].state(), sims[1].state()
    assert s0.robot_pose.tobytes() == s1.robot_pose.tobytes()
    assert s0.fuel_pos.tobytes() == s1.fuel_pos.tobytes()


# ---------------------------------------------------------------------------------------
# B2: scripted teleop sources are disabled in PRE_MATCH (cold-start review)
# ---------------------------------------------------------------------------------------


def test_scripted_source_outputs_zero_in_pre_match():
    """A scripted TELEOP source is a DISABLED robot until the match starts (B2 fix): with
    match not running it outputs a zero command (no drive, no intake), so battleroom's
    scripted robots stay on their starting lines until M. Once the match runs it drives."""
    from pwrdrive.config.models import Config, RobotParams
    from pwrdrive.control.scripted import ScriptedSource, _Obs

    src = ScriptedSource(RobotParams(), "blue", Config().field_file)
    fuel = np.array([[6.0, 4.0]])  # a ball downfield to chase once enabled.

    # PRE_MATCH (match_running=False): zero command, full stop.
    src.observe(_Obs(x=2.4, y=4.0, yaw=0.0, hopper=0, fuel_xy=fuel, match_running=False))
    cmd = src.poll()
    assert (cmd.vx, cmd.vy, cmd.omega) == (0.0, 0.0, 0.0)
    assert not cmd.intake_active

    # Match running (TELEOP): the source drives toward the fuel with intake on.
    src.observe(_Obs(x=2.4, y=4.0, yaw=0.0, hopper=0, fuel_xy=fuel, match_running=True))
    cmd = src.poll()
    assert cmd.intake_active and (abs(cmd.vx) + abs(cmd.vy)) > 0.1, "scripted robot idle in TELEOP"


def test_battleroom_non_human_robots_still_in_pre_match():
    """End-to-end (control layer over the real battleroom config): 5 s in PRE_MATCH, every
    non-human robot (scripted + idle) stays put — no robot leaves its starting line before M.
    Uses the app's own control assembly so it exercises the same path the window loop does."""
    from pwrdrive.app.cli import (
        _build_auton_sources,
        _build_sources,
        _controls_from_sources,
    )

    cfg = _load()
    cfg = cfg.model_copy(update={"render": cfg.render.model_copy(update={"meshes": False})})
    sim = Sim(cfg)
    s = sim.reset(cfg.seed)
    sources = _build_sources(cfg, keyboard=None)  # no keyboard -> human robot idles too.
    auton = _build_auton_sources(cfg)
    p0 = s.robot_pose.copy()
    for _ in range(250):  # 5 s
        controls = _controls_from_sources(sources, s, cfg.num_robots, auton)
        s = sim.step(controls)
    # Scripted robots hold their starting line; idle/human settle by < 1 mm.
    #
    # The scripted bound was ``== 0.0`` (bit-still), which relied on exact FP determinism in
    # the zero-command drivetrain path. The CAD field geometry change (the HUB/BUMP/TRENCH
    # colliders moved, changing the model's total contact/constraint count) reorders the
    # solver's floating-point accumulation just enough that blue0 (2.4, 1.3) now picks up a
    # single, BOUNDED resting-numerics nudge of ~5e-5 m: it is 5.16e-5 m at 250 ticks and
    # still ~7e-5 m at 1000 ticks (a static settle offset, not a drift), with ZERO contacts
    # on the robot the whole time. That is not "leaving the starting line" — the pre-fix
    # drive-in-PRE_MATCH failure moved meters. Bound scripted robots to 1e-3 m: 20x tighter
    # than the idle/human settle bound and orders of magnitude below any real drive, while
    # tolerating the sub-0.1 mm FP resting jitter the geometry change surfaced.
    for i, e in enumerate(cfg.robots):
        xy_drift = float(np.hypot(*(s.robot_pose[i, :2] - p0[i, :2])))
        if e.control == ControlSource.SCRIPTED:
            assert xy_drift < 1e-3, f"{e.name} (scripted) drove {xy_drift:.4f} m in PRE_MATCH"
        else:
            assert xy_drift < 0.005, f"{e.name} drifted {xy_drift:.4f} m in PRE_MATCH (> settle)"
