"""Field-geometry sanity tests (DESIGN §3.3): trench ceiling height, pass-under,
wall containment, BUMP crossing.

The field colliders are now GENERATED FROM CAD (scripts/gen_field_from_cad.py); the
manual's numbers are sanity references with tolerance, not exact sources. Element
positions are read from the field data (load_field) rather than hardcoded, so these
tests follow the CAD without edits when the CAD is re-swapped."""

from __future__ import annotations

import mujoco
import numpy as np

from pwrdrive.config.models import Config, FuelConfig, RobotEntry
from pwrdrive.core.model import build_model, load_field
from pwrdrive.core.sim import Controls, Sim

# Manual §5: DEPOT curb is a 1.0–1.125 in (25.4–28.6 mm) steel rail on the carpet.
DEPOT_CURB_H = 0.0254
DEPOT_CURB_TOL = 0.004  # allow the 25.4–28.6 mm manual band (+hook fastener)

# Manual reference clearance; CAD must land within tolerance (WARN-with-numbers on drift).
TRENCH_CEILING_Z = 0.565
TRENCH_CEILING_TOL = 0.01  # CAD ceiling underside must be within 1 cm of the manual 0.565
REST_Z = 0.25  # robot body-center height at rest (robot_height / 2)
BUMP_H = 0.16537


def _field():
    return load_field(Config().field_file)


def _elem_center(kind: str, name_contains: str) -> tuple[float, float]:
    """(x, y) center of the first field element of `kind` whose name contains the token."""
    for e in _field().raw[kind]:
        if name_contains in e["name"]:
            return tuple(e["center"])
    raise KeyError(f"no {kind} matching {name_contains!r}")


def _single_robot_cfg(x: float, y: float, yaw: float = 0.0) -> Config:
    return Config(robots=(RobotEntry(name="r0", start_pose=(x, y, yaw)),))


def _drive(sim: Sim, vx: float, vy: float, ticks: int):
    """Drive with a constant command; returns (xs, ys, zs) trajectories."""
    c = Controls.zeros(1)
    c.chassis[0] = [vx, vy, 0.0]
    xs, ys, zs = [], [], []
    for _ in range(ticks):
        s = sim.step(c)
        xs.append(float(s.robot_pose[0, 0]))
        ys.append(float(s.robot_pose[0, 1]))
        zs.append(float(s.robot_z[0]))
    return np.array(xs), np.array(ys), np.array(zs)


def test_trench_ceiling_at_exact_clearance():
    cfg = Config()
    model = build_model(cfg)
    names = [t["name"] for t in load_field(cfg.field_file).raw["trenches"]]
    assert len(names) == 4
    for name in names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_ceiling")
        assert gid >= 0, f"missing ceiling geom for {name}"
        underside = model.geom_pos[gid][2] - model.geom_size[gid][2]
        # CAD-derived clearance must land within tolerance of the manual 0.565 m (a sanity
        # assertion, not an exact pin — the CAD ceiling underside measured 0.5652 m).
        assert abs(underside - TRENCH_CEILING_Z) < TRENCH_CEILING_TOL, (
            f"{name}: CAD ceiling underside {underside:.4f} m deviates > {TRENCH_CEILING_TOL} m "
            f"from the manual reference {TRENCH_CEILING_Z} m — CAD may have changed"
        )


def test_short_robot_passes_under_trench():
    # 0.5 m-tall robot driven along +x through the blue-low trench opening (CAD position).
    tx, ty = _elem_center("trenches", "blue_low")
    sim = Sim(_single_robot_cfg(tx - 3.0, ty))
    sim.reset(0)
    xs, _, zs = _drive(sim, 2.0, 0.0, 260)
    assert xs[-1] > tx + 0.6, (
        f"robot did not pass under the trench (x={xs[-1]:.3f}, trench x={tx:.3f})"
    )
    assert zs.max() < REST_Z + 0.05, f"robot lifted while passing under (z={zs.max():.3f})"


def test_walls_contain_robot_driven_outward_10s():
    field = load_field(Config().field_file)

    # Full speed into the low guardrail for 10 s.
    sim = Sim(_single_robot_cfg(field.length / 2, field.width / 2))
    sim.reset(0)
    _, ys, zs = _drive(sim, 0.0, -3.5, 500)
    assert ys.min() > 0.3, f"robot escaped through the guardrail (y={ys.min():.3f})"
    assert zs.max() < 0.45, f"robot climbed the guardrail (z={zs.max():.3f})"

    # Full speed into the red alliance wall for 10 s.
    sim = Sim(_single_robot_cfg(field.length / 2, field.width / 2))
    sim.reset(0)
    xs, _, zs = _drive(sim, 3.5, 0.0, 500)
    assert xs.max() < field.length - 0.3, (
        f"robot escaped through the alliance wall (x={xs.max():.3f})"
    )
    assert zs.max() < 0.45, f"robot climbed the wall (z={zs.max():.3f})"


def test_bumps_meet_but_do_not_overlap_the_hub_or_trench_arms():
    raw = _field().raw
    L, W = raw["field"]["length"], raw["field"]["width"]
    hubs = {h["alliance"]: h for h in raw["hubs"]}
    for b in raw["bumps"]:
        side, row = b["name"].split("_")[1:]
        lo, hi = b["center"][1] - b["width_y"] / 2, b["center"][1] + b["width_y"] / 2
        hub = hubs[side]
        trench = next(t for t in raw["trenches"] if t["name"] == f"trench_{side}_{row}")
        if row == "low":
            assert trench["arm_hi"] <= lo + 1e-4 and hi <= hub["center"][1] - hub["half"][1] + 1e-4
        else:
            assert hub["center"][1] + hub["half"][1] <= lo + 1e-4 and hi <= trench["arm_lo"] + 1e-4
        assert 1.80 < b["width_y"] < 1.90
        other = "red" if side == "blue" else "blue"
        mirror_row = "high" if row == "low" else "low"
        m = next(e for e in raw["bumps"] if e["name"] == f"bump_{other}_{mirror_row}")
        assert m["width_y"] == b["width_y"]
        assert np.allclose(m["center"], [L - b["center"][0], W - b["center"][1]], atol=2e-4)


def test_bump_crossing_at_2ms():
    # Commanded across the blue-low BUMP (CAD position) at 2 m/s.
    bx, by = _elem_center("bumps", "blue_low")
    far = bx + 1.0  # a full metre past the bump center = cleared the far ramp
    sim = Sim(_single_robot_cfg(bx - 2.4, by))
    sim.reset(0)
    xs, _, zs = _drive(sim, 2.0, 0.0, 320)

    # Ends up on the far side.
    assert xs[-1] > far, f"robot did not cross the BUMP (x={xs[-1]:.3f}, bump x={bx:.3f})"

    # Never airborne > 0.25 m above the highest driving surface (crest).
    assert zs.max() <= REST_Z + BUMP_H + 0.25, f"robot went ballistic (z={zs.max():.3f})"

    # Never stuck: monotonic-ish forward progress in every 1 s window while crossing.
    window = 50  # ticks = 1 s
    for start in range(0, len(xs) - window, window):
        if xs[start] > far:
            break
        dx = xs[start + window] - xs[start]
        assert dx > 0.05, f"robot stalled near x={xs[start]:.3f} (dx={dx:.4f} in 1 s)"


# --- DEPOT access (Adam's "invisible wall" fix) --------------------------------------
# The real 25.4 mm DEPOT curb sits below the 63.5 mm BUMPER ZONE floor, so a robot's
# bumper reaches OVER it. Our robot collision box spans to the carpet, so the low curb is
# explicitly excluded from robot–curb contact (model.py <exclude> pairs); the curb still
# retains staged FUEL. These tests lock in: honest curb height, robot noses INTO the tray
# (does not climb/hang on the curb), fuel stays retained, and intake captures depot balls.

_DEPOT = "depot_blue"


def _depot_blue():
    for d in _field().raw["depots"]:
        if d["name"] == _DEPOT:
            return d
    raise KeyError(_DEPOT)


def test_depot_curb_height_from_cad():
    """The DEPOT curb is a LOW retaining rail (~25.4 mm), never a full-height wall — the
    root cause of the 'invisible wall' would be a tall curb here."""
    for d in _field().raw["depots"]:
        ch = d["curb_height"]
        assert abs(ch - DEPOT_CURB_H) <= DEPOT_CURB_TOL, (
            f"{d['name']} curb_height={ch:.4f} m outside the manual 25.4–28.6 mm band"
        )


def test_depot_curb_excluded_from_robot_contact():
    """The four depot curbs live in a dedicated body that is <exclude>d from every robot,
    so the bumper box never collides with the low rail (it reaches over it)."""
    cfg = _single_robot_cfg(2.0, _depot_blue()["center"][1], np.pi)
    model = build_model(cfg)
    # curb geoms exist and hang off a *_curbs body (not worldbody 0).
    for side in ("blue", "red"):
        for tag in ("xlo", "xhi", "ylo", "yhi"):
            gid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, f"depot_{side}_curb_{tag}"
            )
            assert gid >= 0, f"missing depot_{side}_curb_{tag}"
            body = model.geom_bodyid[gid]
            assert model.body(body).name.endswith("_curbs"), (
                f"depot_{side}_curb_{tag} not on a dedicated curb body"
            )
    # nexclude pairs cover every robot x every depot-curb body.
    assert model.nexclude >= cfg.num_robots * 2, (
        f"expected robot×depot-curb <exclude> pairs, got nexclude={model.nexclude}"
    )


def test_robot_noses_into_depot_without_climbing_curb():
    """Driving into the depot, the robot's bumper reaches OVER the low curb and into the
    tray — its collision box stays flat on the carpet (does not ride up the curb) and it
    gets its intake mouth past the inner curb. This is the 'invisible wall' regression."""
    d = _depot_blue()
    cx, cy = d["center"]
    tx = d["tray_x"]
    inner_curb_x = cx + tx / 2.0
    cfg = Config(
        robots=(RobotEntry(name="r0", start_pose=(inner_curb_x + 0.9, cy, np.pi)),),
        fuel=FuelConfig(preload=0, depot_count=0),  # empty tray isolates the curb
    )
    sim = Sim(cfg)
    sim.reset(0)
    xs, _, zs = _drive(sim, -2.0, 0.0, 200)  # drive toward the wall / into the tray
    # The box never climbs the curb: body-center z stays at rest height (no ride-up).
    assert zs.max() <= REST_Z + 0.02, f"robot climbed the curb (z={zs.max():.3f})"
    # The bumper face ends up PAST the inner curb (into the tray), not stalled short of it.
    face_x = xs[-1] - 0.4572  # bumper_length/2, robot faces -x
    assert face_x < inner_curb_x - 0.1, (
        f"robot stalled at the curb (face x={face_x:.3f}, inner curb x={inner_curb_x:.3f})"
    )


def test_depot_intake_captures_balls_deterministically():
    """Robot at the depot with intake running captures >=3 staged FUEL within 5 s, and the
    count is deterministic for a fixed seed (the depot-access acceptance test)."""
    d = _depot_blue()
    cx, cy = d["center"]
    start_x = cx + d["tray_x"] / 2.0 + 0.9

    def run() -> int:
        cfg = Config(
            robots=(RobotEntry(name="r0", start_pose=(start_x, cy, np.pi)),),
            fuel=FuelConfig(preload=0),  # empty path so the depot balls have somewhere to go
        )
        sim = Sim(cfg)
        sim.reset(0)
        c = Controls.zeros(1)
        c.chassis[0] = [-1.2, 0.0, 0.0]
        c.intake_active[0] = True
        seen: set[int] = set()
        for _ in range(250):  # 5 s at 50 Hz
            sim.step(c)
            seen |= set(sim._fuel.hoppers[0])  # distinct depot balls ever in the path
        return len(seen)

    n1, n2 = run(), run()
    assert n1 >= 3, f"only {n1} depot balls captured in 5 s (expected >=3)"
    assert n1 == n2, f"depot capture nondeterministic: {n1} vs {n2}"


def test_depot_retains_staged_fuel_at_rest():
    """The low curb still retains all staged FUEL: with no robot disturbing the tray, the
    24 staged depot balls stay put (the <exclude> is robot-only; ball–curb contact is
    unchanged from baseline)."""
    cy = _depot_blue()["center"][1]
    cfg = Config(
        robots=(RobotEntry(name="r0", start_pose=(6.0, cy, np.pi)),),  # far from the tray
        fuel=FuelConfig(preload=0),
    )
    sim = Sim(cfg)
    fp0 = sim.reset(0).fuel_pos[:24].copy()
    c = Controls.zeros(1)
    for _ in range(150):  # 3 s idle
        s = sim.step(c)
    drift = np.linalg.norm(s.fuel_pos[:24, :2] - fp0[:, :2], axis=1)
    assert drift.max() < 0.15, (
        f"staged depot fuel drifted (max {drift.max():.3f} m) — curb not retaining balls"
    )


def test_walls_contain_fast_balls():
    """Anti-tunneling regression (_WALL_TUNNEL_PAD). Balls fired point-blank at the
    perimeter walls stay inside the wall MIDPLANES at every tick — crossing a midplane
    is exactly the measured tunneling mechanism (pre-pad: escape at ~49.4 m/s normal).
    100 m/s = 14x the max emergent gameplay ball speed (7.15 m/s, 12-ball pile crush)
    and sits inside the padded walls' measured guaranteed-containment band (lowest
    post-pad escape anywhere: 110.3 m/s; higher speeds are phase-dependent)."""
    cfg = Config(
        # Out-of-bounds recovery off: this test reads the ball's position to decide whether
        # it went THROUGH a wall or OVER it, and the recovery parks a departed ball at its
        # storage pose, which reads as a tunnel. The question here is containment, not fuel
        # bookkeeping.
        fuel=FuelConfig(
            pool_size=1, depot_count=0, chute_count=0, preload=0, out_of_bounds_margin=-1.0
        ),
        robots=(RobotEntry(name="r0", start_pose=(3.0, 6.5, 0.0)),),
    )
    sim = Sim(cfg)
    cases = [
        ("guardrail_low_y v=10", (8.2705, 0.425, 0.075), (0.0, -10.0, 0.0)),
        ("guardrail_low_y v=30", (8.2705, 0.425, 0.075), (0.0, -30.0, 0.0)),
        ("guardrail_low_y v=80", (8.2705, 0.425, 0.075), (0.0, -80.0, 0.0)),
        ("guardrail_low_y v=100", (8.2705, 0.425, 0.075), (0.0, -100.0, 0.0)),
        ("guardrail_low_y 45deg |v|=100", (7.0, 0.425, 0.075), (70.711, -70.711, 0.0)),
        ("alliance_wall_red v=100", (16.116, 6.0, 0.075), (100.0, 0.0, 0.0)),
    ]
    for label, pos, vel in cases:
        sim.reset(0)
        sim.fuel._activate_ball(sim._data, 0, np.array(pos), np.array(vel))
        for t in range(100):
            sim.step(Controls.zeros(1))
            p = sim.fuel.positions(sim._data)[0]
            # Wall midplanes with the outward pad: y in (-0.50, 8.569), x in (-0.50, 17.041).
            # Crossing a midplane BELOW the wall top is the tunneling bug. Crossing ABOVE
            # it is a legitimate ballistic exit — an absurd-speed impact injects vertical
            # energy and the ball arcs out of the arena (a real foam ball hit at 150 m/s
            # would too); end the case there.
            out_y = not (-0.50 < p[1] < 8.569)  # guardrails, top 0.508
            out_x = not (-0.50 < p[0] < 17.041)  # alliance walls, top 2.0
            if out_y or out_x:
                top = 0.508 if out_y else 2.0
                assert p[2] > top, (
                    f"{label} tick {t}: ball tunneled THROUGH a wall to {p} (z below the "
                    f"{top} m top)"
                )
                break


def test_perimeter_walls_padded_outward_inner_faces_fixed():
    """The tunnel pad must never move an inner face, name, or top height — only thicken
    each wall outward (thin-axis half >= 0.55 absorbs 150 m/s * 4 ms - ball radius)."""
    m = build_model(
        Config(
            fuel=FuelConfig(pool_size=1, depot_count=0, chute_count=0, preload=0),
            robots=(RobotEntry(name="r0", start_pose=(3.0, 1.0, 0.0)),),
        )
    )
    tol = 1e-6

    def geom(name):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0, f"wall geom {name} missing"
        return m.geom_pos[gid], m.geom_size[gid]

    pos, size = geom("guardrail_low_y")
    assert abs(pos[1] + size[1] - 0.05) < tol  # inner face
    assert size[1] >= 0.55 - 1e-9
    assert abs(pos[2] + size[2] - 0.508) < tol  # top height
    assert abs(size[0] - 8.2705) < tol  # long axis untouched

    pos, size = geom("guardrail_high_y")
    assert abs(pos[1] - size[1] - 8.019) < tol
    assert size[1] >= 0.55 - 1e-9
    assert abs(pos[2] + size[2] - 0.508) < tol

    pos, size = geom("alliance_wall_blue")
    assert abs(pos[0] + size[0] - 0.05) < tol
    assert size[0] >= 0.55 - 1e-9
    assert abs(pos[2] + size[2] - 2.0) < tol
    assert abs(size[1] - 4.0345) < tol

    pos, size = geom("alliance_wall_red")
    assert abs(pos[0] - size[0] - 16.491) < tol
    assert size[0] >= 0.55 - 1e-9
    assert abs(pos[2] + size[2] - 2.0) < tol
