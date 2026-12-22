from __future__ import annotations

import mujoco
import pytest

from pwrdrive.core.sim import Sim
from tests import collision_drawn as drawn

pytestmark = pytest.mark.filterwarnings("ignore:robot 'r")

# Rounding of the millimetres and metres written in the list.
SLACK_MM = 1.0


@pytest.fixture(scope="module")
def visual():
    return drawn.cad_visual()


@pytest.fixture(scope="module")
def cad(visual):
    """Poses the robot of the simulator itself, not a scene built for the test."""
    sim = Sim(drawn.cad_config(), visual=visual)
    sim.reset(0)
    robot = drawn.Robot(sim.model, sim._data)
    assert set(robot.drawn) == drawn.DRAWN_PARTS, "a drawn part of the robot is missing or new"

    def at(u: float, turret: float = 0.0) -> drawn.Robot:
        sim._wrist.u[0] = u
        sim._shooting.shooter.turret[0] = turret
        sim._update_intake_collider()
        sim._update_visual_joints()
        return robot

    return at


@pytest.fixture(scope="module")
def survey(cad):
    return drawn.survey(cad)


@pytest.mark.build("cad")
def test_what_is_drawn_is_what_collides(survey):
    bad = drawn.new_or_worse(survey)
    assert not bad, "OUTLINE: not in outline_known_v1.toml, or outside what it allows:\n" + (
        "\n".join(f"  {what}: {'; '.join(why)}" for what, why in bad.items())
    )


@pytest.mark.build("cad")
def test_the_known_list_holds_nothing_that_is_gone(survey):
    stale = []
    for key, entry in drawn.known().items():
        seen = survey.get(key, {})
        largest = max((e.out * 1000.0 for e in seen.values()), default=0.0)
        if largest < entry.largest_mm - 2.0 - SLACK_MM:
            stale.append(f"{' '.join(key)}: {largest:.1f} mm, listed {entry.largest_mm}")
        for slab, mm in entry.mm_by_height.items():
            now = seen[slab].out * 1000.0 if slab in seen else 0.0
            if now < mm - 2.0 - SLACK_MM:
                stale.append(f"{' '.join(key)} at slice {slab}: {now:.1f} mm, listed {mm}")
    assert not stale, f"smaller than listed: shrink the list: {stale}"


@pytest.mark.build("cad")
def test_drawn_intake_reaches_the_trench_ceiling_at_the_safe_angle(cad):
    """0.5652 m is the ceiling; above 0.175 rotations the simulator arrests the robot there."""
    angles = (0.005, 0.1, 0.165, 0.185, 0.338)
    top = {u: cad(u).triangles("index_wrist")[..., 2].max() for u in angles}
    assert max(top[0.005], top[0.1], top[0.165]) < 0.5652
    assert min(top[0.185], top[0.338]) > 0.5652


def planted(name: str, size: str, pos: str, solid: bool) -> dict[str, str]:
    """Heights are from the body's centre, 0.25 m up, and lie between two slice heights."""
    mask, group = ("3", "3") if solid else ("0", "1")
    return {"name": f"robot0_{name}", "type": "box", "size": size, "pos": pos, "mass": "0",
            "contype": mask, "conaffinity": mask, "group": group}  # fmt: skip


@pytest.fixture(scope="module")
def spoiled(visual):
    """A box and a plate 30 mm proud of the bumper box, and a rod 8 mm wide and 40 mm long."""
    model = drawn.cad_model(
        visual,
        planted("planted_box", "0.015 0.015 0.015", "0 0.4722 0.075", solid=True),
        planted("mesh_planted_part", "0.015 0.015 0.002", "0 -0.4722 0.075", solid=False),
        planted("mesh_planted_rod", "0.020 0.004 0.004", "-0.4772 0.3 0.075", solid=False),
    )
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return drawn.Robot(model, data)


def _only(found: drawn.Found, what: str) -> dict[str, float]:
    return {" ".join(k): max(e.out for e in v.values()) for k, v in found.items() if what in k[0]}


@pytest.mark.parametrize("what, side, out", [("part", "right", 0.030), ("rod", "rear", 0.040)])
def test_a_planted_uncovered_part_is_reported(spoiled, what, side, out):
    found = drawn.uncovered(spoiled)
    assert _only(found, f"planted_{what}") == pytest.approx({
        f"plan: drawn planted_{what} outside the colliders {side}": out,
        f"space: drawn planted_{what} outside the colliders {side}": out,
    }, abs=0.0005)  # fmt: skip
    assert any(f"planted_{what}" in k for k in drawn.new_or_worse(found))


def test_a_planted_phantom_box_is_reported(spoiled):
    found = drawn.phantom(spoiled)
    out = _only(found, "planted_box")
    assert set(out) == {
        "plan: collider planted_box outside the drawing left",
        "slice: collider planted_box outside the drawing left",
    }
    assert min(out.values()) >= 0.030
    assert any("planted_box" in what for what in drawn.new_or_worse(found))


@pytest.mark.parametrize("grown", ["region", "excess"])
def test_a_listed_violation_that_grows_is_reported(grown):
    key, entry = next((k, e) for k, e in drawn.known().items() if "climber_outer" in k[0])
    slab, mm = next(iter(entry.mm_by_height.items()))
    seen = drawn.Excess(mm / 1000.0 - 0.0001, entry.lo.copy(), entry.hi.copy())
    assert drawn.new_or_worse({key: {slab: seen}}) == {}
    if grown == "region":
        seen.hi[1] += 0.003
    else:
        seen.out += 0.001
    assert list(drawn.new_or_worse({key: {slab: seen}})) == [" ".join(key)]
