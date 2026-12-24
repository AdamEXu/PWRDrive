from __future__ import annotations

import re
from collections import Counter

import mujoco
import numpy as np
import pytest

from pwrdrive.app.cli import _try_build_visual
from pwrdrive.core.sim import Sim
from tests import collision_drawn as drawn
from tests import collision_lib as lib

pytestmark = pytest.mark.filterwarnings("ignore:robot 'r")

MAX_DEPTH_M = 0.080
SETTLED_DEPTH_M = 0.012
# Moving a start by a few cm shifts the impact within a substep and the peak by up to 6 mm.
PEAK_SPREAD_M = 0.006
# Between the test's own distance and MuJoCo's, which agree to 0.3 mm in every case today.
AGREEMENT_M = 0.001
AT_REST_MPS = 0.10
FIELD = (16.541, 8.069)

# Wrist angle in rotations at the first contact. SWEEP must pass its farthest reach, 0.055.
WRIST_BAND = {
    "BOTTOM": (0.0, 0.010),
    "MIDDLE": (0.085, 0.115),
    "TOP": (0.320, 0.340),
    "SWEEP": (0.030, 0.080),
}
OBSTACLES = ("wall", "guardrail", "hub", "tower", "outpost_behind_wall", "outpost", "trench_leg",
             "trench_ceiling", "bump", "standing_robot", "oncoming_robot")  # fmt: skip
WRISTS = ("bottom", "middle", "top", "sweep")
TURNED = ("wall", "guardrail", "hub", "tower", "outpost", "trench_leg", "bump", "standing_robot")
DESIGN_CASES = {
    *(f"{o}_{w}" for o in OBSTACLES for w in WRISTS),
    *(f"wall_{w}_yaw{y}" for w in ("bottom", "middle", "top") for y in (15, 30, 45)),
    *(f"{o}_yaw{y}" for o in ("guardrail_bottom", "hub_middle", "standing_robot_bottom")
      for y in (15, 30, 45)),
    *(f"{o}_{end}_first" for o in TURNED for end in ("tail", "side")),
    *(f"wall_{w}_{v}ms" for w in ("bottom", "middle", "top") for v in (1, 3)),
    *(f"{o}_{v}ms" for o in ("hub_bottom", "standing_robot_middle") for v in (1, 3)),
    *(f"guardrail_slide_{w}" for w in ("bottom", "middle", "top")),
    *(f"guardrail_slide_nose_in_{w}" for w in ("bottom", "middle")),
    *(f"guardrail_spin_{w}_{gap}mm" for w in ("bottom", "middle") for gap in (20, 50)),
    *(f"corner_{c}" for c in ("red_high", "red_low", "blue_low", "blue_high", "red_high_square")),
    "oncoming_robot_nose_to_nose", "wall_slide_bottom", "bump_slide_bottom",
    "wall_lower_intake_pushing", "guardrail_lower_intake_at_rest",
    "ball_hub", "ball_tower", "ball_outpost", "ball_outpost_behind_wall",
}  # fmt: skip


@pytest.fixture(scope="module")
def runs(request):
    """Runs every case the collected tests name, once, here, so that the build check in the
    conftest sees the Sim behind tests that only read a trace."""
    for item in request.session.items:
        params = item.callspec.params if hasattr(item, "callspec") else {}
        if item.path == request.path and "case_id" in params:
            lib.trace(params["case_id"])


def box_build(test):
    return pytest.mark.build("box")(pytest.mark.usefixtures("runs")(test))


robots = pytest.mark.parametrize("case_id", lib.case_ids("robot"))
resting = pytest.mark.parametrize(
    "case_id", [i for i in lib.case_ids("robot") if lib.case(i)["rests"]]
)


def pair(c: lib.Contact) -> list[str]:
    if c.ours.startswith("fuel"):
        return ["ball", c.other]
    return [re.sub(r"^wheel\d$", "wheel", c.ours), c.other]


SLAB = "trench_red_high_ceiling"


def strikes(tr: lib.Trace) -> list[tuple[int, str]]:
    return [(tick, data[1]) for tick, kind, data in tr.events if kind == "TRENCH_STRIKE"]


def met_ceiling(tr: lib.Trace) -> int | None:
    """The substep in which our own roller, raised past the 0.5652 m ceiling, is first under the
    slab. The drawn intake reaches that height at 0.175 rotations."""
    under = (lib.under_ceiling(tr.qpos, tr.u, SLAB) > 0.0) & (tr.u > 0.175)
    return int(np.flatnonzero(under)[0]) if under.any() else None


def why_no_strike(case: dict, tr: lib.Trace) -> str | None:
    met = met_ceiling(tr)
    if case["wrist"] in ("BOTTOM", "MIDDLE"):
        return None if met is None else "a lowered intake reached the ceiling"
    if met is None:
        return "the intake never reached the slab"
    speed = np.linalg.norm(tr.pre_qvel[met, :2])
    return None if speed >= 1.0 else f"reached the slab at {speed:.2f} m/s, under 1.0"


def why_invalid(case_id: str) -> str | None:
    case, tr = lib.case(case_id), lib.trace(case_id)
    kind, first = case["kind"], tr.first
    if kind in ("clear", "ceiling") and first:
        return f"touched {pair(first)}"
    if kind == "ceiling":
        return why_no_strike(case, tr)
    if kind == "clear":
        return None
    if first is None:
        return "touched nothing"
    if pair(first) != case["first"]:
        return f"first touched {pair(first)}, not {case['first']}"
    if first.approach < case["min_approach_mps"]:
        return f"arrived at {first.approach:.2f} m/s, under {case['min_approach_mps']}"
    if (first.tick + 1) * 0.02 > case["contact_by_s"]:
        return f"first contact {(first.tick + 1) * 0.02:.2f} s, after {case['contact_by_s']}"
    if kind == "ball":
        return None
    i = tr.index(first)
    lo, hi = WRIST_BAND[case["wrist"]]
    if not lo <= tr.u[i] <= hi:
        return f"wrist at {tr.u[i]:.3f} rotations at contact, not at {case['wrist']}"
    if "nose_deg" in case and abs(lib.nose_to_travel_deg(tr, i) - case["nose_deg"]) > 5.0:
        nose = lib.nose_to_travel_deg(tr, i)
        return f"nose {nose:.0f} degrees off the direction of travel, not {case['nose_deg']}"
    if "then" in case and case["then"] not in [pair(c) for c in tr.contacts]:
        return f"{case['then']} never touched"
    if "slide_m" in case:
        slid = np.linalg.norm(tr.qpos[-1, :2] - tr.qpos[i, :2])
        if slid < case["slide_m"]:
            return f"slid {slid:.2f} m, under {case['slide_m']}"
    return None


def deepest(case_id: str) -> tuple[float, str]:
    """The deepest either measure ever saw, in metres, and who was in what."""
    found = []
    for by, crossings in (
        ("the outline", lib.outline_crossings(case_id)),
        ("its contact", lib.contact_crossings(case_id)),
    ):
        if crossings:
            crossing, (part, solid) = lib.deepest_of(crossings)
            found.append((float(crossing.depth.max(initial=0.0)), f"{part} in {solid}, by {by}"))
    return max(found)


def test_manifest_holds_every_case_the_design_lists():
    assert set(lib.case_ids()) == DESIGN_CASES


@box_build
def test_the_number_of_valid_cases_equals_the_manifest():
    invalid = {i: why for i in lib.case_ids() if (why := why_invalid(i))}
    valid = Counter(lib.CLASS_OF[lib.case(i)["kind"]] for i in lib.case_ids() if i not in invalid)
    assert valid == lib.load("collision_v1.toml")["valid_cases"], invalid
    assert valid.total() == len(DESIGN_CASES)


@box_build
@pytest.mark.parametrize("case_id", [i for i in lib.case_ids() if "first" in lib.case(i)])
def test_first_contact_is_the_expected_one_at_speed(case_id):
    why = why_invalid(case_id)
    assert why is None, f"{case_id}: {why}"


@box_build
@robots
def test_every_obstacle_stops_every_protrusion(case_id):
    depth, what = deepest(case_id)
    assert depth <= MAX_DEPTH_M, f"CROSSING {case_id}: {what}, {depth * 1000:.0f} mm deep"


@box_build
@robots
def test_no_crossing_is_deeper_than_the_day_it_was_measured(case_id):
    depth, what = deepest(case_id)
    measured = lib.case(case_id)["measured_peak_mm"] / 1000.0
    assert depth <= measured + PEAK_SPREAD_M, (
        f"{case_id}: {what}, {depth * 1000:.1f} mm deep, was {measured * 1000:.1f}"
    )


@box_build
@robots
def test_our_own_distance_and_the_contact_depth_agree(case_id):
    tr, d = lib.trace(case_id), lib.depths(case_id)
    checked = 0
    for key, depth in lib.contact_depths(tr).items():
        i = np.flatnonzero(depth > 0.0)
        i = i[i % lib.SUBSTEPS_PER_TICK != 0]
        if key not in d.after or not len(i):
            continue
        gap = np.abs(depth[i] - d.after[key][i - 1])
        assert gap.max() <= AGREEMENT_M, (
            f"{case_id}: {key} is {depth[i][gap.argmax()] * 1000:.1f} mm deep by its contact and "
            f"{d.after[key][i - 1][gap.argmax()] * 1000:.1f} mm by the outline"
        )
        checked += len(i)
    assert checked > 0, f"{case_id}: no contact to compare"


@box_build
@resting
def test_a_stopped_robot_settles_out_of_the_obstacle(case_id):
    case, tr = lib.case(case_id), lib.trace(case_id)
    assert tr.tick_speed[-1] <= AT_REST_MPS, (
        f"{case_id}: still moving at {tr.tick_speed[-1]:.2f} m/s"
    )
    pushed = case.get("then", case["first"])
    start = next(tr.index(c) for c in tr.contacts if pair(c) == pushed)
    if case.get("settle_from") == "rest":
        moving = np.flatnonzero(tr.tick_speed > AT_REST_MPS)
        start = max(start, (int(moving[-1]) + 1) * lib.SUBSTEPS_PER_TICK)
    late = start * lib.SUBSTEP_S + 0.5
    assert late < len(tr.u) * lib.SUBSTEP_S - 0.1, f"{case_id}: run too short to see it settle"
    for crossings in (lib.outline_crossings(case_id), lib.contact_crossings(case_id)):
        crossing, (part, solid) = lib.deepest_of(crossings)
        still = crossing.depth[crossing.t > late].max(initial=0.0)
        assert still <= SETTLED_DEPTH_M, (
            f"NOT SETTLED {case_id}: {part} in {solid}, still {still * 1000:.0f} mm deep "
            "0.5 s later"
        )


@box_build
@robots
def test_the_robot_stays_upright_in_the_field_and_outside_every_obstacle(case_id):
    case, tr = lib.case(case_id), lib.trace(case_id)
    lowest = lib.up_z(tr.qpos).min()
    assert lowest >= case["min_up_z"], f"{case_id}: tipped to up_z {lowest:.3f}"
    xy = tr.qpos[:, :2]
    assert (xy > 0.0).all() and (xy < FIELD).all(), f"{case_id}: robot centre left the field"
    for name, solid in lib.solids().items():
        if name in case.get("without", ()) or name.startswith("bump_") or "ceiling" in name:
            continue
        lo, hi = solid.verts.min(axis=0)[:2], solid.verts.max(axis=0)[:2]
        inside = ((xy > lo) & (xy < hi)).all(axis=1)
        assert not inside.any(), f"{case_id}: robot centre went past the face of {name}"
    if tr.other_qpos is not None:
        apart = np.linalg.norm(xy - tr.other_qpos[:, :2], axis=1).min()
        assert apart > 0.4572, f"{case_id}: robot centre went into the other robot"


@pytest.fixture(scope="module")
def visual():
    return drawn.cad_visual()


@pytest.fixture(scope="module")
def scene(visual):
    return drawn.Scene(drawn.cad_model(visual))


@box_build
@pytest.mark.parametrize("case_id", [i for i in lib.case_ids() if lib.case(i)["kind"] != "ball"])
def test_no_visible_crossing(scene, case_id, record_property):
    """A-COL-V, on what is drawn. Cases fail today: the G-P0 gate leaves out every test with
    "visible" in its name and takes the numbers from tests/collision_drawn.py."""
    found = drawn.drawn_crossings(scene, lib.trace(case_id), lib.depths(case_id))
    word, numbers = drawn.verdict(found)
    record_property("a_col_v", word)
    worst = "{0[0]} in {0[1]}".format(lib.deepest_of(found)[1]) if found else "nothing"
    assert word != "FAIL", f"VISIBLE CROSSING {case_id}: {worst}, {drawn.rounded(numbers)}"


@box_build
def test_a_visible_part_with_no_collider_is_reported_at_its_full_depth(visual):
    """A 30 mm cube drawn 0.75 m ahead of the robot's centre, 0.15 m past the lowered intake."""
    model = drawn.cad_model(visual, {
        "name": "robot0_mesh_planted", "type": "box", "size": "0.015 0.015 0.015", "mass": "0",
        "pos": "0.735 0 0", "contype": "0", "conaffinity": "0", "group": "1",
    })  # fmt: skip
    tr, d = lib.trace("wall_middle"), lib.depths("wall_middle")
    found = drawn.drawn_crossings(drawn.Scene(model), tr, d)
    # The alliance wall is drawn at the field edge, 16.541, 5 cm behind its collider's face.
    full = tr.qpos[:, 0].max() + 0.75 - 16.541
    assert full > 0.10
    seen = found["planted", "alliance_wall_red"].depth.max()
    assert seen == pytest.approx(full, abs=0.003)
    assert drawn.verdict(found)[0] == "FAIL"


@box_build
@pytest.mark.parametrize("case_id", lib.case_ids("clear"))
def test_a_spin_with_the_intake_5_cm_from_the_wall_clears_it(case_id):
    tr, d = lib.trace(case_id), lib.depths(case_id)
    turned = np.unwrap(2.0 * np.arctan2(tr.qpos[:, 6], tr.qpos[:, 3]))
    assert turned[-1] - turned[0] > 2.0 * np.pi, f"{case_id}: turned {turned[-1] - turned[0]:.1f}"
    gap = -max(
        float(per[p, "guardrail_high_y"].max(initial=lib.FAR))
        for per in (d.sampled, d.fine)
        for p in ("intake", "box")
    )
    assert 0.0 < gap < 0.020, f"{case_id}: passed the wall with {gap * 1000:.1f} mm to spare"
    assert tr.first is None, f"{case_id}: touched {pair(tr.first)}"


@box_build
def test_trench_ceiling_arrests_a_raised_intake_where_it_meets_the_slab():
    """MuJoCo has no contact here: the simulator tests the overlap at the end of the tick and puts
    the robot back. It reads a pose one substep old, so it may see the overlap a tick late and leave
    up to one substep of travel, 15 mm, under the slab."""
    tr = lib.trace("trench_ceiling_top")
    n = lib.SUBSTEPS_PER_TICK
    reach = lib.under_ceiling(tr.qpos, tr.u, SLAB)
    tick_reach = lib.under_ceiling(tr.tick_qpos, tr.u[n - 1 :: n], SLAB)
    met = met_ceiling(tr) // n
    assert strikes(tr), "no TRENCH_STRIKE"
    hit, slab = strikes(tr)[0]
    assert slab == SLAB and met <= hit <= met + 1
    assert tr.u[hit * n] > 0.32
    assert np.linalg.norm(tr.pre_qvel[hit * n, :2]) >= 3.4
    # One tick and one substep of travel at 3.7 m/s.
    assert reach.max() < 0.089
    assert np.array_equal(tr.tick_qpos[hit], tr.pre_qpos[hit * n]), "the pose was not restored"
    assert tick_reach.max() < 0.015, (
        f"shown {tick_reach.max() * 1000:.0f} mm under the slab with the intake raised"
    )
    assert np.ptp(tr.tick_qpos[-25:, 0]) < 0.02, "the robot did not stop"
    assert not any(c.other == SLAB for c in tr.contacts)


@box_build
@pytest.mark.parametrize("wrist", ["bottom", "middle"])
def test_trench_ceiling_lets_a_lowered_intake_through(wrist):
    tr = lib.trace(f"trench_ceiling_{wrist}")
    far_side = lib.solids()[SLAB].verts[:, 0].max()
    assert tr.qpos[-1, 0] > far_side + 0.4572
    assert lib.under_ceiling(tr.qpos, tr.u, SLAB).max() > 0.2
    assert strikes(tr) == [] and tr.first is None


@box_build
def test_trench_ceiling_freezes_a_robot_that_raises_its_intake_underneath():
    """Today the robot is held in place but the wrist keeps rising through the slab to TOP."""
    tr = lib.trace("trench_ceiling_sweep")
    n = lib.SUBSTEPS_PER_TICK
    under = lib.under_ceiling(tr.qpos, tr.u, SLAB) > 0.0
    hit = met_ceiling(tr) // n
    assert under[(hit - 5) * n], "the robot was not under the slab before the intake came up"
    assert strikes(tr)[:1] == [(hit, SLAB)]
    assert (tr.tick_qpos[hit:] == tr.tick_qpos[hit]).all(), "the robot moved on"
    assert tr.u[-1] > 0.32


BALL_FACES = {
    "ball_hub": ("hub_red", 0, 11.3185),
    "ball_tower": ("tower_red", 1, 3.7043),
    "ball_outpost": ("outpost_red", 0, 16.5333),
    "ball_outpost_behind_wall": ("alliance_wall_red", 0, 16.491),
}


def check_ball(case_id: str) -> None:
    solid, axis, face = BALL_FACES[case_id]
    tr = lib.trace(case_id)
    assert pair(tr.first) == ["ball", solid], case_id
    assert tr.first.approach >= 9.0, f"{case_id}: arrived at {tr.first.approach:.1f} m/s"
    centre = tr.ball_pos[:, axis]
    # Radius 75 mm. A 10 m/s ball is 40 mm in before the solver first sees it.
    assert centre.max() < face - 0.025, f"{case_id}: ball centre reached {centre.max():.3f}"
    assert tr.ball_vel[tr.index(tr.first) + 25, axis] < 0.0, f"{case_id}: did not bounce back"
    assert centre[-1] < face - 0.075


@box_build
def test_robot_and_ball_first_contact_with_hub_tower_outpost():
    """The OUTPOST box stands 42 mm behind the alliance wall's face, so the wall in front of it is
    met first; both are checked, the box itself with that wall taken away."""
    for case_id, solid in (
        ("hub_middle", "hub_red"),
        ("tower_middle", "tower_red"),
        ("outpost_middle", "outpost_red"),
        ("outpost_behind_wall_middle", "alliance_wall_red"),
    ):
        tr = lib.trace(case_id)
        assert pair(tr.first) == ["intake", solid], case_id
        assert tr.first.approach >= 3.4, case_id
        assert deepest(case_id)[0] <= MAX_DEPTH_M, case_id
        assert tr.tick_speed[-1] <= AT_REST_MPS, case_id
    for case_id in BALL_FACES:
        check_ball(case_id)


@box_build
def test_the_outpost_is_met_before_the_wall_around_it():
    """Desired once the walls stand at the field edge (F-WALL)."""
    first = lib.trace("outpost_behind_wall_middle").first
    assert first.other == "outpost_red", f"OUTPOST hidden: first contact is {first.other}"


def one_substep(ours: np.ndarray, theirs: np.ndarray | None = None) -> lib.Trace:
    """A robot, and perhaps another, that went from the first pose to the second in 4 ms."""
    still = [0.25, 1.0, 0.0, 0.0, 0.0]
    path = [np.array([[*xy, *still]]) for xy in ours]
    other = [None, None] if theirs is None else [np.array([[*xy, *still]]) for xy in theirs]
    up = np.array([0.33])
    return lib.Trace(
        case={}, qpos=path[1], pre_qvel=np.zeros((1, 6)), u=up, other_qpos=other[1],
        other_u=None if theirs is None else up, pre_qpos=path[0], pre_other_qpos=other[0],
        tick_qpos=path[1], tick_speed=np.zeros(1), contacts=[], events=[],
    )  # fmt: skip


@pytest.mark.parametrize("mover", ["we", "the other robot"])
def test_a_corner_cut_between_two_substeps_is_seen(mover):
    """Our corner is 20 mm clear of the other corner at both ends of the substep and 10 mm inside
    it half way."""
    cut = np.array([[0.04, -0.02], [-0.02, 0.04]])
    if mover == "we":
        # The corner of hub_red, less half our box.
        tr = one_substep(np.array([11.3185, 3.4380]) - 0.4572 + cut)
        key = ("box", "hub_red")
    else:
        us = np.array([[6.0, 2.0], [6.0, 2.0]])
        tr, key = one_substep(us, us + 0.9144 - cut), ("box", "robot1_box")
    d = lib.measure(tr)
    assert d.sampled[key].max() < -0.015
    assert d.fine[key].max() == pytest.approx(0.010, abs=0.001)


def test_time_inside_adds_up_over_separate_dips():
    depth = np.array([0, 30, 30, 0, 15, 0, 26, 0]) / 1000.0
    c = lib.Crossing(np.arange(8) * 0.004, np.full(8, 0.004), depth)
    assert c.stats() == pytest.approx({
        "peak_mm": 30.0, "at_s": 0.004,
        "total_ms_over_12_mm": 16.0, "longest_ms_over_12_mm": 8.0, "dips_over_12_mm": 3,
        "total_ms_over_25_mm": 12.0, "longest_ms_over_25_mm": 8.0, "dips_over_25_mm": 2,
    })  # fmt: skip


@pytest.mark.build("box")
@pytest.mark.parametrize("removed", ["alliance_wall_red", "robot0_intake"])
def test_a_crossing_without_any_contact_is_still_seen(removed):
    control = {**lib.case("wall_middle"), "ghost": [removed]}
    tr = lib.run_case(control)
    assert not any("intake" in (c.ours, c.other) for c in tr.contacts)
    depth = lib.measure(tr).fine["intake", "alliance_wall_red"].max(initial=0.0)
    assert depth > 0.15, f"the intake went {depth * 1000:.0f} mm into the wall unseen"


@pytest.mark.build("box")
def test_a_ball_with_no_hub_in_front_of_it_goes_through():
    tr = lib.run_case({**lib.case("ball_hub"), "ghost": ["hub_red"]})
    assert tr.ball_pos[:, 0].max() > 11.3185 + 0.075


def robot_colliders(sim: Sim) -> dict[str, dict]:
    m = sim.model
    root = m.body("robot0").id
    out = {}
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != root:
            continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        kind = mujoco.mjtGeom(m.geom_type[g]).name.removeprefix("mjGEOM_").lower()
        sizes = {"box": 3, "capsule": 2, "sphere": 1}.get(kind, 3)
        assert m.geom_bodyid[g] == root, f"{m.geom(g).name} is solid but not on the robot's body"
        out[m.geom(g).name.removeprefix("robot0_")] = {
            "type": kind,
            "size": m.geom_size[g][:sizes].tolist(),
            "pos": (m.geom_pos[g] + [0.0, 0.0, lib.FLOOR_TO_BODY]).tolist(),
            "contype": int(m.geom_contype[g]),
            "conaffinity": int(m.geom_conaffinity[g]),
            "condim": int(m.geom_condim[g]),
            "group": int(m.geom_group[g]),
        }
    return out


@pytest.mark.build("box", "cad")
def test_collider_inventory_matches_the_manifest():
    manifest = {r["name"]: r for r in lib.load("colliders_v1.toml")["robot"]}
    config = lib.robot_config((3.0, 1.0, 0.0), balls=2)
    cad = config.model_copy(
        update={"render": config.render.model_copy(update={"meshes": True})}
    )
    visual = _try_build_visual(cad)
    assert visual is not None, "CAD assets are missing: run `make assets`"
    for build, sim in (("box", Sim(config)), ("cad", Sim(cad, visual=visual))):
        sim.reset(0)
        found = robot_colliders(sim)
        assert set(found) == set(manifest), f"{build}: colliders added or removed"
        for name, want in manifest.items():
            got = found[name]
            for key in ("type", "contype", "conaffinity", "condim"):
                assert got[key] == want[key], f"{build} {name}: {key} {got[key]}, not {want[key]}"
            assert got["group"] == want["group"][build], f"{build} {name}: group {got['group']}"
            for key in ("size", "pos"):
                assert got[key] == pytest.approx(want[key], abs=1e-4), f"{build} {name}: {key}"
        m = sim.model
        pairs = {(m.geom(a).name, m.geom(b).name)
                 for a, b in zip(m.pair_geom1, m.pair_geom2, strict=True)}  # fmt: skip
        assert pairs == {("robot0_box", "fuel0_geom"), ("robot0_box", "fuel1_geom")}


@pytest.mark.build("box")
def test_field_solids_match_the_manifest():
    """The suite measures crossings against these numbers, so they must be the model's."""
    inv = lib.load("colliders_v1.toml")
    sim = Sim(lib.robot_config((3.0, 1.0, 0.0)))
    m, d = sim.model, sim._data
    mujoco.mj_kinematics(m, d)
    corners: dict[str, list[np.ndarray]] = {}
    masks: dict[str, set[tuple[int, int]]] = {}
    curbs = set()
    for g in range(m.ngeom):
        name = m.geom(g).name
        if name.startswith("robot") or name == "carpet":
            continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if m.geom_bodyid[g] != 0:
            curbs.add(name)
            continue
        signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, 8).T
        pts = signs * m.geom_size[g] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        solid = lib._solid_of(name)
        corners.setdefault(solid, []).append(pts)
        masks.setdefault(solid, set()).add((int(m.geom_contype[g]), int(m.geom_conaffinity[g])))
    assert curbs == {f"depot_{a}_curb_{e}" for a in ("blue", "red")
                     for e in ("xlo", "xhi", "ylo", "yhi")}  # fmt: skip
    assert set(corners) == {s["name"] for s in inv["solid"]}
    for s in inv["solid"]:
        pts = np.vstack(corners[s["name"]])
        want = lib.solids()[s["name"]].verts
        assert masks[s["name"]] == ({(3, 3)} if s["intake"] else {(1, 1)}), s["name"]
        assert pts[:, 1].min() == pytest.approx(want[:, 1].min(), abs=1e-3), s["name"]
        assert pts[:, 1].max() == pytest.approx(want[:, 1].max(), abs=1e-3), s["name"]
        assert pts[:, 2].max() == pytest.approx(want[:, 2].max(), abs=1e-3), s["name"]
        for v in want:
            near = np.linalg.norm(pts - v, axis=1).min()
            assert near < 1.5e-3, f"{s['name']}: no corner within 1.5 mm of {v}, but {near:.4f}"
