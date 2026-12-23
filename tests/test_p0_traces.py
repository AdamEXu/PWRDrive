"""The simulator against the traces recorded from a22e8e9 (scripts/capture_p0_traces.py).

Equal means equal in every bit. A test with ``until_f_split`` or ``until_f_phase`` in its name pins
a defect: the commit that lands the fix replaces it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import capture_p0_traces as p0  # noqa: E402

BOX = pytest.mark.build("box")
CAD = pytest.mark.build("cad")
BOTH = pytest.mark.build("box", "cad")


@pytest.fixture(autouse=True)
def at_the_repo_root(monkeypatch):
    """The legacy recordings name their field file relative to it."""
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


@pytest.fixture(scope="module")
def recorded(p0_fixture):
    def read(fixture_id: str, prefix: str = "") -> tuple[dict[str, np.ndarray], dict]:
        folder = p0_fixture(fixture_id)
        with np.load(folder / "trace.npz") as npz:
            names = [n for n in npz.files if n.startswith(prefix)]
            arrays = {n.removeprefix(prefix): npz[n] for n in names}
        assert arrays, f"{fixture_id} holds nothing under {prefix!r}"
        return arrays, json.loads((folder / "about.json").read_text())

    return read


def assert_equal_traces(live: dict[str, np.ndarray], kept: dict[str, np.ndarray], build: str):
    assert live.keys() == kept.keys()
    first = {n: p0.first_difference(kept[n], live[n]) for n in kept}
    wrong = sorted((t, n) for n, t in first.items() if t is not None)
    assert not wrong, f"the {build} build left the trace of a22e8e9 at (tick, value): {wrong}"


# --- what is under the wheels ---------------------------------------------------------------


@pytest.fixture(scope="module")
def crest_and_pile():
    (case,) = p0.load_cases("crest_and_pile").values()
    return case


@pytest.fixture(scope="module")
def box_rays(crest_and_pile):
    return p0.play_with_rays(crest_and_pile, "box")


@pytest.fixture(scope="module")
def cad_rays(crest_and_pile):
    return p0.play_with_rays(crest_and_pile, "cad")


def standing(trace) -> tuple[np.ndarray, np.ndarray]:
    """Ticks with robot 0 at rest on the bump's crest, and with robot 1 up on the balls."""
    pose, z = trace["pose"], trace["z"]
    speed = np.linalg.norm(trace["vel"][:, 0, :2], axis=1)
    crest = (np.abs(pose[:, 0, 0] - 4.6256) < 0.05) & (z[:, 0] > 0.35) & (speed < 0.05)
    # 2 cm above the 0.248 m at which it rides on carpet, and no longer falling.
    pile = (z[:, 1] > 0.268) & (np.abs(trace["vel"][:, 1, 2]) < 0.1)
    assert crest.sum() > 50 and pile.sum() > 50, (crest.sum(), pile.sum())
    return crest, pile


@BOX
def test_box_wheel_rays_equal_the_recorded_ones(box_rays, recorded):
    trace, names = box_rays
    kept, _ = recorded("RAYHIT-BOX-V1")
    assert_equal_traces(trace.arrays() | {"geom_names": np.array(names)}, kept, "box")


@BOX
def test_box_support_drops_where_a_wheel_hangs_on_the_crest_and_on_the_balls(box_rays):
    trace, names = box_rays
    crest, pile = standing(trace)
    support = trace["support"]
    assert (np.sort(support[crest, 0]) == [0, 0, 1, 1]).all(axis=1).mean() > 0.95
    assert (support[pile, 1].min(axis=1) == 0).all()
    assert set(names) >= {"carpet", "bump_blue_low_crest"}
    assert not [n for n in names if "mesh" in n or n.startswith("robot")]


@CAD
def test_cad_wheel_rays_equal_the_recorded_ones_until_f_split(cad_rays, recorded):
    trace, names = cad_rays
    kept, _ = recorded("RAYHIT-CAD-V1")
    assert_equal_traces(trace.arrays() | {"geom_names": np.array(names)}, kept, "CAD")


@CAD
def test_cad_support_stays_full_on_the_crest_and_on_the_balls_until_f_split(cad_rays):
    trace, names = cad_rays
    standing(trace)
    hits = np.array(names)[trace["ray_geom"]]
    for robot in (0, 1):
        own = np.char.startswith(hits[:, robot], f"robot{robot}_mesh_chassis")
        assert own.all(), f"robot {robot}: {(~own).sum()} rays got past its drawn chassis"
    assert (trace["support"] == 1.0).all(), "a wheel lost support although the rays see no ground"


@CAD
def test_no_cad_wheel_ray_ends_on_a_drawn_mesh(cad_rays):
    trace, names = cad_rays
    standing(trace)
    drawn = np.char.find(np.array(names)[trace["ray_geom"]], "_mesh_") >= 0
    assert not drawn.any(), f"{drawn.sum()} of {drawn.size} wheel rays end on a drawn mesh"


# --- the AUTO lockout -----------------------------------------------------------------------

LOCKOUT = p0.load_cases("p0_lockout_strict")


def held_in_auto(trace) -> list[int]:
    auto = trace["match_state"] == 1
    assert auto.sum() >= 250, "the match never ran its AUTO"
    return np.flatnonzero(auto & (trace["applied"][:, 0, 0] == 2.5)).tolist()


@BOX
@pytest.mark.parametrize(
    "case, leaked",
    [("strict", [50, 51]), ("strict_no_auton", [50]), ("strict_from_reset", [1])],
    ids=["strict", "strict_no_auton", "strict_from_reset"],
)
def test_the_strict_lockout_leaks_the_recorded_commands_until_f_phase(case, leaked, recorded):
    trace = p0.play_lockout(LOCKOUT[case])
    assert held_in_auto(trace) == leaked
    kept, _ = recorded("LOCKOUT-STRICT-V1", f"{case}/")
    assert_equal_traces(trace.arrays(), kept, "box")


@BOX
def test_the_driver_has_the_robot_again_when_the_strict_auto_is_over():
    trace = p0.play_lockout(LOCKOUT["strict"])
    teleop = np.flatnonzero(trace["match_state"] == 2)
    assert teleop[0] == 1050
    applied = trace["applied"][:, 0, 0]
    assert (applied[52:1050] != 2.5).all() and (applied[1052:] == 2.5).all()


@BOX
def test_without_the_lockout_the_driver_keeps_the_robot_through_auto(recorded):
    trace = p0.play_lockout(LOCKOUT["sandbox"])
    assert held_in_auto(trace) == list(range(50, 300))
    assert trace["pose"][-1, 0, 0] - trace["pose"][50, 0, 0] > 10
    kept, _ = recorded("LOCKOUT-STRICT-V1", "sandbox/")
    assert_equal_traces(trace.arrays(), kept, "box")


@BOX
def test_no_held_command_is_applied_in_a_strict_auto():
    leaked = held_in_auto(p0.play_lockout(LOCKOUT["strict"], ticks=300))
    assert not leaked, f"2.5 m/s of the driver applied on AUTO ticks {leaked}"


# --- old recordings -------------------------------------------------------------------------


def table(path: Path) -> dict:
    return pq.read_table(path).to_pydict()


@BOX
def test_the_old_box_recording_holds_a_shot_a_capture_and_a_hit_and_resimulates(p0_fixture):
    from pwrdrive.record.reader import SessionReader

    session = p0_fixture("REC-LEGACY-BOX-V1") / "session.parquet"
    reader = SessionReader(session)
    kinds = {e.kind: e for e in reversed(reader.events)}
    assert (kinds["FIRED"].tick, kinds["CAPTURE"].tick) == (65, 87)
    assert kinds["INTAKE_IMPACT"].payload[:2] == (1, 2) and kinds["INTAKE_IMPACT"].tick == 205
    assert (
        reader.header.git_sha.startswith("a22e8e9") and not reader.header.config["render"]["meshes"]
    )
    last = reader.state_at(reader.num_ticks - 1)
    assert last.robot_intake_impacts.tolist() == [0, 1, 0]
    result = p0.resimulate(session, "box")
    assert (result["ticks"], result["ticks_that_differ"]) == (320, 0), result


@BOX
def test_a_box_recording_made_now_equals_the_old_one(tmp_path, p0_fixture):
    old = p0_fixture("REC-LEGACY-BOX-V1")
    p0.record_session(tmp_path, "box")
    for name in ("session.parquet", "session.events.parquet"):
        was, now = table(old / name), table(tmp_path / name)
        assert was.keys() == now.keys() and len(next(iter(was.values()))) > 10
        assert [k for k in was if was[k] != now[k]] == [], name
    was, now = (json.loads((d / "session.header.json").read_text()) for d in (old, tmp_path))
    for key in ("mjcf_model_hash", "seed", "match_start_tick", "recorded_ticks", "dropped_ticks",
                "recording_schema", "state_schema", "rng_stream_doc_version"):  # fmt: skip
        assert now[key] == was[key], key
    params = now["config"]["robot_params"]
    assert {k: params[k] for k in was["config"]["robot_params"]} == was["config"]["robot_params"]
    assert now["config"] | {"robot_params": 0} == was["config"] | {"robot_params": 0}


@BOX
def test_the_old_cad_recording_leaves_its_track_at_tick_0_on_the_box_build(recorded, p0_fixture):
    _, about = recorded("REC-LEGACY-CAD-V1")
    result = p0.resimulate(p0_fixture("REC-LEGACY-CAD-V1") / "session.parquet", "box")
    assert result == about["resimulated"]["on the box build"]
    assert result["first_tick_that_differs"] == 0 and result["ticks_that_differ"] == 320
    assert result["largest_position_m"] == pytest.approx(0.2872, abs=1e-4)
    assert result["largest_speed_mps"] == pytest.approx(1.1219, abs=1e-4)


@CAD
def test_the_old_cad_recording_resimulates_on_the_cad_build_until_f_split(p0_fixture):
    result = p0.resimulate(p0_fixture("REC-LEGACY-CAD-V1") / "session.parquet", "cad")
    assert (result["ticks"], result["ticks_that_differ"]) == (320, 0), result


# --- what an enabled robot does -------------------------------------------------------------

ENABLED = p0.load_cases("p0_enable_controls")


@BOX
@pytest.mark.parametrize(
    "case, fired, captured, extaked, metres",
    [
        ("fire", [65, 88, 111], [], [], (0.0, 0.001)),
        ("drive", [65, 103, 126], [], [], (13.0, 14.0)),
        ("capture", [162, 185], [55, 57], [], (0.8, 0.9)),
        ("extake", [], [], [0, 5, 10], (0.0, 0.01)),
    ],
    ids=["fire", "drive", "capture", "extake"],
)
def test_an_enabled_robot_repeats_its_control_trace(
    case, fired, captured, extaked, metres, recorded
):
    trace = p0.play_enabled(ENABLED[case])
    events = [trace.when(kind) for kind in ("FIRED", "CAPTURE", "EXTAKE")]
    assert events == [fired, captured, extaked]
    travelled = np.linalg.norm(np.diff(trace["pose"][:, 0, :2], axis=0), axis=1).sum()
    assert metres[0] <= travelled <= metres[1], f"{travelled:.4f} m"
    kept, about = recorded("EN-CONTROLS-V1", f"{case}/")
    assert_equal_traces(trace.arrays(), kept, "box")
    assert trace.events == about["cases"][case]["events"]


@BOX
def test_the_capture_control_stops_driving_with_the_first_ball_0_1_m_from_the_roller():
    trace = p0.play_enabled(ENABLED["capture"], ticks=60)
    sent = np.flatnonzero(trace["sent_chassis"][:, 0, 0])
    assert trace["ball_to_mouth"][sent[-1]] == pytest.approx(0.1, abs=0.005)


# --- bump crossings -------------------------------------------------------------------------

BUMP = p0.load_cases("p0_bump_outcomes")


@BOX
@pytest.mark.parametrize(
    "case, commanded, outcome",
    [
        ("top_0p5", 0.5, ("STRANDED", 246)),
        ("top_1p0", 1.0, ("CROSSED", 176)),
        ("top_2p0", 2.0, ("CROSSED", 94)),
        ("top_3p5", 3.5, ("CROSSED", 79)),
        ("bottom_1p0", 1.0, ("CROSSED", 181)),
        ("bottom_3p5", 3.5, ("CROSSED", 82)),
    ],
    ids=["top_0p5", "top_1p0", "top_2p0", "top_3p5", "bottom_1p0", "bottom_3p5"],
)
def test_a_bump_crossing_ends_as_recorded(case, commanded, outcome, recorded):
    kept, about = recorded("BUMP-OUTCOMES-V1", f"{case}/")
    stimulus = about["cases"][case]["controls"]
    trace = p0.play_bump(BUMP[case], stimulus)
    assert p0.bump_outcome(trace) == outcome
    applied = trace["applied"][10 : outcome[1], 0]
    # One step of a 16 bit axis is 0.0001 m/s.
    assert np.abs(applied - [commanded, 0, 0]).max() < 1e-4
    top = case.startswith("top")
    assert trace["wrist"][60:, 0].min() > 0.175 if top else trace["wrist"].max() < 0.01
    assert_equal_traces(trace.arrays(), kept, "box")


def test_the_flightstick_still_turns_the_stored_reports_into_the_stored_controls(p0_fixture):
    about = json.loads((p0_fixture("BUMP-OUTCOMES-V1") / "about.json").read_text())["cases"]
    assert p0.bump_stimuli() == {case: about[case]["controls"] for case in BUMP}
    assert {c: (BUMP[c].extra["axes"], BUMP[c].extra["buttons"]) for c in BUMP} == {
        c: (about[c]["axes"], about[c]["buttons"]) for c in BUMP
    }


# --- pictures -------------------------------------------------------------------------------

FRAMES = p0.load_cases("p0_cad_frames")


@pytest.fixture(scope="module", params=FRAMES)
def cad_scene(request):
    case = FRAMES[request.param]
    sim = case.sim("cad")
    sim.reset(sim.config.seed)
    return case, sim


def pose_scene(sim, state) -> None:
    import mujoco

    width = {0: 7, 1: 4, 2: 1, 3: 1}
    for name, kind, value in zip(
        state["joint_names"], state["joint_type"], state["joint_qpos"], strict=True
    ):
        a = sim.model.joint(str(name)).qposadr[0]
        sim._data.qpos[a : a + width[int(kind)]] = value[: width[int(kind)]]
    mujoco.mj_forward(sim.model, sim._data)


def pixels_off(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    gap = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
    return int(gap.max()), float((gap > 0).mean())


@CAD
def test_the_recorded_states_still_make_the_recorded_pictures(cad_scene, p0_fixture):
    from PIL import Image

    folder = p0_fixture("CADFRAMES-V1")
    case, sim = cad_scene
    for tick in case.extra["frames"]:
        with np.load(folder / f"{case.id}_{tick}.state.npz") as state:
            pose_scene(sim, state)
            turret = float(state["turret"][0])
        views = p0.render_views(sim)
        assert len(views) == 6
        for view, rgb in views.items():
            kept = np.asarray(Image.open(folder / f"{case.id}_{tick}.{view}.png"))
            assert kept.std() > 5, f"{view} is one flat colour"
            worst, share = pixels_off(rgb, kept)
            # A-SPLIT-4's bound: the GL does not repeat every last pixel.
            assert worst <= 2 and share <= 1e-4, f"{case.id}_{tick} {view}: {worst}, {share:.2%}"
        kept = np.asarray(Image.open(folder / f"{case.id}_{tick}.topdown.png"))
        a = sim.model.joint("robot0_turret_joint").qposadr[0]
        assert sim._data.qpos[a] == pytest.approx(-turret, abs=1e-9)
        sim._data.qpos[a] += 0.1
        sim._data.qvel[:] = 0
        worst, share = pixels_off(turned_view(sim), kept)
        assert worst > 2 and share * kept.shape[0] * kept.shape[1] > 100, (worst, share)


def turned_view(sim) -> np.ndarray:
    import mujoco

    mujoco.mj_forward(sim.model, sim._data)
    return p0.render_views(sim)["topdown"]


@CAD
def test_a_cad_session_reaches_the_recorded_states_until_f_split(cad_scene, p0_fixture):
    folder = p0_fixture("CADFRAMES-V1")
    case, sim = cad_scene
    reached = {}

    def each(sim, trace) -> None:
        if (tick := len(trace.columns["pose"])) in case.extra["frames"]:
            reached[tick] = p0.scene_state(sim)

    p0.play(case, "cad", sim=sim, each=each)
    assert list(reached) == case.extra["frames"]
    for tick, state in reached.items():
        with np.load(folder / f"{case.id}_{tick}.state.npz") as kept:
            assert state.keys() == set(kept.files)
            wrong = [k for k in kept.files if np.asarray(state[k]).tobytes() != kept[k].tobytes()]
            assert not wrong, f"{case.id} after {tick} ticks: {wrong}"


# --- box against CAD ------------------------------------------------------------------------

DELTA = p0.load_cases("p0_boxcad_delta")


@pytest.fixture(scope="module", params=DELTA)
def both_builds(request):
    case = DELTA[request.param]
    return case.id, {name: p0.play_build(case, name) for name in ("box", "cad")}


# Position in m, speed in m/s, yaw in rad, each the largest over the run.
LARGEST = {
    "full_throttle": (0.5086, 0.9160, 0.0422),
    "full_throttle_no_balls": (0.2113, 0.5672, 0.0),
    "crawl_onto_the_crest": (0.0131, 0.0512, 0.0),
    "turning_over_the_bump": (0.3489, 0.7527, 0.2292),
    "open_carpet": (0.0144, 0.0178, 0.0017),
}


@BOTH
def test_the_builds_drive_apart_by_the_recorded_amounts_until_f_split(both_builds, recorded):
    case, runs = both_builds
    for build, run in runs.items():
        kept, _ = recorded("BOXCAD-DELTA-V1", f"{case}/{build}/")
        mine = {k: run[k] for k in ("pose", "z", "vel", "state_digest")}
        assert_equal_traces(mine, {k: kept[k] for k in mine}, build)
    gap = [float(v.max()) for v in p0.apart(runs["box"], runs["cad"]).values()]
    assert gap == pytest.approx(LARGEST[case], abs=1e-4)
    assert p0.first_difference(runs["box"]["state_digest"], runs["cad"]["state_digest"]) == 0


@BOTH
@pytest.mark.parametrize("both_builds", ["full_throttle_no_balls"], indirect=True)
def test_a_cad_session_is_the_box_session(both_builds):
    _, runs = both_builds
    assert runs["box"]["pose"][-1, 0, 0] > 10, "the robot never got over the bump"
    first = p0.first_difference(runs["box"]["state_digest"], runs["cad"]["state_digest"])
    gap = p0.apart(runs["box"], runs["cad"])["position_m"].max()
    assert first is None, f"the builds part at tick {first} and end up {gap:.4f} m apart"


@BOTH
def test_the_rays_and_the_forward_pass_are_the_whole_difference_until_f_split(recorded):
    case = DELTA["full_throttle_no_balls"]
    box = p0.play_build(case, "box")
    left = {}
    for name in list(p0.BUILDS)[2:]:
        run = p0.play_build(case, name)
        kept, _ = recorded("BOXCAD-DELTA-V1", f"{case.id}/{name}/")
        assert_equal_traces({"pose": run["pose"]}, {"pose": kept["pose"]}, name)
        left[name] = float(p0.apart(box, run)["position_m"].max())
    assert left["cad, rays on colliders only"] == pytest.approx(0.0217, abs=1e-4)
    assert left["cad, no forward pass"] == pytest.approx(0.1841, abs=1e-4)
    assert 0 < left["cad, neither"] < 1e-5
