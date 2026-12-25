"""Every driving key of the windowed app, pressed for real in the real loop."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pyarrow.parquet as pq
import pygame
import pytest
from app_rig import AUTO, POST, PRE, TELEOP, App, box_config, first_difference

from pwrdrive.config.models import RobotEntry
from pwrdrive.core.sim import WRIST_CMD_AUTO, WRIST_CMD_TOP
from pwrdrive.fakerobot.nt_server import FakeRobotNTServer
from pwrdrive.record.writer import ParquetRecorder
from pwrdrive.render.pipeline import RenderPipeline, RenderWorker

box = pytest.mark.build("box")
OPEN_CARPET = {"start_pose": (5.6, 7.3, 0.0)}
OUTSIDE_ZONE = pytest.mark.filterwarnings("ignore:.*outside its own blue ALLIANCE ZONE")
WRIST_BOTTOM, WRIST_MIDDLE, WRIST_TOP = 0.005, 0.100, 0.338
WRIST_SETTLED = 0.0139  # the arm stops anywhere inside the robot code's own tolerance
MANUAL_READY = "ball ready at the shooter \N{EM DASH} press the trigger (manual_fire is on)"
STRICT_MANUAL = {
    "match": {"strict_auto_lockout": True},
    "shooting": {"manual_fire": True},
}


def states(app, start, stop):
    return [t.state for t in app.ticks[start:stop]]


@box
@OUTSIDE_ZONE
def test_d_key_translates_and_a_wasd_diagonal_reaches_full_speed_on_both_axes():
    def script(app):
        yield 5
        for key in "dawds":
            app.mark(f"{key}{len(app.marks)}")
            app.down(ord(key))
            yield 30
            app.up(ord(key))
            yield 40

    singles = App().run(box_config(robot={"start_pose": (7.0, 5.0, 0.0)}), script)
    assert not singles.commands(0, 5).any()
    expected = {"d": (0, -3.5), "a": (0, 3.5), "w": (3.5, 0), "s": (-3.5, 0)}
    for mark, at in singles.marks.items():
        cmd = singles.commands(at, at + 30)
        assert (cmd == [*expected[mark[0]], 0]).all(), f"{mark[0]} commanded {cmd[0]}"
        assert not singles.commands(at + 30, at + 40).any()
    at = singles.marks["d0"]
    pose = [t.state.robot_pose[0] for t in singles.ticks]
    assert np.abs(pose[at - 1] - pose[0])[:2].max() < 0.01
    dx, dy, turned = pose[at + 29] - pose[at - 1]
    # The wheels start out pointing along x and roll about 0.35 m that way while they steer.
    assert dy < -0.5 and abs(dx) < 0.45 and abs(turned) < 0.01, f"D moved the robot {dx}, {dy}"
    vx, vy = singles.ticks[at + 29].state.robot_vel[0, :2]
    assert vy < -1.5 and abs(vx) < 0.6, f"D ended at {vx:.2f}, {vy:.2f} m/s"

    def diagonal(app):
        yield 5
        app.down(pygame.K_w, pygame.K_d)
        yield 105

    app = App().run(box_config(robot=OPEN_CARPET), diagonal)
    assert (app.commands(5, 110) == [3.5, -3.5, 0]).all()
    vx, vy = app.ticks[109].state.robot_vel[0, :2]
    # A command normalised to a 3.5 m/s disc would hold each axis at 2.47.
    assert vx > 3.0 and vy < -3.0, f"W+D reached {vx:.2f}, {vy:.2f} m/s"


@box
def test_q_e_left_right_rotate_with_the_right_sign():
    turns = [(pygame.K_q, 1), (pygame.K_e, -1), (pygame.K_LEFT, 1), (pygame.K_RIGHT, -1)]

    def script(app):
        yield 10
        for key, _ in turns:
            app.mark(str(key))
            app.down(key)
            yield 15
            app.up(key)
            yield 35

    app = App().run(box_config(), script)
    yaw = [float(t.state.robot_pose[0, 2]) for t in app.ticks]
    assert abs(yaw[9] - yaw[0]) < 0.001
    for key, sign in turns:
        at = app.marks[str(key)]
        name = pygame.key.name(key)
        cmd = app.commands(at, at + 15)
        assert np.allclose(cmd, [0, 0, sign * 7.605], atol=0.001), f"{name} commanded {cmd[0]}"
        assert not app.commands(at + 15, at + 35).any()
        turned = yaw[at + 34] - yaw[at - 1]
        assert 0.4 < sign * turned < 0.8, f"{name} turned the robot {turned:+.2f} rad"


@box
def test_space_second_press_unlatches_the_intake():
    def script(app):
        yield 60
        app.down(pygame.K_SPACE)
        yield 20
        app.up(pygame.K_SPACE)
        yield 40
        app.down(pygame.K_SPACE)
        yield 20
        app.up(pygame.K_SPACE)
        yield 60

    app = App().run(box_config(), script)
    on = [bool(t.controls.intake_active[0]) for t in app.ticks]
    assert not any(on[:60])
    assert all(on[60:80]), "holding SPACE must latch once, not flicker"
    assert all(on[80:120]), "the latch did not outlive the key"
    assert not any(on[120:140]), "the second press did not unlatch"
    assert not any(on[140:])
    down = [bool(t.state.robot_intake_down[0]) for t in app.ticks]
    assert not down[59] and down[119] and not down[199]


@pytest.mark.old_intake
@box
def test_x_held_emits_extake_events():
    def script(app):
        yield 5
        app.down(pygame.K_x)
        yield 3
        app.up(pygame.K_x)
        yield 40
        app.down(pygame.K_x)
        yield 12
        app.up(pygame.K_x)
        yield 5

    app = App().run(box_config(fuel={"preload": 3}), script)
    held = [int(t.state.robot_hopper[0]) for t in app.ticks]
    assert held[4] == 3
    assert app.kinds("EXTAKE", 0, 8) == [5]
    assert held[8:48] == [2] * 40, "a ball left the path with X released"
    assert app.kinds("EXTAKE", 8, 48) == []
    # One ball per 5 ticks while held.
    assert app.kinds("EXTAKE", 48) == [48, 53]
    assert held[-1] == 0
    assert not app.kinds("FIRED")


@box
def test_z_held_commands_wrist_top_and_release_returns_to_middle():
    def script(app):
        yield 100
        app.down(pygame.K_z)
        yield 160
        app.up(pygame.K_z)
        yield 110

    app = App().run(box_config(), script)
    cmd = [int(t.controls.wrist_cmd[0]) for t in app.ticks]
    u = [t.wrist_u for t in app.ticks]
    assert cmd[100:260] == [WRIST_CMD_TOP] * 160
    assert u[259] == pytest.approx(WRIST_TOP, abs=WRIST_SETTLED), "the wrist never got up"
    # The release sends AUTO, not MIDDLE; the sim resolves AUTO without intake to MIDDLE.
    assert cmd[:100] == [WRIST_CMD_AUTO] * 100 and cmd[260:] == [WRIST_CMD_AUTO] * 111
    assert u[-1] == pytest.approx(WRIST_MIDDLE, abs=WRIST_SETTLED)


@box
def test_no_keys_raise_the_wrist_from_bottom_to_middle_pinned():
    def script(app):
        yield 150

    app = App().run(box_config(), script)
    assert not app.commands().any()
    assert not any(t.controls.intake_active[0] for t in app.ticks)
    u = [t.wrist_u for t in app.ticks]
    assert u[0] == pytest.approx(WRIST_BOTTOM, abs=0.001)
    assert u[-1] == pytest.approx(WRIST_MIDDLE, abs=WRIST_SETTLED)
    assert app.ticks[0].state.robot_intake_down[0] and not app.ticks[-1].state.robot_intake_down[0]


@pytest.mark.old_intake
@box
def test_f_fires_a_held_ball_only_with_manual_fire_on():
    def tap_then_hold(app):
        yield 170
        yield from app.tap(pygame.K_f)
        yield 60
        app.down(pygame.K_f)
        yield 60

    manual = box_config(
        robot={"stores_balls": True}, fuel={"preload": 3}, shooting={"manual_fire": True}
    )
    app = App().run(manual, tap_then_hold, auto_start=True)
    assert ("HELD", ("manual",)) in app.ticks[169].events, "no ball was waiting for F"
    assert app.kinds("FIRED", 0, 170) == []
    assert app.kinds("FIRED", 170, 231) == [170], "one tap fires the one ball that waited"
    assert ("HELD", ("manual",)) in app.ticks[230].events, "the next ball must wait again"
    assert len(app.kinds("FIRED", 231)) == 2
    assert app.ticks[-1].state.robot_hopper[0] == 0

    def hold_f(app):
        yield 1
        app.down(pygame.K_f)
        yield 180

    def hands_off(app):
        yield 181

    auto_fire = box_config(fuel={"preload": 3})
    with_f = App().run(auto_fire, hold_f, auto_start=True)
    without = App().run(auto_fire, hands_off, auto_start=True)
    assert all(t.controls.shoot[0] for t in with_f.ticks[1:])
    assert not any(t.controls.shoot[0] for t in without.ticks)
    assert len(without.kinds("FIRED")) == 3, "auto fire must not need F"
    assert with_f.kinds("FIRED") == without.kinds("FIRED")
    assert first_difference(states(with_f, 0, None), states(without, 0, None)) is None


@box
def test_m_after_match_over_resets_and_restarts_and_mid_match_is_a_no_op():
    in_auto, in_teleop, compared, over = 300, 1200, 1250, 8151

    def script(app):
        for at in (in_auto, in_teleop):
            yield at - app.now
            yield from app.tap(pygame.K_m)
        yield over + 50 - app.now
        app.mark("restart")
        yield from app.tap(pygame.K_m)
        yield compared

    # One physics substep per tick instead of five: the match clock counts ticks, and 8,150 of
    # them have to pass.
    auton = RobotEntry(name="auton", alliance="blue", start_pose=(2.4, 2.0, 0.0))
    config = box_config(
        robot={"stores_balls": True},
        others=(auton,),
        fuel={"preload": 3, "pool_size": 12, "depot_count": 2},
        solver={"substeps": 1},
        shooting={"manual_fire": True},
    )
    config = config.model_copy(update={"seed": 7})
    app = App().run(config, script, auto_start=True, max_ticks=10_000)
    elapsed = [t.state.match.elapsed for t in app.ticks]
    enabled = [min(k, max(1000, k - 150)) for k in range(compared)]
    assert np.allclose(elapsed[:compared], np.array(enabled) * 0.02, atol=1e-6), (
        "M mid match moved the match clock"
    )
    assert app.match_states(in_auto - 1, in_auto + 1) == [AUTO] * 2
    assert app.match_states(in_teleop - 1, in_teleop + 1) == [TELEOP] * 2
    restart = app.marks["restart"]
    assert set(app.match_states(over, restart)) == {POST}

    assert len(app.resets) == 2, "only the press after the match resets"
    assert app.match_states(restart, restart + 1) == [AUTO]
    assert app.ticks[restart].state.tick == 1
    assert elapsed[restart] == 0
    assert app.ticks[restart - 1].overlay.shot_msg == MANUAL_READY
    assert app.ticks[restart].overlay.shot_msg is None, "the last match's shot message stayed"
    # The first match had M pressed twice, the second not at all: bit identical means those
    # presses did nothing, and that the restart uses the config seed and fresh autons.
    assert np.abs(app.ticks[in_auto].controls.chassis[1]).max() > 0.1, "the auton never ran"
    first, second = states(app, 0, compared), states(app, restart, restart + compared)
    assert first_difference(first, second) is None


@box
def test_r_key_resets_and_rearms_autons_and_shot_feedback():
    def script(app):
        yield 5
        yield from app.tap(pygame.K_m)
        yield 160
        app.mark("r")
        yield from app.tap(pygame.K_r)
        yield 4
        yield from app.tap(pygame.K_m)
        yield 160

    loose = {"preload": 3, "pool_size": 30, "depot_count": 6}
    config = box_config(robot={"stores_balls": True}, fuel=loose, **STRICT_MANUAL)
    config = config.model_copy(update={"seed": 7})
    app = App().run(config, script)
    r = app.marks["r"]
    other_seed = App().run(config.model_copy(update={"seed": 8}), lambda _: iter([1]))
    assert not np.array_equal(other_seed.resets[0].fuel_pos, app.resets[0].fuel_pos), (
        "the seed does not show in the staging, so this test could not see a wrong one"
    )

    assert app.match_states(r - 1, r) == [AUTO]
    assert app.match_states(r, r + 5) == [PRE] * 5
    assert app.ticks[r].state.tick == 1
    assert first_difference(app.resets[:1], app.resets[1:]) is None, "R used another seed"

    assert app.ticks[r - 1].overlay.shot_msg == MANUAL_READY
    assert app.ticks[r].overlay.shot_msg is None, "R kept the last run's shot message"

    first, second = app.commands(0, r), app.commands(r, 2 * r)
    assert np.abs(first[60:, 1]).max() > 0.5, "the auton never left its starting state"
    assert np.array_equal(first, second), "the auton did not start over after R"
    assert first_difference(states(app, 0, r), states(app, r, 2 * r)) is None


@box
def test_r_leaves_the_intake_latched_pinned():
    # Design P1 (SPEC Appendix B) makes R clear the latch; this pins what the base does.
    def script(app):
        yield 5
        yield from app.tap(pygame.K_SPACE)
        yield 20
        app.mark("r")
        yield from app.tap(pygame.K_r)
        yield 30
        yield from app.tap(pygame.K_SPACE)
        yield 5

    app = App().run(box_config(), script)
    r = app.marks["r"]
    on = [bool(t.controls.intake_active[0]) for t in app.ticks]
    assert not any(on[:5]) and all(on[5:r])
    assert app.ticks[r].state.tick == 1 and len(app.resets) == 2
    assert on[r : r + 31] == [True] * 31, "R cleared the latch"
    assert not any(on[r + 31 :])


@box
def test_r_does_not_reapply_launch_auto_start():
    def script(app):
        yield 20
        app.mark("r")
        yield from app.tap(pygame.K_r)
        yield 100
        app.mark("m")
        yield from app.tap(pygame.K_m)
        yield 5

    app = App().run(box_config(), script, auto_start=True)
    r, m = app.marks["r"], app.marks["m"]
    assert app.match_states(0, r) == [AUTO] * r
    assert app.match_states(r, m) == [PRE] * (m - r)
    assert set(app.match_states(m)) == {AUTO}


@pytest.mark.build("cad")
def test_c_key_toggles_panel_resizes_window_and_toasts_when_feeds_unavailable():
    td, panel_w, height = 480, 320, 270
    dark = (6, 7, 10)

    def panel_painted():
        column = pygame.surfarray.array3d(pygame.display.get_surface())[td:]
        return column.size > 0 and column.max() > 60 and (column != dark).any()

    def script(app):
        yield from app.tap(pygame.K_j)
        deadline = time.monotonic() + 60
        while not panel_painted():
            assert time.monotonic() < deadline, "no camera feed was ever drawn in the panel"
            time.sleep(0.02)
            yield 1
        for name in ("closed", "opened"):
            app.mark(name)
            yield from app.tap(pygame.K_c)
            yield 5

    cad = {"meshes": True, "width": td, "height": height, "feed_panel_width": panel_w}
    app = App().run(box_config(render=cad), script, max_ticks=5000)
    closed, opened = app.marks["closed"], app.marks["opened"]
    windows = [t.window for t in app.ticks]
    assert set(windows[:closed]) == {(td + panel_w, height)}
    assert set(windows[closed:opened]) == {(td, height)}, "C closed the panel, not its column"
    assert set(windows[opened:]) == {(td + panel_w, height)}
    assert not any(t.overlay.toasts for t in app.ticks)

    def driver_view(app):
        yield 5
        yield from app.tap(pygame.K_c)
        yield 5

    app = App().run(box_config(render=cad), driver_view, view="driver")
    toasts = [t.overlay.toasts for t in app.ticks]
    assert toasts[:5] == [()] * 5
    assert set(toasts[5:]) == {("no feed panel in the driver view (run with --view topdown)",)}
    assert {t.window for t in app.ticks} == {(td, height)}


@box
@pytest.mark.parametrize(
    ("view", "reason"),
    [
        ("topdown", "no camera feeds: run `make assets` to build CAD meshes"),
        ("driver", "no feed panel in the driver view (run with --view topdown)"),
    ],
)
def test_c_without_feeds_toasts_the_reason_and_leaves_the_window_alone(view, reason):
    def script(app):
        yield from app.tap(pygame.K_j)
        yield 10
        app.mark("c")
        yield from app.tap(pygame.K_c)
        yield 230

    app = App().run(box_config(), script, view=view)
    c = app.marks["c"]
    toasts = [t.overlay.toasts for t in app.ticks]
    assert set(toasts[:c]) == {()}, "no toast before C"
    assert set(toasts[c : c + 199]) == {(reason,)}
    assert toasts[-1] == (), "a toast lasts 4 s, 200 ticks"
    assert {t.window for t in app.ticks} == {(320, 180)}


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@box
@pytest.mark.parametrize("how", ["esc", "window close"])
def test_esc_ends_the_loop_and_shuts_down_recorder_nt_workers_pygame_in_order(
    how, tmp_path, monkeypatch
):
    path, port = tmp_path / "session.parquet", free_port()
    log: list[tuple] = []

    def rows():
        try:
            return pq.read_table(path).num_rows
        except (OSError, ValueError):
            return None

    def port_free():
        with socket.socket() as s:
            try:
                s.bind(("", port))
            except OSError:
                return False
        return True

    def look(stage):
        workers = sum(isinstance(t, RenderWorker) for t in threading.enumerate())
        header = path.with_suffix(".header.json").exists()
        log.append((stage, rows(), header, port_free(), workers, pygame.display.get_init()))

    def watch(owner, name, stage):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            real(*args, **kwargs)
            look(stage)

        monkeypatch.setattr(owner, name, call)

    watch(ParquetRecorder, "close", "recorder")
    watch(FakeRobotNTServer, "close", "nt")
    watch(RenderPipeline, "close", "workers")
    watch(pygame, "quit", "pygame")

    def script(app):
        yield 5
        yield from app.tap(pygame.K_j)
        yield 40
        look("running")
        app.mark("end")
        if how == "esc":
            app.down(pygame.K_ESCAPE)
        else:
            pygame.event.post(pygame.event.Event(pygame.QUIT))
        yield 50

    app = App().run(box_config(), script, record_path=path, nt=True, nt_port=port)
    n = len(app.ticks)
    assert app.marks.get("end") == 46, "another key ended the loop"
    assert n == 47, f"{how} must end the loop with the iteration that reads it"
    assert log == [
        ("running", None, False, False, 1, True),
        ("recorder", n, True, False, 1, True),
        ("nt", n, True, True, 1, True),
        ("workers", n, True, True, 0, True),
        ("pygame", n, True, True, 0, False),
    ]
