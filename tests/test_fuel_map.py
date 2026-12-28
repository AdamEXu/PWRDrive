import math
import subprocess
import sys

import numpy as np
import pytest

from pwrdrive.fuel_map import geometry as geo
from pwrdrive.fuel_map.config import field_bumps, field_occluders, load, ride
from pwrdrive.fuel_map.fast import CLEAN, FastFuelMap
from pwrdrive.fuel_map.real import FuelMapper, yellow_mask
from pwrdrive.jit_cache import nb

FUEL, CARPET = (238, 203, 31), (162, 161, 156)
FLAT = (8.0, 4.0, 0.4, 0.0, 0.0, 0.0)
FINE = load().but(memory_cell=0.05)


def frame(cam, pose):
    m, o = np.empty((3, 3)), np.empty(3)
    geo.camera_frame(cam, np.array(pose, dtype=float), m, o)
    return m, o


def picture(cam, pose, balls):
    m, o = frame(cam, pose)
    w, h = int(cam[geo.C_W]), int(cam[geo.C_H])
    img = np.full((h, w, 3), CARPET, np.uint8)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    ray = np.stack([u - cam[geo.C_CX], v - cam[geo.C_CY], np.full(u.shape, cam[geo.C_F])], -1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    for b in balls:
        c = m.T @ (np.asarray(b) - o)
        if c[2] > 0.1:
            img[(ray @ c) ** 2 >= c @ c - geo.BALL_R**2] = FUEL
    img[:, : int(cam[geo.C_U0])] = CARPET
    return img


def centre(heat, cell):
    iy, ix = np.indices(heat.shape)
    return np.array([(heat * (ix + 0.5)).sum(), (heat * (iy + 0.5)).sum()]) * cell / heat.sum()


def ahead(cam, pose, distance, side=0.0):
    m, o = frame(cam, pose)
    f = m[:2, 2] / np.hypot(*m[:2, 2])
    return np.array([*(o[:2] + distance * f + side * np.array([f[1], -f[0]])), geo.BALL_R])


def world(cfg, n=1, balls=1, robots=1, limits=CLEAN, **more):
    return FastFuelMap(cfg, n, balls=balls, robots=robots, limits=limits, **more)


def seen_at(cfg, looked, xy):
    return looked[int(xy[1] / cfg.memory_cell), int(xy[0] / cfg.memory_cell)] > 0


def test_mounts_and_lens_are_those_of_the_repo():
    from pwrdrive.perception.calibration import ar0234_calib
    from pwrdrive.render.cameras import MOUNT_STATUS, ar0234_mounts

    cfg = load(use=("front_left", "front_right", "rear_left", "rear_right", "rear_left_out"))
    calib = ar0234_calib((960, 600))
    for name, row in zip(cfg.names, cfg.cameras, strict=True):
        m = ar0234_mounts()[name]
        turn = (row[geo.C_YAW] - m.yaw + math.pi) % (2 * math.pi) - math.pi
        assert np.allclose(row[:3], (m.x, m.y, m.z)) and abs(turn) < 1e-9 and m.pitch == 0.0
        assert row[geo.C_F] == pytest.approx(calib[name].K[0, 0], abs=0.01)
        assert row[geo.C_CX] == calib[name].K[0, 2] and row[geo.C_CY] == calib[name].K[1, 2]
    assert all(MOUNT_STATUS[n] == "AS_BUILT" for n in load().names)


def test_axes_point_the_way_the_robot_and_camera_do():
    cam = load().cameras[0].copy()
    cam[geo.C_YAW] = 0.0
    m, _ = frame(cam, (0, 0, 0, 0, 0, 0))
    assert np.allclose(m.T, [(0, -1, 0), (0, 0, -1), (1, 0, 0)])
    assert frame(cam, (0, 0, 0, 0.2, 0, 0))[0][2, 2] < 0
    assert frame(cam, (0, 0, 0, 0, 0.2, 0))[0][2, 0] < 0
    cam[geo.C_PITCH] = 0.2
    assert frame(cam, (0, 0, 0, 0, 0, 0))[0][2, 2] < 0


@pytest.mark.parametrize("pose", [FLAT, (8, 4, -2.0, 0.2, -0.1, 0.1)])
def test_a_floor_point_survives_the_way_through_the_image(pose):
    for cam in load().cameras:
        m, o = frame(cam, pose)
        p = ahead(cam, pose, 2.5, 0.6)
        a, b, d = geo.to_camera(m, o, *p)
        t = geo.to_plane(m, o, a / d, b / d, p[2])
        assert np.allclose(o + t * m @ np.array([a / d, b / d, 1.0]), p)


def test_distortion_is_undone():
    cam = load().cameras[0].copy()
    cam[geo.C_K1 : geo.C_K3 + 1] = (0.053, -0.0946, 0.0003, 0.0001, 0.0308)
    x, y = 0.5, 0.3
    r2 = x * x + y * y
    radial = 1 + r2 * (0.053 + r2 * (-0.0946 + r2 * 0.0308))
    xd = x * radial + 2 * 0.0003 * x * y + 0.0001 * (r2 + 2 * x * x)
    yd = y * radial + 0.0003 * (r2 + 2 * y * y) + 2 * 0.0001 * x * y
    f = cam[geo.C_F]
    got = geo.undistort(cam, xd * f + cam[geo.C_CX], yd * f + cam[geo.C_CY])
    assert np.allclose(got, (x, y), atol=1e-5)


@pytest.mark.parametrize("distance", [1.0, 2.0, 4.0, 5.5])
@pytest.mark.parametrize("pose", [FLAT, (8, 4, 0.4, 0.12, 0.08, 0.1)])
def test_a_ball_lands_where_it_lies_and_counts_as_one(distance, pose):
    cfg = FINE.but(field=(16.0, 16.0))
    pose = np.array([8.0, 8.0, *pose[2:]])
    mapper = FuelMapper(cfg)
    for name, cam in zip(cfg.names, cfg.cameras, strict=True):
        ball = ahead(cam, pose, distance, 0.1 * distance)
        heat, _ = mapper.measure(name, picture(cam, pose, [ball]), pose)
        if heat.sum() == 0:
            m, o = frame(cam, pose)
            a, b, d = geo.to_camera(m, o, *ball)
            assert abs(b / d) * cam[geo.C_F] > 0.4 * cam[geo.C_H]
            continue
        cut = picture(cam, pose, [ball])[-1].min() == FUEL[2]
        off = np.hypot(*(centre(heat, 0.05) - ball[:2]))
        assert off < (0.06 if cut else 0.02 + 0.012 * distance)
        assert heat.sum() == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("height, balls", [(0.15, 1.2), (0.3, 20.0)])
def test_a_ball_in_the_air_lands_too_far_away_and_a_high_one_reads_as_a_pile(height, balls):
    cfg, pose = FINE, np.array(FLAT)
    ball = ahead(cfg.cameras[1], pose, 1.5)
    ball[2] = height
    heat, _ = FuelMapper(cfg).measure("front_right", picture(cfg.cameras[1], pose, [ball]), pose)
    _, o = frame(cfg.cameras[1], pose)
    far = np.hypot(*(centre(heat, 0.05) - o[:2]))
    assert far == pytest.approx(1.5 * (o[2] - 0.075) / (o[2] - height), rel=0.2)
    assert heat.sum() == pytest.approx(balls, rel=0.15)


def test_colour_rule_on_colours_measured_in_real_footage():
    cfg = load()
    fuel = [(238, 203, 31), (209, 184, 30), (207, 178, 18), (239, 210, 43)]
    other = [(94, 62, 12), (230, 209, 121), (162, 161, 156), (220, 120, 40), (60, 200, 60)]
    assert yellow_mask(np.array([fuel], np.uint8), cfg).all()
    assert not yellow_mask(np.array([other], np.uint8), cfg).any()


def test_yellow_on_the_robot_itself_is_left_out():
    cfg = load()
    img = np.full((600, 960, 3), CARPET, np.uint8)
    img[400:430, 60:120] = FUEL
    for name, found in (("rear_left", False), ("rear_right", True)):
        assert (FuelMapper(cfg).measure(name, img, np.array(FLAT))[0].sum() > 0) == found


def test_floor_is_seen_only_inside_the_image_and_range():
    cfg, pose = load(), np.array(FLAT)
    blank = picture(cfg.cameras[1], pose, [])
    _, looked = FuelMapper(cfg).measure("front_right", blank, pose)
    cam = cfg.cameras[1]
    assert seen_at(cfg, looked, ahead(cam, pose, 2.0))
    assert not seen_at(cfg, looked, ahead(cam, pose, 0.4))
    assert not seen_at(cfg, looked, ahead(cam, pose, -1.0))
    assert not seen_at(cfg, looked, ahead(cam, pose, 2.0, 2.4))
    assert not seen_at(cfg, looked, pose[:2] + 2.0 * np.array([math.cos(0.4), math.sin(0.4)]))


@pytest.mark.parametrize("height, behind, beyond", [(1.0, False, False), (0.15, False, True)])
def test_a_wall_hides_all_the_floor_behind_and_a_low_one_only_the_near_part(height, behind, beyond):
    cfg, pose = load(), np.array(FLAT)
    cam = cfg.cameras[1]
    at = ahead(cam, pose, 1.5)
    box = np.array([[at[0], at[1], 0.05, 1.5, pose[2] + cam[geo.C_YAW], height]])
    blank = picture(cam, pose, [])
    _, looked = FuelMapper(cfg, box).measure("front_right", blank, pose)
    assert seen_at(cfg, looked, ahead(cam, pose, 1.1))
    assert seen_at(cfg, looked, ahead(cam, pose, 1.75)) == behind
    assert seen_at(cfg, looked, ahead(cam, pose, 3.6)) == beyond


def test_empty_and_unseen_differ_and_a_robot_in_the_way_is_not_empty_floor():
    cfg, pose = load().but(axes="robot"), np.array(FLAT)
    cam = cfg.cameras[1]
    at = ahead(cam, pose, 1.6)
    behind = ahead(cam, pose, 3.0)
    robot = np.array([[at[0], at[1], 0.4572, 0.4572, 0.0, 0.5]])
    known = []
    for robots in (robot[:0], robot):
        m = FuelMapper(cfg)
        m.push_pose(0.0, *FLAT)
        m.add_image("front_right", picture(cam, pose, []), 0.0, robots)
        known.append(m.seen[int(behind[1] / 0.25), int(behind[0] / 0.25)])
        assert m.grid(0.0)[0].max() == 0.0
        assert m.grid(0.0)[1].min() == 0.0 and m.grid(0.0)[1].max() == pytest.approx(1.0, abs=1e-3)
    assert known == [1.0, 0.0]


def drop_one(cfg, t=0.0):
    pose, cam = np.array(FLAT), cfg.cameras[1]
    m = FuelMapper(cfg)
    ball = ahead(cam, pose, 2.0)
    m.push_pose(t, *FLAT)
    m.add_image("front_right", picture(cam, pose, [ball]), t)
    return m, ball


def peak(grid, cfg):
    iy, ix = np.indices(grid[0].shape)
    c = (np.array([(grid[0] * ix).sum(), (grid[0] * iy).sum()]) / grid[0].sum()) + 0.5
    return (c - cfg.size / 2) * cfg.cell


def test_memory_moves_with_the_robot_and_fades():
    cfg = load()
    m, ball = drop_one(cfg)
    before = m.grid(0.0).copy()
    assert np.allclose(peak(before, cfg), ball[:2] - FLAT[:2], atol=0.1)
    m.push_pose(1.0, 9.0, 4.5, 3.0)
    after = m.grid(1.0)
    assert np.allclose(peak(after, cfg), ball[:2] - (9.0, 4.5), atol=0.1)
    assert after[0].sum() == pytest.approx(before[0].sum() * math.exp(-1 / cfg.fade), rel=0.02)
    assert after[1].max() == pytest.approx(math.exp(-1 / cfg.fade), rel=0.02)


def test_robot_axes_turn_the_grid():
    cfg = load().but(axes="robot")
    m, ball = drop_one(cfg)
    c, s = math.cos(FLAT[2]), math.sin(FLAT[2])
    d = ball[:2] - FLAT[:2]
    want = (c * d[0] + s * d[1], c * d[1] - s * d[0])
    assert np.allclose(peak(m.grid(0.0), cfg), want, atol=0.1)


def test_looking_again_empties_a_cell_and_looking_away_does_not():
    cfg = load()
    m, _ = drop_one(cfg)
    full = m.grid(0.0)[0].sum()
    blank = picture(cfg.cameras[1], np.array(FLAT), [])
    for k in range(6):
        m.add_image("rear_left", blank, 0.01 * k)
    assert m.grid(0.05)[0].sum() > 0.95 * full
    for k in range(6):
        m.add_image("front_right", blank, 0.06 + 0.01 * k)
    assert m.grid(0.12)[0].sum() < 0.05 * full


def test_a_late_image_uses_the_pose_of_its_capture():
    cfg, cam = load(), load().cameras[1]
    m = FuelMapper(cfg)
    for k in range(20):
        m.push_pose(0.02 * k, 8.0 + 0.05 * k, 4.0, math.pi - 0.1 + 0.02 * k)
    pose = m.pose_at(0.09)
    assert pose[0] == pytest.approx(8.225) and math.cos(pose[2] - math.pi + 0.01) > 0.99999
    ball = ahead(cam, pose, 2.0)
    m.add_image("front_right", picture(cam, pose, [ball]), 0.09)
    assert np.allclose(peak(m.grid(0.38), cfg) + m.pose_at(0.38)[:2], ball[:2], atol=0.12)


def test_an_image_that_comes_late_does_not_undo_a_newer_one():
    cfg, pose = load(), np.array(FLAT)
    cam = cfg.cameras[1]
    ball = picture(cam, pose, [ahead(cam, pose, 2.0)])
    m = FuelMapper(cfg)
    m.push_pose(0.0, *FLAT)
    m.add_image("front_right", picture(cam, pose, []), 0.1)
    m.add_image("front_right", ball, 0.05)
    assert m.grid(0.1)[0].sum() == 0.0
    m = FuelMapper(cfg)
    m.push_pose(0.0, *FLAT)
    m.add_image("rear_left", picture(cam, pose, []), 0.1)
    m.add_image("front_right", ball, 0.05)
    assert m.grid(0.1)[0].sum() == pytest.approx(1.0, abs=0.15)


def test_height_on_a_bump():
    bumps = field_bumps()
    x, y, _, crest = bumps[0]
    assert ride(2.0, 4.0, 0.3, bumps) == (0.0, 0.0, 0.0)
    pitch, roll, z = ride(x - 0.3, y, 0.0, bumps)
    assert pitch < -0.15 and abs(roll) < 1e-9 and 0.03 < z < crest
    pitch, roll, z = ride(x - 0.3, y, math.pi / 2, bumps)
    assert abs(pitch) < 1e-9 and roll < -0.15


def test_fast_version_gives_the_grid_of_the_real_one():
    cfg = load().but(fps=1e6)
    rng = np.random.default_rng(3)
    real, quick = [], []
    for _ in range(6):
        pose = np.array([rng.uniform(4, 12), rng.uniform(2, 6), rng.uniform(-3, 3), 0, 0, 0])
        balls = np.column_stack([rng.uniform((0, 0), cfg.field, (90, 2)), np.full(90, 0.075)])
        balls[:10, 2] = rng.uniform(0.1, 0.8, 10)
        balls = balls[np.hypot(*(balls[:, :2] - pose[:2]).T) > 0.7]
        m = FuelMapper(cfg)
        m.push_pose(0.0, *pose)
        for name, cam in zip(cfg.names, cfg.cameras, strict=True):
            m.add_image(name, picture(cam, pose, balls), 0.0)
        real.append(m.grid(0.0).copy())
        f = world(cfg, balls=len(balls))
        quick.append(
            f.step(balls[None], pose[None], pose[None], np.zeros((1, 1, 6)), 0.08)[0].copy()
        )
    real, quick = np.array(real), np.array(quick)
    assert np.corrcoef(real[:, 0].ravel(), quick[:, 0].ravel())[0, 1] > 0.95
    assert quick[:, 0].sum() == pytest.approx(real[:, 0].sum(), rel=0.08)
    assert np.mean(np.abs(real[:, 1] - quick[:, 1]) < 0.05) > 0.99


def test_fast_version_hides_balls_behind_robots_and_ignores_missing_ones():
    cfg, pose = load(), np.array([FLAT])
    ball = ahead(cfg.cameras[1], pose[0], 3.0)
    at = ahead(cfg.cameras[1], pose[0], 1.6)
    balls = np.array([[ball, (np.nan, np.nan, np.nan)]])
    robot = np.array([[[at[0], at[1], 0.4572, 0.4572, 0.0, 0.5]]])
    f = world(cfg, balls=2)
    assert f.step(balls, pose, pose, robot * 0, 0.08)[0, 0].sum() == pytest.approx(1.0, abs=0.35)
    f = world(cfg, balls=2)
    assert f.step(balls, pose, pose, robot, 0.08)[0, 0].sum() == 0.0
    f = world(cfg, balls=2, limits={**CLEAN, "robots_known": (0.0, 0.0)})
    f.step(balls, pose, pose, robot, 0.08)
    assert f.amount.sum() == 0.0 and seen_at(cfg, f.seen[0], ball)


def test_fast_version_shows_a_moving_ball_late_and_a_wrong_pose_shifted():
    cfg, pose = load().but(fps=1e6), np.array([FLAT])
    ball = ahead(cfg.cameras[1], pose[0], 2.5)
    none = np.zeros((1, 1, 6))
    f = world(cfg, limits={**CLEAN, "lag_s": (0.1, 0.1)})
    step = np.array([0.0, 0.16, 0.0])
    f.step(ball[None, None], pose, pose, none, 0.08)
    grid = f.step((ball + step)[None, None], pose, pose, none, 0.08)[0]
    assert peak(grid, cfg)[1] + 4.0 == pytest.approx(ball[1] + 0.16 - 0.2, abs=0.08)
    wrong = pose + np.array([0.3, 0.0, 0, 0, 0, 0])
    grid = world(cfg).step(ball[None, None], pose, wrong, none, 0.08)[0]
    assert np.allclose(peak(grid, cfg) + wrong[0, :2], ball[:2] + (0.3, 0.0), atol=0.1)


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.1])
def test_fast_version_forgets_a_ball_that_is_gone_as_fast_in_any_steps(dt):
    cfg, pose = load().but(fade=1e9), np.array([FLAT])
    ball = ahead(cfg.cameras[1], pose[0], 2.0)[None, None]
    f = world(cfg)
    f.step(ball, pose, pose, np.zeros((1, 1, 6)), dt)
    full = f.amount.sum()
    for _ in range(round(0.1 / dt)):
        f.step(ball * np.nan, pose, pose, np.zeros((1, 1, 6)), dt)
    assert f.amount.sum() == pytest.approx(full * (1 - cfg.gain) ** (0.1 * cfg.fps), rel=0.01)


def test_fast_version_does_not_depend_on_threads_and_resets_only_what_is_asked():
    cfg, n = load(), 24
    rng = np.random.default_rng(0)
    balls = np.full((n, 40, 3), 0.075)
    balls[..., :2] = rng.uniform((0, 0), cfg.field, (n, 40, 2))
    pose = np.tile(FLAT, (n, 1))
    robots = np.zeros((n, 2, 6))
    robots[:] = (6.5, 4.0, 0.45, 0.45, 0.0, 0.5)
    outs, before = [], nb.get_num_threads()
    for threads in (1, min(4, nb.config.NUMBA_NUM_THREADS)):
        nb.set_num_threads(threads)
        f = world(cfg, n, 40, 2, limits=None, static=field_occluders(), seed=5)
        for _ in range(3):
            out = f.step(balls, pose, pose, robots, 0.08)
        outs.append(out.copy())
    nb.set_num_threads(before)
    assert np.array_equal(*outs) and np.isfinite(outs[0]).all() and outs[0].max() > 0.5
    strength = f.strength.copy()
    f.step(balls * np.nan, pose, pose, robots * 0, 0.08, reset=np.arange(n) == 2)
    assert not np.array_equal(f.strength[2], strength[2])
    assert np.array_equal(np.delete(f.strength, 2, 0), np.delete(strength, 2, 0))


def test_fast_version_needs_no_simulator():
    code = (
        "import sys, pwrdrive.fuel_map.fast;"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('mujoco', 'mlx', 'pygame')"
        " or m.startswith(('pwrdrive.core', 'pwrdrive.render', 'pwrdrive.learned'))];"
        "sys.exit(str(bad) if bad else 0)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
