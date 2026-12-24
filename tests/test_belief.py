"""Belief-layer tests.

These assert the BEHAVIOURS the layer exists to produce, not its internals — a ball you
stop looking at stays put while its confidence bleeds off, a robot you stop looking at
keeps moving while its confidence collapses, and looking at an empty patch of carpet
where you thought a ball was kills the track fast. Those three are the whole product; if
they hold, the tuning underneath is negotiable.
"""

from __future__ import annotations

import numpy as np
import pytest

from pwrdrive.belief import (
    BeliefConfig,
    CameraSensorModel,
    DetectionBatch,
    MultiTargetTracker,
    ObservationEncoder,
    SensorConfig,
    TargetKind,
    TrackerConfig,
)
from pwrdrive.belief.encode import EgoState, MatchObs
from pwrdrive.belief.sensor import default_mounts
from pwrdrive.belief.types import FrustumReport

FIELD_L, FIELD_W = 16.541, 8.069


def _det(t, pos, kind, sigma=0.1):
    pos = np.atleast_2d(np.asarray(pos, dtype=float))
    n = pos.shape[0]
    cov = np.tile(np.eye(2) * sigma**2, (n, 1, 1))
    return DetectionBatch(
        t_capture=t,
        camera=0,
        pos=pos,
        cov=cov,
        kind=np.full(n, int(kind), dtype=np.int8),
    )


def _feed(tracker, pos, kind, n=4, t0=0.0, dt=0.14):
    """Confirm a track with n repeated detections."""
    for i in range(n):
        tracker.update(_det(t0 + i * dt, pos, kind))
    return t0 + (n - 1) * dt


# -- the two headline behaviours ---------------------------------------------------------


def test_unobserved_ball_stays_put_and_confidence_bleeds_slowly():
    trk = MultiTargetTracker()
    t = _feed(trk, [4.0, 3.0], TargetKind.BALL)
    conf0 = trk.snapshot(t).ball_conf[0]

    # Coast 5 s with no detections at all.
    snap = trk.snapshot(t + 5.0)
    assert snap.ball_pos.shape[0] == 1, "a coasting ball must not be pruned by time alone"
    moved = np.linalg.norm(snap.ball_pos[0] - np.array([4.0, 3.0]))
    assert moved < 0.25, f"damped-CV ball drifted {moved:.2f} m; it should stay put"
    assert snap.ball_conf[0] < conf0, "confidence must decay while unobserved"
    assert snap.ball_conf[0] > 0.15, "a static ball should still be worth something at 5 s"


def test_unobserved_robot_extrapolates_then_confidence_collapses():
    trk = MultiTargetTracker()
    # Feed a robot moving at ~2 m/s in +x.
    t = 0.0
    for _ in range(5):
        trk.update(_det(t, [2.0 + 2.0 * t, 4.0], TargetKind.ROBOT, sigma=0.15))
        t += 0.14
    t -= 0.14

    near = trk.snapshot(t + 0.5)
    assert near.robot_pos[0, 0] > 2.0 + 2.0 * t, "robot track must extrapolate forward"
    assert near.robot_vel[0, 0] > 0.8, "velocity estimate should have picked up the motion"

    far = trk.snapshot(t + 3.0)
    assert far.robot_conf[0] < near.robot_conf[0]
    assert far.robot_conf[0] < 0.25, "a 3 s stale robot estimate is near-worthless"


def test_robot_confidence_decays_faster_than_ball_confidence():
    """The two decay rates come from the motion model, not from separate tuned curves —
    this is the assertion that keeps that property from being refactored away."""
    trk = MultiTargetTracker()
    t = _feed(trk, [5.0, 4.0], TargetKind.BALL)
    _feed(trk, [9.0, 4.0], TargetKind.ROBOT, t0=0.0)
    snap = trk.snapshot(t + 2.0)
    assert snap.ball_conf[0] > snap.robot_conf[0] * 1.5


# -- negative information ------------------------------------------------------------------


def test_looking_at_empty_carpet_kills_a_ball_track_fast():
    trk = MultiTargetTracker()
    t = _feed(trk, [4.0, 3.0], TargetKind.BALL)
    conf_before = trk.snapshot(t).ball_conf[0]

    # Four frames that SHOULD have seen it and did not.
    for _ in range(4):
        t += 0.14
        frustum = FrustumReport(
            t_capture=t,
            camera=0,
            p_detect_fn=lambda xy: np.full(np.atleast_2d(xy).shape[0], 0.82),
        )
        trk.update(DetectionBatch.empty(t, 0), frustum)

    snap = trk.snapshot(t)
    n = snap.ball_pos.shape[0]
    assert n == 0 or snap.ball_conf[0] < 0.1 * conf_before, (
        "an expected-but-missed track must collapse, not decay on a timer"
    )


def test_unobserved_track_is_not_penalised():
    """The counterpart: a track nobody looked at must NOT be punished, or the policy
    learns that turning away destroys knowledge."""
    trk = MultiTargetTracker()
    t = _feed(trk, [4.0, 3.0], TargetKind.BALL)

    for _ in range(4):
        t += 0.14
        frustum = FrustumReport(
            t_capture=t,
            camera=0,
            p_detect_fn=lambda xy: np.zeros(np.atleast_2d(xy).shape[0]),
        )
        trk.update(DetectionBatch.empty(t, 0), frustum)

    snap = trk.snapshot(t)
    assert snap.ball_pos.shape[0] == 1
    assert snap.ball_conf[0] > 0.3, "out-of-view is not evidence of absence"


def test_suppress_region_clears_an_eaten_ball():
    trk = MultiTargetTracker()
    t = _feed(trk, [4.0, 3.0], TargetKind.BALL)
    trk.suppress_region(np.array([4.0, 3.0]), 0.35, int(TargetKind.BALL))
    trk.step(t + 0.1)
    snap = trk.snapshot(t + 0.1)
    assert snap.ball_pos.shape[0] == 0 or snap.ball_conf[0] < 0.05


# -- sensor model ---------------------------------------------------------------------------


def _detections(sensor, t, dt, pose, z, fuel, vis, rng):
    """observe() returns every camera due this tick; sum their detections."""
    return sum(len(b) for b, _ in sensor.observe(t, dt, pose, z, fuel, vis, rng))


def _flat_world(n_robots=2, n_balls=6):
    """Ego at (4, 4) facing +x, fuel spread across the FRONT-LEFT camera's cone.

    Note the fuel is NOT placed straight ahead: the four A-bot cameras are angled for
    AprilTag localisation (45 / -52.9 / 135 / 225 deg) and leave a blind wedge on the
    robot's own centreline — see ``test_forward_blind_wedge``. Balls are also spread in
    bearing rather than strung along one ray, or they would occlude each other.
    """
    pose = np.zeros((n_robots, 3))
    pose[0] = [4.0, 4.0, 0.0]
    for i in range(1, n_robots):
        pose[i] = [11.0 + i, 4.0, np.pi]
    z = np.full(n_robots, 0.25)
    bearings = np.linspace(np.radians(20.0), np.radians(70.0), n_balls)
    ranges = np.linspace(2.0, 4.0, n_balls)
    fuel = np.zeros((n_balls, 3))
    fuel[:, 0] = 4.0 + ranges * np.cos(bearings)
    fuel[:, 1] = 4.0 + ranges * np.sin(bearings)
    fuel[:, 2] = 0.075
    return pose, z, fuel, np.ones(n_balls, dtype=bool)


def test_forward_blind_wedge():
    """The A-bot camera layout cannot see its own centreline.

    Coverage is 45+-41.3, -52.9+-41.3, 135+-41.3, 225+-41.3 deg, which leaves a ~15 deg
    hole at bearing 0 -- pointing exactly where the intake is. This is a property of the
    real robot (robot_code.md §3 extrinsics), not of the model, and it is the reason the
    belief layer is load-bearing rather than decorative: fuel the robot is driving at
    disappears from view before it is collected.
    """
    rng = np.random.default_rng(3)
    cfg = SensorConfig(frame_gate_pass_rate=1.0, false_positive_per_frame=0.0, p_detect_ball=1.0)
    sensor = CameraSensorModel(ego=0, config=cfg)
    sensor.reset(0.0)
    pose, z, _, _ = _flat_world(n_balls=1)
    fuel = np.array([[7.0, 4.0, 0.075]])  # 3 m dead ahead
    vis = np.ones(1, dtype=bool)

    seen = 0
    for k in range(600):
        seen += _detections(sensor, (k + 1) * 0.02, 0.02, pose, z, fuel, vis, rng)
    assert seen == 0, "bearing 0 is inside the layout's blind wedge"


@pytest.mark.parametrize("hz", [1.8, 6.0, 30.0])
def test_sensor_cadence_matches_the_EFFECTIVE_rate(hz):
    """Frames delivered must match ``effective_per_camera_hz``, not the configured rate.

    Each camera has its own consumer, so the only remaining ceiling is the tick rate: a
    camera cannot deliver two frames in one 20 ms tick. Adding cameras costs compute, not
    frame rate. This test is what stops that cap being silent.
    """
    rng = np.random.default_rng(0)
    cfg = SensorConfig(per_camera_hz=hz, frame_gate_pass_rate=1.0, false_positive_per_frame=0.0)
    sensor = CameraSensorModel(ego=0, config=cfg)
    sensor.reset(0.0)
    pose, z, fuel, vis = _flat_world()

    dt, n_ticks = 0.02, 500  # 10 s
    frames = 0
    for k in range(n_ticks):
        frames += len(sensor.observe((k + 1) * dt, dt, pose, z, fuel, vis, rng))
    expected = 10.0 * sensor.effective_per_camera_hz(dt) * sensor._n_cams
    assert abs(frames - expected) <= 0.02 * expected + 3, (
        f"{frames} frames vs effective ~{expected}"
    )


def test_configured_rate_above_the_tick_cap_is_reported_honestly():
    """A camera cannot beat the tick rate, but camera COUNT no longer divides the budget."""
    fast = CameraSensorModel(ego=0, config=SensorConfig(per_camera_hz=200.0))
    assert fast.effective_per_camera_hz(0.02) == pytest.approx(50.0)
    slow = CameraSensorModel(ego=0, config=SensorConfig(per_camera_hz=1.8))
    assert slow.effective_per_camera_hz(0.02) == pytest.approx(1.8)
    # six cameras deliver the same per-camera rate as four
    six = CameraSensorModel(ego=0, config=SensorConfig(per_camera_hz=30.0),
                            mounts=default_mounts() + default_mounts()[:2])
    assert six.effective_per_camera_hz(0.02) == pytest.approx(30.0)


def test_detection_covariance_is_anisotropic_along_the_ray():
    """The single most important realism property: depth error >> bearing error."""
    rng = np.random.default_rng(1)
    cfg = SensorConfig(
        frame_gate_pass_rate=1.0,
        false_positive_per_frame=0.0,
        catastrophic_rate=0.0,
        ego_pos_sigma=0.0,
        ego_yaw_sigma=0.0,
        p_detect_ball=1.0,
    )
    sensor = CameraSensorModel(ego=0, config=cfg)
    sensor.reset(0.0)
    pose, z, fuel, vis = _flat_world(n_balls=1)
    # 3 m out along the front-left camera's axis (bearing 45 deg), not dead ahead.
    fuel[0] = [4.0 + 3.0 * np.cos(np.pi / 4), 4.0 + 3.0 * np.sin(np.pi / 4), 0.075]

    got = None
    for k in range(200):
        for batch, _ in sensor.observe((k + 1) * 0.02, 0.02, pose, z, fuel, vis, rng):
            if len(batch):
                got = batch
                break
        if got is not None:
            break
    assert got is not None, "expected at least one detection of a ball 3 m dead ahead"

    eig = np.linalg.eigvalsh(got.cov[0])
    ratio = np.sqrt(eig[1] / eig[0])
    assert ratio > 10.0, f"covariance anisotropy {ratio:.1f} — range error must dominate"
    # Colour-detector regime: sigma_along ~ 0.06 * 3 m ~ 0.18 m. (Under the abandoned
    # depth pipeline this was 0.18 * 3 m ~ 0.54 m — the anisotropy survives the change of
    # sensor, only its magnitude shrinks.)
    assert 0.08 < np.sqrt(eig[1]) < 0.40


@pytest.mark.parametrize(
    "dist_along_axis,expect_seen",
    [(0.35, False), (2.5, True)],
    ids=["near-is-below-frame", "far-is-visible"],
)
def test_vertical_fov_blinds_the_robot_up_close(dist_along_axis, expect_seen):
    """A camera 0.47 m up with a 66.8 deg VFOV cannot see the floor closer than ~0.61 m.

    Both cases sit on the SAME camera axis (front-left, bearing 45 deg) so the only thing
    that differs is range — which isolates the vertical FOV from the azimuthal blind
    wedge. Stacked with that wedge, the robot is blind to fuel it is about to intake in
    two independent ways, and the belief layer's memory is what covers the gap.
    """
    rng = np.random.default_rng(2)
    cfg = SensorConfig(frame_gate_pass_rate=1.0, false_positive_per_frame=0.0, p_detect_ball=1.0)
    sensor = CameraSensorModel(ego=0, config=cfg)
    sensor.reset(0.0)
    pose, z, _, _ = _flat_world(n_balls=1)
    # Front-left mount is at robot (0.0813, 0.324) with a 45 deg axis; ego is at (4, 4).
    cam_xy = np.array([4.0 + 0.0813, 4.0 + 0.324])
    axis = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4)])
    p = cam_xy + dist_along_axis * axis
    fuel = np.array([[p[0], p[1], 0.075]])
    vis = np.ones(1, dtype=bool)

    seen = 0
    for k in range(600):
        seen += _detections(sensor, (k + 1) * 0.02, 0.02, pose, z, fuel, vis, rng)
    assert (seen > 0) == expect_seen, f"{dist_along_axis} m along axis: saw {seen}"


def test_sensor_is_deterministic_under_a_seed():
    def run():
        rng = np.random.default_rng(7)
        sensor = CameraSensorModel(ego=0)
        sensor.reset(0.0)
        pose, z, fuel, vis = _flat_world()
        out = []
        for k in range(300):
            out.append(_detections(sensor, (k + 1) * 0.02, 0.02, pose, z, fuel, vis, rng))
        return out

    assert run() == run()


# -- encoder ----------------------------------------------------------------------------------


def _ego_and_match():
    ego = EgoState(
        pose=np.array([4.0, 4.0, 0.3]),
        vel=np.array([1.0, -0.5, 0.2]),
        path_count=1,
        path_capacity=3,
        intake_down=True,
    )
    match = MatchObs(
        clock=120.0,
        match_state=2,
        shift=1,
        own_hub_status=2,
        opp_hub_status=4,
        own_points=30,
        opp_points=22,
    )
    return ego, match


def test_encoder_shape_and_finiteness():
    trk = MultiTargetTracker()
    t = _feed(trk, [[5.0, 3.0], [6.0, 5.0]], TargetKind.BALL)
    _feed(trk, [9.0, 4.0], TargetKind.ROBOT)
    snap = trk.snapshot(t)

    enc = ObservationEncoder(FIELD_L, FIELD_W)
    ego, match = _ego_and_match()
    obs = enc.encode(snap, ego, match, np.array([0.5]), is_red=False)
    assert obs.shape == (enc.size,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))


def test_encoder_handles_an_empty_belief():
    trk = MultiTargetTracker()
    snap = trk.snapshot(0.0)
    enc = ObservationEncoder(FIELD_L, FIELD_W)
    ego, match = _ego_and_match()
    obs = enc.encode(snap, ego, match, np.array([0.5]), is_red=False)
    assert np.all(np.isfinite(obs))


def test_red_alliance_canonicalisation_mirrors_the_field():
    """A red ego at the mirror image of a blue ego, with mirrored fuel, must produce the
    same observation — that is what halves the policy's job."""
    enc = ObservationEncoder(FIELD_L, FIELD_W)

    trk_b = MultiTargetTracker()
    t = _feed(trk_b, [[5.0, 3.0], [7.0, 5.0]], TargetKind.BALL)
    snap_b = trk_b.snapshot(t)

    trk_r = MultiTargetTracker()
    mirrored = [[FIELD_L - 5.0, 3.0], [FIELD_L - 7.0, 5.0]]
    _feed(trk_r, mirrored, TargetKind.BALL)
    snap_r = trk_r.snapshot(t)

    ego_b = EgoState(np.array([4.0, 4.0, 0.0]), np.array([1.0, 0.0, 0.0]), 1, 3, True)
    ego_r = EgoState(np.array([FIELD_L - 4.0, 4.0, np.pi]), np.array([-1.0, 0.0, 0.0]), 1, 3, True)
    _, match = _ego_and_match()

    ob = enc.encode(snap_b, ego_b, match, np.array([0.5]), is_red=False)
    orr = enc.encode(snap_r, ego_r, match, np.array([0.5]), is_red=True)
    np.testing.assert_allclose(ob, orr, atol=2e-3)


# -- end-to-end -----------------------------------------------------------------------------


def test_pipeline_tracks_a_static_ball_field_over_a_few_seconds():
    from pwrdrive.belief import BeliefPipeline

    rng = np.random.default_rng(11)
    pipe = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    pipe.reset(0.0)
    pose, z, fuel, vis = _flat_world(n_robots=2, n_balls=8)

    snap = None
    for k in range(500):  # 10 s
        t = (k + 1) * 0.02
        snap = pipe.step(t, 0.02, pose, z, fuel, vis, rng)

    assert snap is not None
    assert snap.ball_pos.shape[0] >= 3, "should have accumulated several fuel tracks"
    # Every reported track should be somewhere plausible on the field.
    assert np.all(snap.ball_pos[:, 0] > -1.0) and np.all(snap.ball_pos[:, 0] < FIELD_L + 1.0)
    assert np.all((snap.ball_conf >= 0.0) & (snap.ball_conf <= 1.0))


def test_domain_randomisation_produces_distinct_sensor_configs():
    base = BeliefConfig()
    a = base.sensor.sample(np.random.default_rng(1))
    b = base.sensor.sample(np.random.default_rng(2))
    assert a.depth_absrel != b.depth_absrel
    assert a.per_camera_hz > 0 and b.per_camera_hz > 0
    assert 0.0 <= a.p_detect_ball <= 1.0


@pytest.mark.parametrize("kind", [TargetKind.BALL, TargetKind.ROBOT])
def test_tracker_never_reports_confidence_outside_unit_interval(kind):
    trk = MultiTargetTracker(TrackerConfig())
    t = _feed(trk, [4.0, 3.0], kind, n=8)
    for extra in (0.0, 0.5, 2.0, 6.0):
        snap = trk.snapshot(t + extra)
        conf = snap.ball_conf if kind == TargetKind.BALL else snap.robot_conf
        assert np.all((conf >= 0.0) & (conf <= 1.0))


# -- camera layout experiments -----------------------------------------------------------


@pytest.mark.parametrize(
    "pitch_deg,expect_seen",
    [(0.0, False), (25.0, True)],
    ids=["level-is-blind", "pitched-down-sees-it"],
)
def test_pitching_a_camera_down_recovers_the_near_field(pitch_deg, expect_seen):
    """Pitch, not camera count, is what fixes near-field blindness.

    Same ball, same camera, same everything except a 25 deg down-tilt. This is the
    experiment that says a sixth camera at plate-vertical would not have helped.
    """
    from pwrdrive.belief.sensor import default_mounts

    rng = np.random.default_rng(5)
    cfg = SensorConfig(frame_gate_pass_rate=1.0, false_positive_per_frame=0.0, p_detect_ball=1.0)
    sensor = CameraSensorModel(ego=0, config=cfg, mounts=default_mounts(pitch_deg))
    sensor.reset(0.0)
    pose, z, _, _ = _flat_world(n_balls=1)
    cam_xy = np.array([4.0 + 0.0813, 4.0 + 0.324])
    axis = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4)])
    p = cam_xy + 0.40 * axis  # inside the level camera's 0.61 m blind radius
    fuel = np.array([[p[0], p[1], 0.075]])
    vis = np.ones(1, dtype=bool)

    seen = 0
    for k in range(600):
        seen += _detections(sensor, (k + 1) * 0.02, 0.02, pose, z, fuel, vis, rng)
    assert (seen > 0) == expect_seen, f"pitch {pitch_deg} deg: saw {seen}"


def test_custom_layout_is_injectable():
    """A hypothetical array can be evaluated without touching the real extrinsics."""
    from pwrdrive.belief.sensor import make_mount

    six = [make_mount(0.15, 0.0, 0.47, yaw_deg=y, pitch_deg=10.0) for y in range(0, 360, 60)]
    # Each camera has its own consumer now, so the count does not divide the rate.
    cfg = SensorConfig(per_camera_hz=1.0 / 0.143, frame_gate_pass_rate=1.0)
    sensor = CameraSensorModel(ego=0, config=cfg, mounts=six)
    sensor.reset(0.0)
    assert sensor._n_cams == 6

    rng = np.random.default_rng(9)
    pose, z, fuel, vis = _flat_world(n_balls=6)
    frames = 0
    for k in range(500):
        frames += len(sensor.observe((k + 1) * 0.02, 0.02, pose, z, fuel, vis, rng))
    assert frames > 0


# -- identity / re-ID ------------------------------------------------------------------------


def _robot_det(t, pos, ident=-1, conf=0.9):
    pos = np.atleast_2d(np.asarray(pos, dtype=float))
    n = pos.shape[0]
    return DetectionBatch(
        t_capture=t,
        camera=0,
        pos=pos,
        cov=np.tile(np.eye(2) * 0.02, (n, 1, 1)),
        kind=np.full(n, int(TargetKind.ROBOT), dtype=np.int8),
        ident=np.full(n, ident, dtype=np.int16),
        ident_conf=np.full(n, conf),
    )


def test_one_glimpse_of_a_bumper_number_pins_the_identity():
    trk = MultiTargetTracker()
    for i in range(3):
        trk.update(_robot_det(i * 0.1, [4.0, 3.0], ident=-1))  # seen, unreadable
    assert trk.snapshot(0.2).robot_identity[0].max() < 0.3, "should start agnostic"

    trk.update(_robot_det(0.3, [4.0, 3.0], ident=2, conf=0.9))  # number legible once
    ident = trk.snapshot(0.3).robot_identity[0]
    assert int(np.argmax(ident)) == 2
    assert ident[2] > 0.8


def test_identity_survives_the_bumper_being_blocked():
    """Adam's case: read the number, then a ramp hides the bumper -- but the obstacle is
    still tracked, so it is still that robot."""
    trk = MultiTargetTracker()
    trk.update(_robot_det(0.0, [4.0, 3.0], ident=2, conf=0.92))
    t = 0.0
    # 3 s of continued position-only detections (bumper occluded, obstacle still visible).
    for i in range(1, 31):
        t = i * 0.1
        trk.update(_robot_det(t, [4.0 + 0.3 * t, 3.0], ident=-1))
    ident = trk.snapshot(t).robot_identity[0]
    assert int(np.argmax(ident)) == 2, "identity must ride the track through occlusion"
    assert ident[2] > 0.5, f"still confident, got {ident[2]:.2f}"


def test_identity_degrades_when_two_robots_get_confusing():
    """The real failure mode of re-ID is not occlusion, it is association ambiguity. Two
    robots tangling in the same square metre must come out genuinely less certain."""
    trk = MultiTargetTracker()
    trk.update(_robot_det(0.0, [[4.0, 3.0], [9.0, 6.0]], ident=-1))
    trk.update(_robot_det(0.1, [[4.0, 3.0], [9.0, 6.0]], ident=-1))
    # Pin identities while they are far apart and unambiguous.
    trk.update(_robot_det(0.2, [4.0, 3.0], ident=1, conf=0.95))
    trk.update(_robot_det(0.3, [9.0, 6.0], ident=4, conf=0.95))
    apart = trk.snapshot(0.3).robot_identity.max(axis=1).mean()

    # Now bring them into contact for 3 s with no readable numbers.
    t = 0.3
    for i in range(1, 31):
        t = 0.3 + i * 0.1
        trk.update(_robot_det(t, [[6.4, 4.5], [6.6, 4.5]], ident=-1))
    together = trk.snapshot(t).robot_identity.max(axis=1).mean()
    assert together < apart - 0.1, (
        f"identity should smear through a scrum: {apart:.2f} -> {together:.2f}"
    )


def test_two_tracks_do_not_both_claim_the_same_robot():
    """Positively identifying a robot in one place is evidence against it being elsewhere."""
    trk = MultiTargetTracker()
    trk.update(_robot_det(0.0, [[2.0, 2.0], [12.0, 6.0]], ident=-1))
    trk.update(_robot_det(0.1, [[2.0, 2.0], [12.0, 6.0]], ident=-1))
    # Feed the SAME identity to both, as a bad reader would.
    trk.update(_robot_det(0.2, [2.0, 2.0], ident=3, conf=0.9))
    trk.update(_robot_det(0.3, [12.0, 6.0], ident=3, conf=0.9))
    ident = trk.snapshot(0.3).robot_identity
    assert ident.shape[0] == 2
    # They cannot both be confident it is robot 3.
    assert not (ident[0, 3] > 0.7 and ident[1, 3] > 0.7), f"both claim 3: {ident[:, 3]}"


def test_identity_rows_stay_normalised():
    trk = MultiTargetTracker()
    trk.update(_robot_det(0.0, [[3.0, 3.0], [8.0, 5.0]], ident=-1))
    trk.update(_robot_det(0.1, [3.0, 3.0], ident=0, conf=0.8))
    for extra in (0.0, 1.0, 5.0):
        ident = trk.snapshot(0.1 + extra).robot_identity
        if ident.size:
            np.testing.assert_allclose(ident.sum(axis=1), 1.0, atol=1e-6)
            assert np.all(ident >= 0.0)


def test_balls_carry_no_identity():
    trk = MultiTargetTracker()
    t = _feed(trk, [4.0, 3.0], TargetKind.BALL)
    snap = trk.snapshot(t)
    assert snap.ball_pos.shape[0] == 1
    assert snap.robot_identity.shape[0] == 0


# -- batched layer -----------------------------------------------------------------------
#
# The batched rewrite is accepted on two grounds and both are tested here: it must reproduce
# the scalar layer's BEHAVIOURS (the three at the top of this file), and its throughput must
# actually beat the scalar path it replaces. Bit-parity is NOT one of the grounds — the
# batch draws its random numbers in a different order and its association is mutual-best
# rather than a sequential sweep, both stated in pwrdrive/belief/batched.py.


def _batched_scene(worlds=1, n_robots=6, n_fuel=120, seed=0):
    rng = np.random.default_rng(seed)
    pose = np.zeros((worlds, n_robots, 3))
    pose[..., 0] = np.linspace(2.0, FIELD_L - 2.0, n_robots)
    pose[..., 1] = np.linspace(1.5, FIELD_W - 1.5, n_robots)
    z = np.full((worlds, n_robots), 0.10)
    fuel = np.zeros((worlds, n_fuel, 3))
    fuel[..., 0] = rng.uniform(0.5, FIELD_L - 0.5, (worlds, n_fuel))
    fuel[..., 1] = rng.uniform(0.5, FIELD_W - 0.5, (worlds, n_fuel))
    fuel[..., 2] = 0.075
    return pose, z, fuel, np.ones((worlds, n_fuel), bool)


def _batched_pipe(worlds=1, robots=1, **kw):
    from pwrdrive.belief.batched import BatchedBeliefPipeline

    ego = np.tile(np.arange(robots), (worlds, 1))
    p = BatchedBeliefPipeline(worlds, robots, ego, FIELD_L, FIELD_W, **kw)
    p.reset(0.0)
    return p


def test_batched_tracker_holds_an_unobserved_ball_and_bleeds_its_confidence():
    """The headline ball behaviour, on the batched tracker: a ball you stop looking at
    stays put while its confidence decays. Fed directly, so no camera geometry is involved."""
    from pwrdrive.belief.batched import BatchedTracker, Frame

    trk = BatchedTracker(1, 1)
    trk.reset(0.0)
    cam = np.zeros((1, 1, 2))
    for i in range(4):
        t = np.full((1, 1), 0.14 * i)
        frame = Frame(
            t_capture=t,
            pos=np.full((1, 1, 1, 2), [4.0, 3.0]),
            cov=np.tile(np.eye(2) * 0.01, (1, 1, 1, 1, 1)),
            kind=np.full((1, 1, 1), int(TargetKind.BALL), np.int8),
            valid=np.ones((1, 1, 1), bool),
            frame_valid=np.ones((1, 1), bool),
        )
        trk.predict_to(t)
        trk.update(frame, cam)
    t_end = 0.14 * 3
    b0 = trk.snapshot(t_end)
    live = b0.alive[0, 0]
    assert live.sum() == 1
    conf0 = b0.conf[0, 0][live][0]

    b1 = trk.snapshot(t_end + 5.0)
    live = b1.alive[0, 0]
    assert live.sum() == 1, "a coasting ball must not be pruned by time alone"
    moved = np.linalg.norm(b1.pos[0, 0][live][0] - np.array([4.0, 3.0]))
    assert moved < 0.25, f"damped-CV ball drifted {moved:.2f} m; it should stay put"
    assert b1.conf[0, 0][live][0] < conf0
    assert b1.conf[0, 0][live][0] > 0.15


def test_batched_worlds_are_independent():
    """Two worlds fed different truth must not contaminate each other — the whole batch is
    one set of arrays, and an axis error here is silent. Each world gets a small cluster in
    front of its own ego, at different places, and each world's tracks must land on its own
    cluster and not the other's."""
    pose, z, _, _ = _batched_scene(worlds=2, n_fuel=1)
    pose[:, 0] = (2.0, 4.0, 0.0)  # both egos at the same pose, facing +x
    # Off the bow axis on purpose: there is a +/-16 deg blind wedge dead ahead at every
    # range (four 83 deg lenses cannot close the ring), and a cluster parked in it is
    # invisible for reasons that have nothing to do with batching.
    n = 8
    fuel = np.zeros((2, n, 3))
    spread = np.linspace(-0.5, 0.5, n)
    fuel[0, :, 0] = 3.4 + spread
    fuel[0, :, 1] = 5.2
    fuel[1, :, 0] = 3.4 + spread
    fuel[1, :, 1] = 2.8
    fuel[..., 2] = 0.075
    vis = np.ones((2, n), bool)

    # False positives off: they are a modelled part of the output and one landing on the
    # other world's cluster by chance would make this test about the Poisson rate.
    cfg = BeliefConfig(sensor=SensorConfig(false_positive_per_frame=0.0))
    pipe = _batched_pipe(worlds=2, robots=1, config=cfg)
    rng = np.random.default_rng(0)
    t = 0.0
    for _ in range(400):
        b = pipe.step(t, 0.02, pose, z, fuel, vis, rng)
        t += 0.02
    for w in range(2):
        live = b.alive[w, 0] & (b.kind[w, 0] == TargetKind.BALL)
        assert live.sum() >= 3, f"world {w} tracked almost nothing; the scene is wrong"
        xy = b.pos[w, 0][live]
        on_own = (np.linalg.norm(xy[:, None, :] - fuel[w, :, :2][None], axis=2).min(1) < 0.5).sum()
        on_other = (
            np.linalg.norm(xy[:, None, :] - fuel[1 - w, :, :2][None], axis=2).min(1) < 0.5
        ).sum()
        assert on_own >= 3, (w, on_own, live.sum())
        assert on_other == 0, (w, on_other)


def test_batched_layer_reproduces_the_scalar_layers_recall_and_jitter():
    """Same scene, same statistics as scripts/belief_diag/jitter_report.py. The bounds are
    the scalar layer's own numbers plus the tolerance the departures in batched.py's
    docstring are allowed to cost."""
    from pwrdrive.belief.pipeline import BeliefPipeline

    def stats(step, n_ticks=900):
        pose, z, fuel, vis = _batched_scene(n_fuel=200, seed=3)
        seen, err = [], []
        for i in range(n_ticks):
            ball_pos = step(0.02 * i, pose, z, fuel, vis)
            if i < 300 or ball_pos.shape[0] == 0:
                continue
            truth = fuel[0, :, :2]
            d = np.linalg.norm(ball_pos[:, None, :] - truth[None, :, :], axis=2)
            err.extend(d.min(axis=1)[d.min(axis=1) <= 0.5].tolist())
            near = truth[np.linalg.norm(truth - pose[0, 0, :2], axis=1) < 3.0]
            if near.size:
                dn = np.linalg.norm(near[:, None, :] - ball_pos[None, :, :], axis=2)
                seen.append(float((dn.min(axis=1) <= 0.5).mean()))
        return float(np.mean(seen)), float(np.mean(err))

    rng_s = np.random.default_rng(7)
    sp = BeliefPipeline(ego=0, field_length=FIELD_L, field_width=FIELD_W)
    sp.reset(0.0)
    s_seen, s_err = stats(
        lambda t, pose, z, fuel, vis: sp.step(
            t, 0.02, pose[0], z[0], fuel[0], vis[0], rng_s
        ).ball_pos
    )

    rng_b = np.random.default_rng(7)
    bp = _batched_pipe()

    def bstep(t, pose, z, fuel, vis):
        b = bp.step(t, 0.02, pose, z, fuel, vis, rng_b)
        m = b.alive[0, 0] & (b.kind[0, 0] == TargetKind.BALL)
        return b.pos[0, 0][m]

    b_seen, b_err = stats(bstep)

    assert b_seen > s_seen - 0.06, (s_seen, b_seen)
    assert b_err < s_err + 0.05, (s_err, b_err)


def test_batched_tracker_state_stays_contiguous():
    """The tracker scatters into its state through `arr.reshape(...)[..., flat_idx] = v`,
    which is a view — and therefore a real write — only while the array is contiguous. Make
    one of them non-contiguous and numpy reshapes into a copy: every scatter silently goes
    nowhere and the tracker quietly stops learning. Nothing else in the suite fails loudly
    on that, so assert the invariant directly."""
    pose, z, fuel, vis = _batched_scene(worlds=2, n_robots=6, n_fuel=120)
    pipe = _batched_pipe(worlds=2, robots=3)
    rng = np.random.default_rng(0)
    for i in range(120):
        pipe.step(0.02 * i, 0.02, pose, z, fuel, vis, rng)
    trk = pipe.tracker
    for name in ("x", "P", "p_exist", "kind", "alive", "hits", "last_meas_t", "identity"):
        arr = getattr(trk, name)
        assert arr.flags["C_CONTIGUOUS"], f"tracker.{name} lost contiguity"
    assert trk.alive.any(), "nothing was tracked; the scene is wrong, not the invariant"


def test_the_batched_layer_does_no_per_agent_work():
    """The property that makes the rewrite worth having, asserted structurally rather than
    on a stopwatch.

    Throughput is 1.5-1.8x the scalar layer on an unloaded M3 Max (2 483 vs 1 412
    robot-steps/s at 504 fuel; docs/perception_readiness.md §2.1 has the table and
    scripts/belief_diag/batched_ab.py reproduces it), but a wall-clock assertion on shared
    hardware measures the other tenants, not this code — it read 1.34x and then 1.12x under
    two different concurrent loads. What actually has to hold is that the number of numpy
    calls per step is a function of the CAMERA count and nothing else: reintroduce a loop
    over agents and this fails, whatever the machine is doing.
    """
    from pwrdrive.belief.batched import BatchedSensorModel, BatchedTracker

    calls = {"render": 0, "update": 0, "predict": 0}
    patched = [
        ("render", BatchedSensorModel, "_render_frame"),
        ("update", BatchedTracker, "update"),
        ("predict", BatchedTracker, "_predict"),
    ]
    originals = [(cls, attr, getattr(cls, attr)) for _, cls, attr in patched]
    for name, cls, attr in patched:
        orig = getattr(cls, attr)

        def wrapper(*a, _o=orig, _n=name, **kw):
            calls[_n] += 1
            return _o(*a, **kw)

        setattr(cls, attr, wrapper)

    try:
        counts = {}
        for worlds, robots in ((1, 1), (12, 6)):
            for k in calls:
                calls[k] = 0
            pose, z, fuel, vis = _batched_scene(worlds=worlds, n_robots=6, n_fuel=200)
            pipe = _batched_pipe(worlds=worlds, robots=robots)
            rng = np.random.default_rng(0)
            for i in range(40):
                pipe.step(0.02 * i, 0.02, pose, z, fuel, vis, rng)
            counts[(worlds, robots)] = dict(calls)
    finally:
        for cls, attr, orig in originals:
            setattr(cls, attr, orig)

    small, big = counts[(1, 1)], counts[(12, 6)]
    # 72x the agents, and every call count is unchanged. A camera no agent is due for is
    # skipped entirely, so the count tracks the SHUTTER, not the tick: 4 cameras at 30 Hz
    # over 40 ticks of 0.02 s is 4 * 24 exposures, less the first two ticks, which have
    # nothing to expose at t - latency.
    assert small["render"] == big["render"]
    assert 4 * 21 <= small["render"] <= 4 * 24
    # `update` and `predict` run only when SOME agent has a usable frame, so their counts
    # are agent-independent only up to that early-out: a lone agent skips a camera whenever
    # its own frame fails the 0.95 motion-blur gate, which 72 agents effectively never all
    # do at once. Over ~90 exposures that is ~5 skips with a spread of ~2, so the bound is
    # on the mechanism, not on a per-agent cost — a real per-agent loop would show up as a
    # 72x gap, not a handful.
    assert abs(big["update"] - small["update"]) <= 15
    assert abs(big["predict"] - small["predict"]) <= 15
