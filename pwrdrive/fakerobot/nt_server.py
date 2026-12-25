"""NT4 server publishing Sim ``State`` as a fake 4765 robot (deliverable 1).

Runs an NT4 SERVER (robotpy's ``ntcore``) on a background thread and republishes Sim
``State`` snapshots at 50 Hz so AdvantageScope / the dashboard can connect to ``localhost``
and see live match+robot telemetry as if from a real robot. Topic names mirror the ground
truth (``docs/ground_truth/robot_code.md`` AdvantageKit layout;
``docs/ground_truth/dashboard_assets.md`` dashboard topics).

Off the hot path (DESIGN §5 pattern). The app publishes each tick's ``State`` into a
latest-wins mailbox with an O(copy) hand-off (:meth:`FakeRobotNTServer.publish`); a
publisher thread drains the newest snapshot and writes NT topics at up to 50 Hz. The
physics thread never blocks on NT, never shares mutable state with it, and the sim RNG is
untouched — so determinism (DESIGN §3.1) holds identically with ``--nt`` on or off. The
snapshot the app hands over is the tick's ``State`` (fresh immutable arrays each
``sim.step``), read-only here.

Pose provenance (the critical semantics, deliverable 1):
  * ``/AdvantageKit/RealOutputs/Odometry/Pose``  — the fake-robot ODOMETRY estimate,
    integrated from chassis velocities with drift/noise (:mod:`.odometry`). NOT truth.
  * ``/AdvantageKit/RealOutputs/Global/TruePose`` — sim GROUND TRUTH, clearly TRUE.
  * ``/AdvantageKit/RealOutputs/Global/pose``     — the real extrapolator-pose topic;
    published ONLY from an injected :class:`.ExternalPoseSource` (stub now; see
    :mod:`.external_pose`).

Wire format (AdvantageScope-compatible). Poses/speeds are published as WPILib STRUCTs via
``getStructTopic`` (``struct:Pose2d`` / ``struct:Pose3d`` / ``struct:ChassisSpeeds`` type
strings) — the canonical, non-deprecated format AdvantageScope's Odometry and 3D Field
tabs auto-detect (docs.advantagescope.org/overview/legacy-formats — the number-array format
is deprecated). For maximum client compatibility every pose ALSO gets a ``*_arr`` sibling in
the documented double-array layout AdvantageScope still accepts: Pose2d = ``[x, y, thetaRad]``,
Pose3d = ``[x, y, z, qw, qx, qy, qz]``.

Purity: this is a ``core`` CONSUMER (like ``render``). ``core`` never imports it.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pwrdrive.fakerobot.external_pose import ExternalPoseSource, NullExternalPoseSource
from pwrdrive.fakerobot.odometry import OdometryConfig, OdometryIntegrator

# AdvantageKit RealOutputs root + the dashboard's match-HUD state root (ground truth).
AK_ROOT = "/AdvantageKit/RealOutputs"
HUD_ROOT = "/matchhud/state"

# NT4 default server port (AdvantageScope connects here for "localhost" / a team number).
NT4_DEFAULT_PORT = 5810

# State.match per-alliance arrays are ordered [RED, BLUE] (sim._ALLIANCE_ORDER).
_RED, _BLUE = 0, 1

# Turret fixed launch geometry (robot_code.md §8): 45 deg launch theta. The turret PositionRot
# topic the dashboard rig reads is a fraction of a full turn (rotations), signed-unit-wrapped.
_TWO_PI = 2.0 * np.pi

# Intake wrist "bottom" (deployed) / "middle" (stowed-ish) positions in ROTATIONS
# (robot_code.md §8: bottom 0 rot, middle 0.1 rot). The dashboard rig consumes WristPosition
# as a double in rotations and maps it through its own affine (dashboard_assets.md §1).
_WRIST_DEPLOYED_ROT = 0.0
_WRIST_STOWED_ROT = 0.1


class _StateBus:
    """Latest-wins single-slot state mailbox: physics thread writes, publisher thread reads.

    Mirrors the render pipeline's SnapshotBus (a reference swap under a lock — O(1), never
    waits). The publisher blocks in :meth:`wait_newer` until a fresher snapshot arrives."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._state: Any = None
        self._seq = 0
        self._closed = False

    def publish(self, state: Any) -> None:
        with self._cond:
            self._state = state
            self._seq += 1
            self._cond.notify_all()

    def wait_newer(self, last_seq: int, timeout: float) -> tuple[int, Any]:
        deadline = time.perf_counter() + timeout
        with self._cond:
            while not self._closed:
                if self._seq > last_seq:
                    return self._seq, self._state
                remaining = deadline - time.perf_counter()
                if remaining <= 0 or not self._cond.wait(remaining):
                    return last_seq, None
            return last_seq, None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed


class FakeRobotNTServer:
    """NT4 server that republishes Sim ``State`` as a fake 4765 robot at up to 50 Hz.

    Lifecycle::

        server = FakeRobotNTServer(sim, port=5810)
        server.start()                 # starts the NT4 server + publisher thread
        ...                            # app loop:
        server.publish(state)          #   once per sim.step (O(1) hand-off)
        ...
        server.close()                 # stops publisher + NT server

    ``sim`` supplies the robot count, per-robot alliance names, and (for the odometry seed)
    the config seed; only read-only accessors are used. ``external_pose`` (optional) feeds
    ``Global/pose`` — defaults to the null source (topic stays absent) until the real
    pos-extrapolator is wired in. ``dash`` adds the dashboard's ``/dash`` topics
    (:mod:`.dash_feed`), recorded to the wpilog ``dash_record`` if one is given, with the
    self-driving of ``dash_driver`` on them; ``robots_truth`` lists the other robots exactly
    instead of as our cameras see them.
    """

    def __init__(
        self,
        sim: Any,
        *,
        port: int = NT4_DEFAULT_PORT,
        publish_hz: float = 50.0,
        odometry_config: OdometryConfig | None = None,
        external_pose: ExternalPoseSource | None = None,
        server_name: str = "PWRDrive-FakeRobot",
        dash: bool = False,
        dash_record: str | Path | None = None,
        dash_driver: Any = None,
        robots_truth: bool = False,
    ) -> None:
        self._sim = sim
        self._n = sim.config.num_robots
        self._alliance_names = list(sim.robot_alliance_names)
        self._port = int(port)
        self._period = 1.0 / float(publish_hz)
        self._server_name = server_name
        self._external_pose = external_pose or NullExternalPoseSource()

        seed = int(getattr(sim.config, "seed", 0))
        odo_cfg = odometry_config or OdometryConfig()
        self._odo = [OdometryIntegrator(odo_cfg, seed=seed, robot_index=i) for i in range(self._n)]
        # Seed each odometry estimate to the robot's known start pose (a real robot seeds
        # odometry from its start pose / first fix). Read from the sim's current State.
        try:
            state0 = sim.state()
            for i in range(self._n):
                self._odo[i].reset(tuple(float(v) for v in state0.robot_pose[i]))
        except Exception:  # noqa: BLE001 (seeding is best-effort; zeros are a fine start)
            pass

        self._bus = _StateBus()
        self._thread: threading.Thread | None = None
        self._inst: Any = None
        self._pubs: dict[str, Any] = {}
        self._last_tick_seen = -1  # detect sim reset (tick goes backwards) to re-seed odom.
        self._started = False
        self._dash_enabled = dash
        self._dash_record = dash_record
        self._dash_driver = dash_driver
        self._robots_truth = robots_truth
        self.dash: Any = None

    # -- app-facing API -----------------------------------------------------------------

    @property
    def connect_string(self) -> str:
        """Human-readable connect hint for the app log (deliverable 2)."""
        return (
            f"NT4 fake-robot server on 0.0.0.0:{self._port} — connect AdvantageScope to "
            f"'localhost' (or this host's IP / team 4765) as an NT4 client"
        )

    def start(self) -> None:
        """Start the NT4 server and the publisher thread. Idempotent."""
        if self._started:
            return
        import ntcore

        # A DEDICATED NT instance (not getDefault()) so multiple servers — and repeated
        # start/stop cycles in tests — stay fully isolated, and so this observability layer
        # never fights the default instance any other code might use. A real robot process
        # owns exactly one instance; this mirrors that.
        self._inst = ntcore.NetworkTableInstance.create()
        self._own_instance = True
        self._inst.startServer(
            persist_filename="",
            listen_address="",
            port3=ntcore.NetworkTableInstance.kDefaultPort3,
            port4=self._port,
        )
        self._build_publishers()
        if self._dash_enabled:
            from pwrdrive.fakerobot.dash_feed import DashFeed

            self.dash = DashFeed(
                self._inst, self._sim, record=self._dash_record, driver=self._dash_driver,
                robots_truth=self._robots_truth,
            )
        self._started = True
        self._thread = threading.Thread(
            target=self._run, name="fakerobot-nt", daemon=True
        )
        self._thread.start()

    def publish(self, state: Any, *, human_in_auto: Sequence[bool] = ()) -> None:
        """Hand this tick's ``State`` to the publisher thread (PHYSICS thread; O(1)).

        Never blocks on NT. Safe to call every ``sim.step``; the publisher paces to
        ``publish_hz`` and drops stale snapshots. ``/dash`` is set here and not on that thread:
        a dropped snapshot is a gap in its 50 Hz, and its timestamps are the tick's.
        ``human_in_auto`` is for :meth:`.DashFeed.publish`."""
        if self.dash is not None:
            try:
                self.dash.publish(state, human_in_auto)
            except Exception as exc:  # noqa: BLE001 (a publish error must not kill the app)
                print(f"note: the /dash feed stopped ({type(exc).__name__}: {exc})")
                self._close_dash()
        self._bus.publish(state)

    def _close_dash(self) -> None:
        dash, self.dash = self.dash, None
        if dash is not None:
            dash.close()

    def close(self) -> None:
        """Stop the publisher thread and the NT4 server."""
        self._bus.close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._close_dash()
        if self._inst is not None:
            import ntcore

            try:
                self._inst.stopServer()
                if getattr(self, "_own_instance", False):
                    ntcore.NetworkTableInstance.destroy(self._inst)
            except Exception:  # noqa: BLE001 (best-effort teardown)
                pass
            self._inst = None
        self._started = False

    # -- publisher thread ---------------------------------------------------------------

    def _run(self) -> None:
        last_seq = -1
        next_allowed = 0.0
        while not self._bus.closed:
            seq, state = self._bus.wait_newer(last_seq, timeout=0.2)
            if state is None:
                continue
            now = time.perf_counter()
            if now < next_allowed:
                time.sleep(next_allowed - now)
                # Re-fetch the freshest snapshot after pacing (drop the stale one).
                seq2, state2 = self._bus.wait_newer(last_seq, timeout=0.0)
                if state2 is not None:
                    seq, state = seq2, state2
            last_seq = seq
            with contextlib.suppress(Exception):  # a publish error must not kill the app.
                self._publish_state(state)
            self._inst.flush()
            done = time.perf_counter()
            next_allowed = max(next_allowed + self._period, done)
        self._inst.flush() if self._inst is not None else None

    # -- topic construction -------------------------------------------------------------

    def _build_publishers(self) -> None:
        """Create every NT publisher once (topics are created lazily on first publish).

        Per-robot topics are namespaced by robot index only when N > 1: a single-robot
        session uses the bare real-robot names (so a lone fake robot looks exactly like the
        real one to AdvantageScope); a multi-robot session suffixes ``/Robot<i>`` under the
        per-robot subtrees to avoid collisions while keeping the match block shared."""
        from wpimath.geometry import Pose2d, Pose3d
        from wpimath.kinematics import ChassisSpeeds

        inst = self._inst
        self._Pose2d = Pose2d
        self._Pose3d = Pose3d
        self._ChassisSpeeds = ChassisSpeeds

        def struct_pub(name: str, typ: Any):
            self._pubs[name] = inst.getStructTopic(name, typ).publish()

        def darr_pub(name: str):
            self._pubs[name] = inst.getDoubleArrayTopic(name).publish()

        def dbl_pub(name: str):
            self._pubs[name] = inst.getDoubleTopic(name).publish()

        def bool_pub(name: str):
            self._pubs[name] = inst.getBooleanTopic(name).publish()

        def int_pub(name: str):
            self._pubs[name] = inst.getIntegerTopic(name).publish()

        def str_pub(name: str):
            self._pubs[name] = inst.getStringTopic(name).publish()

        # Per-robot topics.
        for i in range(self._n):
            p = self._robot_prefix(i)
            # Pose channels (struct + double-array sibling) — honest provenance.
            struct_pub(f"{p}/Odometry/Pose", Pose2d)
            darr_pub(f"{p}/Odometry/Pose_arr")
            struct_pub(f"{p}/Global/TruePose", Pose2d)
            darr_pub(f"{p}/Global/TruePose_arr")
            struct_pub(f"{p}/Global/TruePose3d", Pose3d)
            darr_pub(f"{p}/Global/TruePose3d_arr")
            # Global/pose (extrapolator seam) — struct + array, updated only when the
            # external source supplies a value.
            struct_pub(f"{p}/Global/pose", Pose2d)
            darr_pub(f"{p}/Global/pose_arr")
            # Chassis speeds (module-less), struct + array.
            struct_pub(f"{p}/Drivetrain/ChassisSpeeds", ChassisSpeeds)
            darr_pub(f"{p}/Drivetrain/ChassisSpeeds_arr")
            # Mechanism joint topics the dashboard robot-rig reads (dashboard_assets.md §1).
            dbl_pub(f"{p}/Turret/PositionRot")
            dbl_pub(f"{p}/IntakeSubsystem/WristPosition")
            # Flow-through path / hopper occupancy + intake-impact telemetry.
            int_pub(f"{p}/Mechanism/PathOccupancy")
            bool_pub(f"{p}/IntakeSubsystem/Deployed")
            int_pub(f"{p}/Mechanism/IntakeImpacts")
            dbl_pub(f"{p}/Mechanism/IntakeDamage")
            # Shooter telemetry, matching the real ShooterSubsystem topic names. VelocityRPM
            # is the two wheels' MEAN, as on the robot — which is why IsSpunUp is published
            # separately rather than derived from it (they diverge by up to 435 RPM).
            dbl_pub(f"{p}/Shooter/VelocityRPM")
            dbl_pub(f"{p}/Shooter/TargetRPM")
            bool_pub(f"{p}/Shooter/IsSpunUp")
            dbl_pub(f"{p}/Turret/ErrorRot")

        # Match block (shared) under a sensible MatchStatus tree (deliverable 1).
        m = f"{AK_ROOT}/MatchStatus"
        int_pub(f"{m}/MatchState")
        int_pub(f"{m}/Period")
        int_pub(f"{m}/Shift")
        bool_pub(f"{m}/Running")
        dbl_pub(f"{m}/ClockSeconds")
        dbl_pub(f"{m}/ElapsedSeconds")
        bool_pub(f"{m}/GameDataLatched")
        int_pub(f"{m}/GameData")
        for tag in ("Red", "Blue"):
            int_pub(f"{m}/{tag}/HubStatus")
            bool_pub(f"{m}/{tag}/HubActive")
            dbl_pub(f"{m}/{tag}/HubDeactivatedAt")
            int_pub(f"{m}/{tag}/MatchPoints")
            int_pub(f"{m}/{tag}/AutoFuel")
            int_pub(f"{m}/{tag}/TeleopFuel")
            int_pub(f"{m}/{tag}/TowerPoints")
            int_pub(f"{m}/{tag}/FoulPoints")
            int_pub(f"{m}/{tag}/RankingPoints")

        # Dashboard match-HUD topics (dashboard_assets.md): pose + alliance for the minimap.
        # These track ROBOT 0 (the primary/human robot) — the dashboard shows one robot.
        dbl_pub(f"{HUD_ROOT}/robot_pose_x_m")
        dbl_pub(f"{HUD_ROOT}/robot_pose_y_m")
        dbl_pub(f"{HUD_ROOT}/robot_heading_rad")
        bool_pub(f"{HUD_ROOT}/is_red_alliance")
        int_pub(f"{HUD_ROOT}/match_phase")

    def _robot_prefix(self, i: int) -> str:
        """AdvantageKit RealOutputs prefix for robot ``i``.

        Single-robot session -> the bare real-robot names (a lone fake robot is
        indistinguishable from the real one). Multi-robot -> per-robot ``/Robot<i>`` subtree
        so the six sandbox robots don't collide."""
        if self._n == 1:
            return AK_ROOT
        return f"{AK_ROOT}/Robot{i}"

    # -- per-tick publish ---------------------------------------------------------------

    def _publish_state(self, state: Any) -> None:
        import ntcore

        now_us = ntcore._now()
        pubs = self._pubs
        Pose2d = self._Pose2d
        Pose3d = self._Pose3d
        Rotation2d = _rotation2d()
        Rotation3d = _rotation3d()

        # Detect a sim reset (tick went backwards / to 0) and re-seed odometry to the fresh
        # start pose so the estimate restarts with the run (deterministic).
        tick = int(state.tick)
        if tick < self._last_tick_seen or tick == 0:
            for i in range(self._n):
                self._odo[i].reset(tuple(float(v) for v in state.robot_pose[i]))
        self._last_tick_seen = tick

        for i in range(self._n):
            p = self._robot_prefix(i)
            x, y, yaw = (float(v) for v in state.robot_pose[i])
            z = float(state.robot_z[i])
            qw, qx, qy, qz = (float(v) for v in state.robot_quat[i])

            # --- Ground truth pose (clearly TRUE) ---
            true2d = Pose2d(x, y, Rotation2d(yaw))
            pubs[f"{p}/Global/TruePose"].set(true2d, now_us)
            pubs[f"{p}/Global/TruePose_arr"].set([x, y, yaw], now_us)
            true3d = Pose3d(x, y, z, Rotation3d(_quat(qw, qx, qy, qz)))
            pubs[f"{p}/Global/TruePose3d"].set(true3d, now_us)
            pubs[f"{p}/Global/TruePose3d_arr"].set([x, y, z, qw, qx, qy, qz], now_us)

            # --- Odometry estimate (NOT truth: integrated chassis vel + drift) ---
            # World-frame chassis twist from State.robot_vel (linear xy + angular z).
            vx = float(state.robot_vel[i, 0])
            vy = float(state.robot_vel[i, 1])
            omega = float(state.robot_vel[i, 5])
            ox, oy, oyaw = self._odo[i].update(vx, vy, omega)
            pubs[f"{p}/Odometry/Pose"].set(Pose2d(ox, oy, Rotation2d(oyaw)), now_us)
            pubs[f"{p}/Odometry/Pose_arr"].set([ox, oy, oyaw], now_us)

            # --- Chassis speeds (module-less) ---
            pubs[f"{p}/Drivetrain/ChassisSpeeds"].set(
                self._ChassisSpeeds(vx, vy, omega), now_us
            )
            pubs[f"{p}/Drivetrain/ChassisSpeeds_arr"].set([vx, vy, omega], now_us)

            # --- Global/pose from the external extrapolator seam (only if supplied) ---
            ext = self._external_pose.poll(i, now_us)
            if ext is not None:
                ts = ext.timestamp_us if ext.timestamp_us is not None else now_us
                pubs[f"{p}/Global/pose"].set(
                    Pose2d(ext.x, ext.y, Rotation2d(ext.yaw)), ts
                )
                pubs[f"{p}/Global/pose_arr"].set([ext.x, ext.y, ext.yaw], ts)

            # --- Mechanism joints (dashboard rig topics) ---
            hopper = int(state.robot_hopper[i])
            deployed = bool(state.robot_intake_down[i]) or hopper > 0
            pubs[f"{p}/Turret/PositionRot"].set(
                self._turret_rot(state, i, x, y, yaw, hopper), now_us
            )
            pubs[f"{p}/IntakeSubsystem/WristPosition"].set(
                _WRIST_DEPLOYED_ROT if deployed else _WRIST_STOWED_ROT, now_us
            )
            pubs[f"{p}/Mechanism/PathOccupancy"].set(hopper, now_us)
            pubs[f"{p}/IntakeSubsystem/Deployed"].set(deployed, now_us)
            pubs[f"{p}/Mechanism/IntakeImpacts"].set(int(state.robot_intake_impacts[i]), now_us)
            pubs[f"{p}/Mechanism/IntakeDamage"].set(
                float(state.robot_intake_damage[i]), now_us
            )
            rpm = getattr(state, "robot_flywheel_rpm", None)
            if rpm is not None and i < len(rpm):
                pubs[f"{p}/Shooter/VelocityRPM"].set(float(np.mean(rpm[i])), now_us)
                pubs[f"{p}/Shooter/TargetRPM"].set(float(state.robot_flywheel_sp[i]), now_us)
                pubs[f"{p}/Shooter/IsSpunUp"].set(bool(state.robot_spun_up[i]), now_us)
                pubs[f"{p}/Turret/ErrorRot"].set(
                    float(state.robot_turret_err[i]) / _TWO_PI, now_us
                )

        self._publish_match(state, now_us)
        self._publish_hud(state, now_us)

    def _turret_rot(self, state: Any, i: int, x: float, y: float, yaw: float, hopper: int) -> float:
        """Turret angle as a fraction of a turn (rotations) for the dashboard rig.

        The SIMULATED turret azimuth (core/shooter.py) — the same quantity the real
        `Turret/PositionRot` reports, so the dashboard shows the tracking lag rather than a
        recomputed bearing. Pre-V5 states fall back to the bearing they used to carry. The
        dashboard reads rotations (dashboard_assets.md §1), signed-unit-wrapped."""
        turret = getattr(state, "robot_turret", None)
        if turret is not None and i < len(turret):
            rot = float(turret[i]) / _TWO_PI
            return rot - np.floor(rot + 0.5)
        if hopper <= 0:
            return 0.0
        alliance = self._alliance_names[i] if i < len(self._alliance_names) else "blue"
        hub = self._hub_xy(alliance)
        if hub is None:
            return 0.0
        world_bearing = float(np.arctan2(hub[1] - y, hub[0] - x))
        ang = _wrap_pi(world_bearing - yaw)  # robot-frame bearing to hub.
        rot = ang / _TWO_PI
        return rot - np.floor(rot + 0.5)  # signed-unit wrap into [-0.5, 0.5).

    def _hub_xy(self, alliance: str) -> tuple[float, float] | None:
        """Own-hub (x, y) for an alliance, cached from the field. None if unavailable."""
        cache = getattr(self, "_hub_cache", None)
        if cache is None:
            cache = {}
            try:
                from pwrdrive.core.model import load_field

                fd = load_field(self._sim.config.field_file)
                for a in ("red", "blue"):
                    c = fd.hub(a)["center"]
                    cache[a] = (float(c[0]), float(c[1]))
            except Exception:  # noqa: BLE001 (turret tracking is cosmetic; degrade to 0)
                cache = {}
            self._hub_cache = cache
        return cache.get(alliance)

    def _publish_match(self, state: Any, now_us: int) -> None:
        m = f"{AK_ROOT}/MatchStatus"
        mb = state.match
        pubs = self._pubs
        pubs[f"{m}/MatchState"].set(int(mb.match_state), now_us)
        pubs[f"{m}/Period"].set(int(mb.period), now_us)
        pubs[f"{m}/Shift"].set(int(mb.shift), now_us)
        pubs[f"{m}/Running"].set(bool(mb.running), now_us)
        pubs[f"{m}/ClockSeconds"].set(float(mb.clock), now_us)
        pubs[f"{m}/ElapsedSeconds"].set(float(mb.elapsed), now_us)
        pubs[f"{m}/GameDataLatched"].set(bool(mb.game_data_latched), now_us)
        pubs[f"{m}/GameData"].set(int(mb.game_data), now_us)
        for tag, idx in (("Red", _RED), ("Blue", _BLUE)):
            pubs[f"{m}/{tag}/HubStatus"].set(int(mb.hub_status[idx]), now_us)
            pubs[f"{m}/{tag}/HubActive"].set(bool(mb.hub_active[idx]), now_us)
            pubs[f"{m}/{tag}/HubDeactivatedAt"].set(float(mb.hub_deactivated_at[idx]), now_us)
            pubs[f"{m}/{tag}/MatchPoints"].set(int(mb.match_points[idx]), now_us)
            pubs[f"{m}/{tag}/AutoFuel"].set(int(mb.auto_fuel[idx]), now_us)
            pubs[f"{m}/{tag}/TeleopFuel"].set(int(mb.teleop_fuel[idx]), now_us)
            pubs[f"{m}/{tag}/TowerPoints"].set(int(mb.tower_points[idx]), now_us)
            pubs[f"{m}/{tag}/FoulPoints"].set(int(mb.foul_points[idx]), now_us)
            pubs[f"{m}/{tag}/RankingPoints"].set(int(mb.rp_total[idx]), now_us)

    def _publish_hud(self, state: Any, now_us: int) -> None:
        """Dashboard match-HUD topics for robot 0 (dashboard_assets.md)."""
        if self._n == 0:
            return
        pubs = self._pubs
        x, y, yaw = (float(v) for v in state.robot_pose[0])
        pubs[f"{HUD_ROOT}/robot_pose_x_m"].set(x, now_us)
        pubs[f"{HUD_ROOT}/robot_pose_y_m"].set(y, now_us)
        pubs[f"{HUD_ROOT}/robot_heading_rad"].set(yaw, now_us)
        is_red = self._alliance_names[0] == "red" if self._alliance_names else False
        pubs[f"{HUD_ROOT}/is_red_alliance"].set(bool(is_red), now_us)
        pubs[f"{HUD_ROOT}/match_phase"].set(int(state.match.match_state), now_us)


# -- small helpers (imported lazily so the module imports without wpimath in pure paths) --


def _rotation2d():
    from wpimath.geometry import Rotation2d

    return Rotation2d


def _rotation3d():
    from wpimath.geometry import Rotation3d

    return Rotation3d


def _quat(qw: float, qx: float, qy: float, qz: float):
    """Build a wpimath Quaternion (w, x, y, z) for a Rotation3d."""
    from wpimath.geometry import Quaternion

    return Quaternion(qw, qx, qy, qz)


def _wrap_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi
