"""Perception-in-the-loop orchestration: one object that closes the whole loop.

``PerceptionStack`` wires the four finished components together (perception_plan.md §5):

  * **frames out** — :class:`~pwrdrive.perception.frame_export.FrameExport` (real
    intrinsics + distortion, 30 fps) → :class:`~pwrdrive.perception.bridge.FeederSink`
    (MJPG/TCP) → in-VM receivers → ``/dev/video10``/``11`` → the REAL april-server.
  * **odometry out** — the fake-robot :class:`~pwrdrive.fakerobot.odometry.
    OdometryIntegrator` (the DRIFTING estimate, never sim truth) → the real
    ``GeneralSensorData``/``OdometryData`` proto on ``robot/odometry`` at ~50 Hz
    (:class:`~pwrdrive.fakerobot.autobahn_bridge.AutobahnBridge`).
  * **pose in** — ``pos-extrapolator/robot-position`` (the real EKF's fused pose) →
    :class:`~pwrdrive.fakerobot.autobahn_bridge.ExtrapolatorPoseSource` →
    ``Global/pose`` on the fake-robot NT4 server (AdvantageScope-visible).

Observation-only by construction: everything here consumes immutable ``State``
snapshots / qpos copies off the physics hot path (the FrameExport worker pattern, the
NT bus, an asyncio thread). Physics is bit-identical with the stack on or off
(tests/test_perception_loop.py).

Two run shapes:
  * **windowed** — ``pwrdrive run --perception``: the app calls :meth:`attach` (the
    export rides the render pipeline's SnapshotBus) and :meth:`on_tick` per step.
  * **headless** — :meth:`start_headless` builds a private SnapshotBus + model copy +
    paced RenderWorker (no pygame, no pipeline); :func:`run_perception_headless` is the
    CLI/test entry that drives a scripted session with real-time pacing (the VMs' EKF
    and detectors run on wall clock, so the sim must too).

Note on the two odometry drift instances: the NT server publishes ``Odometry/Pose``
from its OWN integrator (display channel); the stack publishes ``robot/odometry`` from
THIS integrator (the EKF's input). Both are seeded identically and equally honest, but
they draw independent noise — the authoritative stream for perception is this one.
"""

from __future__ import annotations

import contextlib
import copy
import time
from dataclasses import dataclass, field
from typing import Any

from pwrdrive.fakerobot.autobahn_bridge import (
    PI_MAIN_AUTOBAHN,
    AutobahnBridge,
    sample_from_estimates,
)
from pwrdrive.fakerobot.odometry import TICK_DT, OdometryConfig, OdometryIntegrator
from pwrdrive.perception.bridge import DEFAULT_CAMERA_ENDPOINTS, FeederSink
from pwrdrive.perception.frame_export import FrameExport, FrameExportConfig, FrameSink


@dataclass(frozen=True)
class PerceptionStackConfig:
    """Knobs for the perception stack (defaults = the emulated Pi network topology)."""

    autobahn_host: str = PI_MAIN_AUTOBAHN[0]
    autobahn_port: int = PI_MAIN_AUTOBAHN[1]
    camera_endpoints: dict[str, tuple[str, int]] = field(
        default_factory=lambda: dict(DEFAULT_CAMERA_ENDPOINTS)
    )
    frame_rate_hz: float = 30.0
    robot: int = 0
    jpeg_quality: int = 90
    pose_max_age_s: float = 0.5
    nt: bool = True  # start the fake-robot NT4 server (Global/pose goes live)
    nt_port: int | None = None
    odometry: OdometryConfig = field(default_factory=OdometryConfig)
    status_interval_s: float = 5.0


class PerceptionStack:
    """Owns + orchestrates the full perception loop for one sim (see module docstring).

    Lifecycle::

        stack = PerceptionStack(sim)                 # light; no I/O yet
        stack.start()                                # autobahn connect + NT server up
        worker = stack.attach(pipeline)              # windowed: ride the app pipeline
        # -- or --
        stack.start_headless()                       # headless: private bus + worker
        ...
        stack.on_tick(state)                         # physics thread, once per sim.step
        stack.publish_snapshot(state)                # headless only: feed the export
        ...
        stack.close()
    """

    def __init__(
        self,
        sim: Any,
        config: PerceptionStackConfig | None = None,
        *,
        sink: FrameSink | None = None,
        bridge: AutobahnBridge | None = None,
    ) -> None:
        self._sim = sim
        self.config = config or PerceptionStackConfig()
        cfg = self.config

        # Frames out. An injected sink/bridge (tests) replaces the real transport.
        self.sink: FrameSink = sink if sink is not None else FeederSink(
            cfg.camera_endpoints, jpeg_quality=cfg.jpeg_quality
        )
        self.export = FrameExport(
            sim=sim,
            sink=self.sink,
            config=FrameExportConfig(
                rate_hz=cfg.frame_rate_hz, robot=cfg.robot, jpeg_quality=cfg.jpeg_quality
            ),
        )

        # Odometry out / pose in.
        self.bridge = bridge if bridge is not None else AutobahnBridge(
            cfg.autobahn_host, cfg.autobahn_port, pose_max_age_s=cfg.pose_max_age_s
        )

        # The drifting odometry estimate the EKF consumes (robot0; never truth).
        seed = int(getattr(sim.config, "seed", 0))
        self._odo = OdometryIntegrator(cfg.odometry, seed=seed, robot_index=cfg.robot)
        # Seed to the robot's known start pose (a real robot seeds odometry pre-match);
        # a sim reset re-seeds in on_tick. Best-effort: zeros are a fine start.
        with contextlib.suppress(Exception):
            self._odo.reset(tuple(float(v) for v in sim.state().robot_pose[cfg.robot]))
        self._odo_prev: tuple[float, float, float] | None = None
        self._last_tick_seen = -1

        self._nt_server: Any = None
        self._headless_bus: Any = None
        self._headless_worker: Any = None
        self._headless_seq = 0
        self._worker: Any = None
        self._started = False
        # status-line rate baseline: (wall, {counter: value})
        self._status_prev: tuple[float, dict[str, float]] | None = None

    # -- lifecycle ------------------------------------------------------------------------

    def start(self, *, connect_timeout: float = 5.0) -> None:
        """Connect the autobahn bridge and start the NT server (idempotent)."""
        if self._started:
            return
        self.bridge.start(timeout=connect_timeout)
        if self.config.nt:
            from pwrdrive.fakerobot.nt_server import NT4_DEFAULT_PORT, FakeRobotNTServer

            self._nt_server = FakeRobotNTServer(
                self._sim,
                port=self.config.nt_port or NT4_DEFAULT_PORT,
                external_pose=self.bridge.pose_source,
            )
            self._nt_server.start()
        self._started = True

    def attach(self, pipeline) -> Any:
        """Windowed path: register the export worker on the app pipeline's bus."""
        self._worker = self.export.attach(pipeline)
        return self._worker

    def start_headless(self) -> None:
        """Headless path: private SnapshotBus + frozen model copy + paced export worker.

        Mirrors what RenderPipeline does for the windowed app, minus the display workers:
        the model copy is taken before use and shared read-only with the export worker
        (which is also where the tag kill-switch flips geom groups — private to this copy,
        so nothing else even renders differently)."""
        from pwrdrive.render.pipeline import RenderWorker, SnapshotBus

        model = copy.deepcopy(self._sim.model)
        self._headless_bus = SnapshotBus()
        self._headless_worker = RenderWorker(
            self._headless_bus,
            self.export._worker_setup(model),  # noqa: SLF001 (the export's own setup hook)
            target_fps=self.config.frame_rate_hz,
            name="perception-export",
        )
        self._headless_worker.start()

    def publish_snapshot(self, state: Any) -> None:
        """Headless only: publish this tick's qpos snapshot to the export worker."""
        if self._headless_bus is None:
            return
        from pwrdrive.render.pipeline import snapshot_from_sim

        self._headless_seq += 1
        self._headless_bus.publish(snapshot_from_sim(self._sim, state, self._headless_seq))

    def check_health(self) -> None:
        """Fail loud if the headless export worker died (windowed uses pipeline health)."""
        w = self._headless_worker
        if w is not None and w.error is not None:
            raise RuntimeError("perception export worker died") from w.error

    def close(self) -> None:
        if self._headless_bus is not None:
            self._headless_bus.close()
        if self._headless_worker is not None:
            self._headless_worker.stop()
            self._headless_worker = None
        if self._nt_server is not None:
            self._nt_server.close()
            self._nt_server = None
        self.bridge.close()
        close = getattr(self.sink, "close", None)
        if close is not None:
            close()
        self._started = False

    # -- per-tick (physics thread) ----------------------------------------------------------

    def on_tick(self, state: Any) -> None:
        """Advance the odometry estimate + publish it; feed the NT server. O(small).

        Call once per ``sim.step`` (50 Hz). Never blocks: the autobahn publish is a
        threadsafe enqueue, the NT publish is a mailbox swap."""
        tick = int(state.tick)
        if tick < self._last_tick_seen or tick == 0:
            # Sim reset: re-seed the estimate to the fresh start pose (like a real robot
            # seeding odometry pre-match).
            self._odo.reset(tuple(float(v) for v in state.robot_pose[self.config.robot]))
            self._odo_prev = self._odo.pose
        self._last_tick_seen = tick

        i = self.config.robot
        vx = float(state.robot_vel[i, 0])
        vy = float(state.robot_vel[i, 1])
        omega = float(state.robot_vel[i, 5])
        prev = self._odo_prev if self._odo_prev is not None else self._odo.pose
        pose = self._odo.update(vx, vy, omega)
        self._odo_prev = pose
        self.bridge.publish_odometry(sample_from_estimates(prev, pose, TICK_DT))

        if self._nt_server is not None:
            self._nt_server.publish(state)

    # -- E2E kill-switch ---------------------------------------------------------------------

    def set_tags_visible(self, visible: bool) -> None:
        """Hide/show AprilTags in the EXPORTED camera frames (visual-only; §6.3)."""
        self.export.set_tags_visible(visible)

    # -- observability -----------------------------------------------------------------------

    @property
    def odometry_pose(self) -> tuple[float, float, float]:
        """The current drifting odometry estimate (x, y, yaw)."""
        return self._odo.pose

    def status_line(self) -> str:
        """One-line loop health: frames/s per cam, tags/s, poses/s, last pose age.

        Rates are deltas since the previous call (call it on a steady interval)."""
        now = time.time()
        b = self.bridge.stats()
        sink_stats = getattr(self.sink, "stats", lambda: {"cameras": {}})()
        counters: dict[str, float] = {
            "tags": float(b["tags_received"]),
            "poses": float(b["poses_received"]),
            "odom": float(b["odometry_sent"]),
        }
        for cam, cs in sink_stats.get("cameras", {}).items():
            counters[f"cam:{cam}"] = float(cs["sent"])

        prev = self._status_prev
        self._status_prev = (now, counters)
        if prev is None:
            return "perception: warming up (rates need two samples)"
        dt = max(now - prev[0], 1e-6)

        def rate(key: str) -> float:
            return (counters.get(key, 0.0) - prev[1].get(key, 0.0)) / dt

        cams = " ".join(
            f"{cam.split('_')[0][0]}{cam.split('_')[1][0]}:{rate(f'cam:{cam}'):.0f}"
            for cam in sorted(sink_stats.get("cameras", {}))
        )
        age = b["last_pose_age_s"]
        age_s = "never" if age is None else f"{age * 1000:.0f}ms"
        conn = "up" if b["connected"] else "DOWN"
        return (
            f"perception: frames/s [{cams}] | tags/s {rate('tags'):.1f} | "
            f"poses/s {rate('poses'):.1f} | odom/s {rate('odom'):.0f} | "
            f"last pose {age_s} | autobahn {conn}"
        )


# --------------------------------------------------------------------------------------
# Headless scripted session (the CLI --perception --headless path + the E2E harness)
# --------------------------------------------------------------------------------------


@dataclass
class TickRecord:
    """Per-tick scoring record: truth is used ONLY here, never fed anywhere."""

    t: float  # session time (s, wall-clock based)
    tick: int
    truth: tuple[float, float, float]
    odom: tuple[float, float, float]
    ext: tuple[float, float, float] | None  # newest extrapolator fix (or None)
    ext_age_s: float | None
    tags_total: int  # cumulative apriltag/tag messages seen
    tags_visible: bool  # kill-switch state this tick


def run_perception_headless(
    config,
    duration_s: float,
    *,
    stack_config: PerceptionStackConfig | None = None,
    command_fn=None,
    kill_switch: tuple[float, float] | None = None,
    status_every_s: float | None = 5.0,
    realtime: bool = True,
) -> list[TickRecord]:
    """Drive a scripted, REAL-TIME headless session with the full perception loop.

    ``command_fn(t) -> (vx, vy, omega)`` scripts robot0 (default: a slow tag-facing
    weave). ``kill_switch=(t_off, t_on)`` hides the tags in the exported frames during
    that window (§6.3). Returns per-tick :class:`TickRecord`\\s for scoring. The sim
    runs in practice/PRE-MATCH free-drive (no match FSM interference) paced to the wall
    clock, because the Pis' detectors + EKF live on wall time.
    """
    from pwrdrive.app.cli import _try_build_visual
    from pwrdrive.core.sim import Controls, Sim

    if not config.render.meshes:
        # Headless configs default to primitives; perception REQUIRES the real meshes +
        # tag panels (the cameras only exist in the MJCF when the CAD build is present).
        config = config.model_copy(
            update={"render": config.render.model_copy(update={"meshes": True})}
        )
    visual = _try_build_visual(config)
    if visual is None:
        raise RuntimeError("perception needs the CAD build cache (run `make assets`)")
    sim = Sim(config, visual=visual)
    state = sim.reset(config.seed)

    stack = PerceptionStack(sim, stack_config)
    stack.start()
    stack.start_headless()

    if command_fn is None:
        command_fn = default_weave_command

    n = config.num_robots
    ticks = int(round(duration_s / TICK_DT))
    records: list[TickRecord] = []
    next_status = status_every_s or 0.0
    t0 = time.perf_counter()
    try:
        for k in range(ticks):
            t = k * TICK_DT
            vx, vy, om = command_fn(t)
            controls = Controls.zeros(n)
            controls.chassis[0, 0] = vx
            controls.chassis[0, 1] = vy
            controls.chassis[0, 2] = om

            if kill_switch is not None:
                t_off, t_on = kill_switch
                stack.set_tags_visible(not (t_off <= t < t_on))

            state = sim.step(controls)
            stack.on_tick(state)
            stack.publish_snapshot(state)
            stack.check_health()

            fix = stack.bridge.pose_source.latest()
            records.append(
                TickRecord(
                    t=t,
                    tick=int(state.tick),
                    truth=tuple(float(v) for v in state.robot_pose[0]),
                    odom=stack.odometry_pose,
                    ext=None if fix is None else (fix.x, fix.y, fix.yaw),
                    ext_age_s=None if fix is None else max(time.time() - fix.recv_wall, 0.0),
                    tags_total=stack.bridge.tags_received,
                    tags_visible=stack.export.tags_visible,
                )
            )

            if status_every_s and t >= next_status:
                print(f"[{t:6.1f}s] {stack.status_line()}", flush=True)
                next_status += status_every_s

            if realtime:
                sleep = (t0 + (k + 1) * TICK_DT) - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        stack.close()
    return records


def default_weave_command(t: float) -> tuple[float, float, float]:
    """A slow, tag-friendly weave: gentle translation + slow heading sweep so multiple
    cameras keep tags in view while the pose keeps changing (exercises the EKF)."""
    import math

    vx = 0.8 * math.sin(2.0 * math.pi * t / 14.0)
    vy = 0.5 * math.sin(2.0 * math.pi * t / 9.0 + 1.0)
    om = 0.25 * math.sin(2.0 * math.pi * t / 17.0)
    return (vx, vy, om)
