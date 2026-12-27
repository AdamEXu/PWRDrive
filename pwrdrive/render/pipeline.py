"""Decoupled render pipeline: physics never blocks on rendering (DESIGN §5).

The app's 50 Hz physics loop publishes immutable :class:`RenderSnapshot`\\s (full-qpos
copies + the tick's ``State``) into a latest-wins :class:`SnapshotBus`. Render workers —
plain Python threads, each owning its OWN offscreen ``mujoco.Renderer`` — consume the
newest snapshot, rebuild kinematics into a private ``MjData`` and render, publishing
finished RGB frames back through latest-wins :class:`FrameMailbox`\\es that the app's
main loop blits. Stale snapshots/frames are dropped freely; rates are best-effort
targets, not lockstep.

Why threads (not processes), verified empirically on the target macOS machine:

* mujoco picks **CGL** GL contexts on macOS (``mujoco.cgl.GLContext``) — windowless
  offscreen contexts that can be created *and used on any thread*. The macOS
  "GL windows must live on the main thread" constraint is GLFW-window-specific and
  does not apply; a ``mujoco.Renderer`` constructed inside a worker thread renders
  correctly (verified: pixel-identical output).
* The MuJoCo Python bindings release the GIL inside the C calls, so a worker thread
  rendering flat-out does not inflate physics-tick latency on the main thread
  (measured: ~5.7 ms/tick with or without a busy render worker).
* Offscreen renders DO parallelize across threads with one GL context each
  (~2x throughput at 2 render threads, ~2.4x at 3), so worker processes would buy
  little and cost a per-process model compile + shared-memory frame plumbing.

Snapshot sufficiency (verified): the scene pose is fully determined by ``qpos`` — the
sim has no mocap bodies, and the visual rig joints (turret/wrist) are written into
qpos by core each tick. A worker restores visuals with ``mj_kinematics`` +
``mj_camlight`` (cameras/lights) on its private MjData; the resulting frame is
bit-identical to rendering the live MjData.

Shared-model note: the live ``sim.model`` is MUTATED by core at runtime (fuel parking
flips ``geom_contype``/``conaffinity``/``body_gravcomp``), so workers never touch it.
The pipeline takes ONE ``copy.deepcopy`` of the model at construction (before physics
starts) and shares it read-only across all workers — none of the mutated fields affect
rendering, and workers only ever write their own MjData.

Determinism (DESIGN §3.1) is untouched by construction: workers get read-only
snapshots produced between ``sim.step`` calls on the physics thread; nothing here can
reach the live MjData or the sim RNG streams.

Purity (DESIGN §3.0): this module lives in ``render/`` — it is a core CONSUMER. Core
itself remains display-free.
"""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# --------------------------------------------------------------------------------------
# Snapshots (physics thread -> render workers)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderSnapshot:
    """Immutable view of one control tick for the renderers.

    ``qpos`` is a private copy made on the physics thread between steps; the writer
    never mutates it after publication, so readers can use it without locking (no torn
    reads). ``state`` is the tick's ``State`` (fresh arrays each ``sim.step``, never
    mutated afterwards) for the HUD; ``labels``/``toasts`` are the HUD side-channel.
    """

    seq: int
    tick: int
    sim_time: float
    qpos: np.ndarray
    state: Any  # pwrdrive.core.sim.State (duck-typed; fakes fine in tests)
    labels: tuple[str, ...] = ()
    toasts: tuple[str, ...] = ()
    overlay: Any = None  # pwrdrive.render.hud.HudOverlayState (app-driven UX view-state)
    t_capture: float = 0.0  # time.perf_counter() at publication


def snapshot_from_sim(
    sim,
    state,
    seq: int,
    labels: Sequence[str] = (),
    toasts: Sequence[str] = (),
    overlay: Any = None,
) -> RenderSnapshot:
    """Build a snapshot from the live sim on the PHYSICS thread (between steps).

    Reads the live MjData exactly like the renderers historically did (render is a core
    consumer); the qpos copy is the entire visual state — see the module docstring.
    """
    return RenderSnapshot(
        seq=seq,
        tick=state.tick,
        sim_time=state.sim_time,
        qpos=np.array(sim._data.qpos, copy=True),  # noqa: SLF001 (render is a core consumer)
        state=state,
        labels=tuple(labels),
        toasts=tuple(toasts),
        overlay=overlay,
        t_capture=time.perf_counter(),
    )


class SnapshotBus:
    """Latest-wins snapshot mailbox: one writer (physics), many readers (workers).

    ``publish`` is a reference swap under a lock — O(1), never waits on a renderer.
    Readers block in ``wait_newer`` until a snapshot with a higher seq arrives (or
    timeout/close). Stale snapshots are simply overwritten: dropping frames is the
    design, not an error.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: RenderSnapshot | None = None
        self._closed = False

    def publish(self, snap: RenderSnapshot) -> None:
        with self._cond:
            self._latest = snap
            self._cond.notify_all()

    def latest(self) -> RenderSnapshot | None:
        with self._cond:
            return self._latest

    def wait_newer(self, last_seq: int, timeout: float) -> RenderSnapshot | None:
        """Block until a snapshot with seq > last_seq is available; None on timeout/close."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while not self._closed:
                if self._latest is not None and self._latest.seq > last_seq:
                    return self._latest
                remaining = deadline - time.perf_counter()
                if remaining <= 0 or not self._cond.wait(remaining):
                    return None
            return None

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# --------------------------------------------------------------------------------------
# Frames (render workers -> main thread)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FramePacket:
    """A finished render product + timing stamps (for the latency estimate)."""

    payload: Any  # e.g. (H, W, 3) uint8 RGB
    seq: int  # snapshot seq this was rendered from
    t_capture: float  # snapshot publication time
    t_done: float  # render completion time


class FrameMailbox:
    """Latest-wins single-slot mailbox for finished frames. ``take`` clears the slot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slot: FramePacket | None = None

    def put(self, packet: FramePacket) -> None:
        with self._lock:
            self._slot = packet

    def take(self) -> FramePacket | None:
        with self._lock:
            packet, self._slot = self._slot, None
            return packet

    def peek(self) -> FramePacket | None:
        with self._lock:
            return self._slot


# --------------------------------------------------------------------------------------
# Workers
# --------------------------------------------------------------------------------------

# setup() runs INSIDE the worker thread (GL contexts are thread-bound on creation) and
# returns (render_fn, close_fn). render_fn(snapshot) -> payload published to the
# mailbox (or None to publish nothing — e.g. feed workers that write a FeedStore).
WorkerSetup = Callable[[], tuple[Callable[[RenderSnapshot], Any], Callable[[], None] | None]]


class RenderWorker(threading.Thread):
    """Generic paced render worker over a SnapshotBus.

    Consumes only the NEWEST snapshot (latest-wins; stale ones are skipped), renders at
    most ``target_fps`` times per second, and publishes results to ``mailbox`` (if
    given). The physics thread never waits on this class: its only touchpoints are the
    bus publish (a reference swap) and the mailbox take (a reference swap).
    """

    def __init__(
        self,
        bus: SnapshotBus,
        setup: WorkerSetup,
        *,
        mailbox: FrameMailbox | None = None,
        target_fps: float | None = None,
        name: str = "render-worker",
    ) -> None:
        super().__init__(name=name, daemon=True)
        self._bus = bus
        self._setup = setup
        self._mailbox = mailbox
        self._period = (1.0 / target_fps) if target_fps else 0.0
        self._stop_evt = threading.Event()
        self._enabled = threading.Event()
        self._enabled.set()
        self.frames_rendered = 0  # perf counters (single-writer: this thread)
        self.error: BaseException | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Disabled workers idle (consuming no GL budget) until re-enabled."""
        if enabled:
            self._enabled.set()
        else:
            self._enabled.clear()

    def stop(self, join_timeout: float = 5.0) -> None:
        self._stop_evt.set()
        # Wake the bus wait; the bus may be shared, so this is a no-op close-free wake:
        # waiters use short timeouts, so just join.
        if self.is_alive():
            self.join(join_timeout)

    def run(self) -> None:  # noqa: C901 (single linear loop)
        close_fn: Callable[[], None] | None = None
        try:
            render_fn, close_fn = self._setup()
            last_seq = -1
            next_allowed = 0.0
            while not self._stop_evt.is_set() and not self._bus.closed:
                if not self._enabled.wait(timeout=0.1):
                    continue
                snap = self._bus.wait_newer(last_seq, timeout=0.1)
                if snap is None:
                    continue
                now = time.perf_counter()
                if now < next_allowed:
                    # Pace to the target rate, then re-fetch so we render the freshest
                    # snapshot available after the wait (drop the stale one).
                    time.sleep(next_allowed - now)
                    fresher = self._bus.latest()
                    if fresher is not None:
                        snap = fresher
                last_seq = snap.seq
                payload = render_fn(snap)
                t_done = time.perf_counter()
                next_allowed = max(next_allowed + self._period, t_done)
                self.frames_rendered += 1
                if self._mailbox is not None and payload is not None:
                    self._mailbox.put(FramePacket(payload, snap.seq, snap.t_capture, t_done))
        except BaseException as exc:  # noqa: BLE001 (surface worker death to the app)
            self.error = exc
        finally:
            if close_fn is not None:
                close_fn()


class FeedStore:
    """Latest-wins per-camera frame store shared by the feed workers + panel worker."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frames: dict[str, np.ndarray] = {}
        self._seq = 0
        self._closed = False

    def put(self, cam: str, rgb: np.ndarray) -> None:
        with self._cond:
            self._frames[cam] = rgb
            self._seq += 1
            self._cond.notify_all()

    def wait_newer(self, last_seq: int, timeout: float) -> tuple[int, dict[str, np.ndarray]]:
        """(seq, {cam: frame}) once seq > last_seq; (last_seq, {}) on timeout/close.

        The returned dict is a shallow copy; the frames themselves are immutable by
        convention (each render produces a fresh array).
        """
        deadline = time.perf_counter() + timeout
        with self._cond:
            while not self._closed:
                if self._seq > last_seq:
                    return self._seq, dict(self._frames)
                remaining = deadline - time.perf_counter()
                if remaining <= 0 or not self._cond.wait(remaining):
                    break
            return last_seq, {}

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# --------------------------------------------------------------------------------------
# MuJoCo-backed worker setups + the app-facing pipeline facade
# --------------------------------------------------------------------------------------


def sync_render_data(model, data, qpos: np.ndarray) -> None:
    """Restore renderable kinematics on a private MjData from a qpos snapshot.

    ``mj_kinematics`` (body/geom/site frames) + ``mj_camlight`` (camera + light frames)
    are the exact subset of the forward pipeline mjv scene building reads — no
    collision, no dynamics. Verified pixel-identical to rendering the live MjData.
    """
    import mujoco

    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)


class RenderPipeline:
    """The app's decoupled renderer set: top-down (+HUD) worker, feed workers, panel
    compositor. Owns the bus, mailboxes and threads; the app just publishes snapshots
    and takes frames.

    Threads (all daemons, all started by :meth:`start`):
      * ``topdown`` / ``driver`` — the main view + HUD composite, paced to render.fps:
        the 1600x900 ortho field, or the fixed driver-station perspective.
      * ``feeds-a/b`` — the 4 robot cameras split 2+2 (two GL contexts parallelize;
        measured ~2x the single-thread offscreen throughput), paced to render.feed_fps,
        publishing raw frames into a FeedStore.
      * ``panel``    — CPU-only compositor stacking the newest feed frames into the
        side panel (no GL); paced to render.feed_fps.
    """

    def __init__(
        self,
        sim,
        *,
        feed_robot: int | None = None,
        labels: Sequence[str] = (),
        view: str = "topdown",
        driver_alliance: str = "blue",
    ) -> None:
        """``view`` selects what the main worker renders into ``topdown_frames``:
        ``"topdown"`` (the ortho field view) or ``"driver"`` (the fixed driver-station
        perspective for ``driver_alliance``). The feed workers are independent of it."""
        from pwrdrive.render.cameras import CAMERA_ORDER

        self._sim = sim
        cfg = sim.config.render
        # One frozen model copy shared read-only by every worker (see module docstring:
        # the LIVE model is mutated by fuel parking; the copy is taken before physics
        # begins and none of the mutated fields affect rendering).
        self._model = copy.deepcopy(sim.model)

        self.bus = SnapshotBus()
        self.topdown_frames = FrameMailbox()
        self.panel_frames = FrameMailbox()
        self._seq = 0
        self._labels: tuple[str, ...] = tuple(labels)
        self._toasts: tuple[str, ...] = ()
        self._overlay: Any = None

        self._workers: list[RenderWorker] = []
        self._feed_workers: list[RenderWorker] = []

        driver = view == "driver"
        self._workers.append(
            RenderWorker(
                self.bus,
                self._driver_setup(driver_alliance) if driver else self._topdown_setup(),
                mailbox=self.topdown_frames,
                target_fps=cfg.fps,
                name="driver" if driver else "topdown",
            )
        )

        self._feed_store: FeedStore | None = None
        if feed_robot is not None:
            self._feed_store = FeedStore()
            half = len(CAMERA_ORDER) // 2
            for tag, cams in (("a", CAMERA_ORDER[:half]), ("b", CAMERA_ORDER[half:])):
                w = RenderWorker(
                    self.bus,
                    self._feeds_setup(feed_robot, cams, self._feed_store),
                    target_fps=cfg.feed_fps,
                    name=f"feeds-{tag}",
                )
                self._feed_workers.append(w)
                self._workers.append(w)
            w = RenderWorker(
                self.bus,
                self._panel_setup(feed_robot, self._feed_store),
                mailbox=self.panel_frames,
                target_fps=cfg.feed_fps,
                name="panel",
            )
            self._feed_workers.append(w)
            self._workers.append(w)

    # -- worker setups (each returns a factory run INSIDE its thread) ------------------

    def _topdown_setup(self) -> WorkerSetup:
        import mujoco

        import pwrdrive.render.static_meshes  # noqa: F401  (see FrameExport._worker_setup)

        sim = self._sim
        model = self._model
        alliance_names = sim.robot_alliance_names

        def setup():
            from pwrdrive.core.model import load_field
            from pwrdrive.render.hud import HudRenderer
            from pwrdrive.render.topdown import TopDownRenderer

            data = mujoco.MjData(model)
            td = TopDownRenderer(sim, model=model)
            fd = load_field(sim.config.field_file)
            hud = HudRenderer(
                field_length=fd.length,
                field_width=fd.width,
                margin=sim.config.render.margin,
            )

            def render(snap: RenderSnapshot):
                sync_render_data(model, data, snap.qpos)
                rgb = td.render_from(data)
                # Surface (not array) payload: the app blits it directly, skipping two
                # GIL-holding full-frame copies per frame (see HudRenderer.render_surface).
                return hud.render_surface(
                    rgb,
                    snap.state,
                    alliance_names,
                    list(snap.labels),
                    list(snap.toasts),
                    snap.overlay,
                )

            return render, td.close

        return setup

    def _driver_setup(self, alliance: str) -> WorkerSetup:
        import mujoco

        import pwrdrive.render.static_meshes  # noqa: F401  (see FrameExport._worker_setup)

        sim = self._sim
        model = self._model
        alliance_names = sim.robot_alliance_names

        def setup():
            from pwrdrive.render.driver_view import DriverViewRenderer
            from pwrdrive.render.hud import HudRenderer

            data = mujoco.MjData(model)
            dv = DriverViewRenderer(sim, alliance, model=model)
            # No world-space marks: they are projected through the top-down ortho framing
            # and would land in the wrong place on a perspective frame.
            hud = HudRenderer(world_marks=False)

            def render(snap: RenderSnapshot):
                sync_render_data(model, data, snap.qpos)
                return hud.render_surface(
                    dv.render_from(data),
                    snap.state,
                    alliance_names,
                    list(snap.labels),
                    list(snap.toasts),
                    snap.overlay,
                )

            return render, dv.close

        return setup

    def _feeds_setup(self, robot: int, cams: Sequence[str], store: FeedStore) -> WorkerSetup:
        import mujoco

        import pwrdrive.render.static_meshes  # noqa: F401  (see FrameExport._worker_setup)

        sim = self._sim
        model = self._model

        def setup():
            from pwrdrive.render.cameras import FeedRenderer

            data = mujoco.MjData(model)
            fr = FeedRenderer(sim, robot, model=model)

            def render(snap: RenderSnapshot) -> None:
                sync_render_data(model, data, snap.qpos)
                for cam in cams:
                    store.put(cam, fr.render_from(data, cam))
                return None  # frames go through the store, not the mailbox

            return render, fr.close

        return setup

    def _panel_setup(self, robot: int, store: FeedStore) -> WorkerSetup:
        cfg = self._sim.config.render

        def setup():
            from pwrdrive.render.feeds_panel import FeedsPanel

            panel = FeedsPanel(cfg.feed_panel_width, robot_index=robot)
            last = [0]

            def render(snap: RenderSnapshot):
                # Paced by the worker; recompose only when some feed actually updated.
                seq, frames = store.wait_newer(last[0], timeout=0.05)
                if not frames:
                    return None
                last[0] = seq
                return panel.render_surface(frames, robot, height=cfg.height)

            return render, None

        return setup

    # -- app-facing API -----------------------------------------------------------------

    def start(self) -> None:
        for w in self._workers:
            w.start()

    def publish(
        self, state, labels: Sequence[str] | None = None, toasts=None, overlay=None
    ) -> RenderSnapshot:
        """Publish this tick's snapshot (PHYSICS thread). O(copy qpos) — never blocks
        on any renderer. Returns the snapshot (perf scripts use the stamps).

        ``overlay`` (a HudOverlayState) carries the app-driven UX view-state (phase
        banners, help overlay, feed availability); latched like labels/toasts."""
        if labels is not None:
            self._labels = tuple(labels)
        if toasts is not None:
            self._toasts = tuple(toasts[-4:])
        if overlay is not None:
            self._overlay = overlay
        self._seq += 1
        snap = snapshot_from_sim(
            self._sim, state, self._seq, self._labels, self._toasts, self._overlay
        )
        self.bus.publish(snap)
        return snap

    def set_feeds_enabled(self, enabled: bool) -> None:
        """Feeds hidden -> their workers idle, returning GL budget to the top-down."""
        for w in self._feed_workers:
            w.set_enabled(enabled)

    def frame_counts(self) -> dict[str, int]:
        """Per-worker rendered-frame counters (perf reporting; see scripts/step5_perf.py).
        A feed worker's count is render PASSES — each pass renders that worker's cameras
        once, so it is directly the per-feed frame count for its cameras."""
        return {w.name: w.frames_rendered for w in self._workers}

    def check_health(self) -> None:
        """Re-raise the first worker crash into the caller (fail loud, not black)."""
        for w in self._workers:
            if w.error is not None:
                raise RuntimeError(f"render worker {w.name!r} died") from w.error

    def close(self) -> None:
        self.bus.close()
        if self._feed_store is not None:
            self._feed_store.close()
        for w in self._workers:
            w.stop()
