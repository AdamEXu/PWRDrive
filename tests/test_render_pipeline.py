"""Decoupled render pipeline (render/pipeline.py, DESIGN §5): physics never blocks on
rendering, snapshots are torn-read-free, stale frames drop freely, and attaching the
pipeline changes NOTHING about the physics trajectory (determinism, DESIGN §3.1).

All headless-safe: workers here use fake render functions (no GL, no meshes) — the
GL-backed setups are exercised by the app and scripts/step5_perf.py on the target
machine.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from pwrdrive.render.pipeline import (
    FeedStore,
    FrameMailbox,
    FramePacket,
    RenderSnapshot,
    RenderWorker,
    SnapshotBus,
    snapshot_from_sim,
)


def _snap(seq: int, qpos_val: float | None = None, n: int = 64) -> RenderSnapshot:
    """A snapshot whose qpos is uniformly filled with its own seq (or qpos_val), so any
    torn read (mix of two publications) is detectable as a non-uniform array."""
    return RenderSnapshot(
        seq=seq,
        tick=seq,
        sim_time=seq * 0.02,
        qpos=np.full(n, float(seq if qpos_val is None else qpos_val)),
        state=None,
        t_capture=time.perf_counter(),
    )


# --------------------------------------------------------------------------------------
# SnapshotBus
# --------------------------------------------------------------------------------------


def test_snapshot_bus_latest_wins():
    bus = SnapshotBus()
    assert bus.latest() is None
    assert bus.wait_newer(-1, timeout=0.01) is None  # empty: times out, no crash
    for s in range(5):
        bus.publish(_snap(s))
    got = bus.wait_newer(-1, timeout=0.1)
    assert got is not None and got.seq == 4  # intermediate snapshots dropped
    # Nothing newer than 4 -> timeout.
    assert bus.wait_newer(4, timeout=0.02) is None
    bus.close()
    assert bus.wait_newer(-1, timeout=0.1) is None  # closed bus never blocks forever


def test_snapshot_bus_no_torn_reads_under_writer_stress():
    """Writer thread publishes self-describing snapshots flat-out; readers must only
    ever observe internally-consistent (uniform) qpos arrays with monotonic seqs."""
    bus = SnapshotBus()
    stop = threading.Event()
    published = [0]

    def writer():
        seq = 0
        while not stop.is_set():
            seq += 1
            bus.publish(_snap(seq, n=512))
            published[0] = seq

    errors: list[str] = []

    def reader():
        last = -1
        while not stop.is_set():
            snap = bus.wait_newer(last, timeout=0.05)
            if snap is None:
                continue
            q = snap.qpos
            if not np.all(q == q[0]):
                errors.append(f"torn read at seq {snap.seq}")
                return
            if q[0] != float(snap.seq):
                errors.append(f"payload/seq mismatch: {q[0]} vs {snap.seq}")
                return
            if snap.seq <= last:
                errors.append(f"seq went backwards: {snap.seq} after {last}")
                return
            last = snap.seq

    w = threading.Thread(target=writer, daemon=True)
    readers = [threading.Thread(target=reader, daemon=True) for _ in range(3)]
    w.start()
    for r in readers:
        r.start()
    time.sleep(0.5)
    stop.set()
    w.join(2)
    for r in readers:
        r.join(2)
    assert not errors, errors
    assert published[0] > 100  # the stress actually stressed


# --------------------------------------------------------------------------------------
# FrameMailbox / FeedStore
# --------------------------------------------------------------------------------------


def test_frame_mailbox_latest_wins_and_take_clears():
    mb = FrameMailbox()
    assert mb.take() is None
    for s in range(3):
        mb.put(FramePacket(payload=s, seq=s, t_capture=0.0, t_done=0.0))
    pkt = mb.take()
    assert pkt is not None and pkt.seq == 2  # older frames dropped
    assert mb.take() is None  # take clears the slot


def test_feed_store_accumulates_latest_per_camera():
    store = FeedStore()
    a1 = np.zeros((2, 2, 3), dtype=np.uint8)
    a2 = np.ones((2, 2, 3), dtype=np.uint8)
    store.put("front_left", a1)
    store.put("rear_left", a1)
    store.put("front_left", a2)  # newer frame replaces
    seq, frames = store.wait_newer(0, timeout=0.1)
    assert seq == 3
    assert set(frames) == {"front_left", "rear_left"}
    assert frames["front_left"] is a2
    # No news -> times out without blocking forever; close() unblocks waiters.
    assert store.wait_newer(seq, timeout=0.02) == (seq, {})
    store.close()
    assert store.wait_newer(seq, timeout=5.0) == (seq, {})  # returns immediately


# --------------------------------------------------------------------------------------
# RenderWorker: physics never blocks, stale frames drop, pacing
# --------------------------------------------------------------------------------------


def _worker(bus, mailbox, render_fn, **kw):
    def setup():
        return render_fn, None

    return RenderWorker(bus, setup, mailbox=mailbox, **kw)


def test_physics_publisher_never_blocks_on_slow_renderer():
    """A renderer 5x slower than the tick must not stretch the publish path: publishes
    are reference swaps, and the worker just drops the snapshots it can't keep up with."""
    bus = SnapshotBus()
    mailbox = FrameMailbox()
    rendered = []

    def slow_render(snap: RenderSnapshot):
        time.sleep(0.1)  # 100 ms per frame vs 5 ms publish cadence
        rendered.append(snap.seq)
        return snap.seq

    w = _worker(bus, mailbox, slow_render, name="slow")
    w.start()
    try:
        publish_times = []
        n = 100
        for s in range(1, n + 1):
            t0 = time.perf_counter()
            bus.publish(_snap(s))
            publish_times.append(time.perf_counter() - t0)
            time.sleep(0.005)
        # The publisher ("physics thread") never waited on the renderer.
        assert max(publish_times) < 0.01, f"publish blocked: max {max(publish_times) * 1e3:.1f} ms"
        time.sleep(0.15)  # let the in-flight render finish
    finally:
        bus.close()
        w.stop()
    assert w.error is None
    # Latest-wins: the slow renderer skipped most snapshots instead of queueing them.
    assert 2 <= len(rendered) <= 12, rendered
    assert rendered == sorted(rendered)  # monotonic: never re-rendered stale state
    assert rendered[-1] > 80  # ... and it caught up to (near-)latest, not a backlog


def test_worker_tick_duration_independent_of_renderer_speed():
    """The physics-side cost per tick (publish) is the same with a fast or glacial
    renderer attached — the decoupling deliverable, measured directly."""

    def run_with(render_sleep: float) -> float:
        bus = SnapshotBus()
        w = _worker(
            bus, None, lambda s: time.sleep(render_sleep), name=f"r{render_sleep}"
        )
        w.start()
        t = []
        for s in range(1, 200):
            t0 = time.perf_counter()
            bus.publish(_snap(s))
            t.append(time.perf_counter() - t0)
        bus.close()
        w.stop()
        assert w.error is None
        return max(t)

    fast, slow = run_with(0.0), run_with(0.25)
    assert fast < 0.01 and slow < 0.01, (fast, slow)


def test_worker_paces_to_target_fps():
    """With snapshots arriving far faster than target_fps, the worker renders ~target."""
    bus = SnapshotBus()
    count = [0]

    def counting(snap):
        count[0] += 1
        return None

    w = _worker(bus, None, counting, target_fps=20, name="paced")
    w.start()
    try:
        end = time.perf_counter() + 1.0
        s = 0
        while time.perf_counter() < end:
            s += 1
            bus.publish(_snap(s))
            time.sleep(0.002)  # ~500 Hz snapshot stream
    finally:
        bus.close()
        w.stop()
    assert w.error is None
    # ~20 renders in ~1 s; generous CI bounds (pacing is best-effort, not lockstep).
    assert 10 <= count[0] <= 32, count[0]


def test_disabled_worker_idles_and_resumes():
    bus = SnapshotBus()
    count = [0]
    w = _worker(bus, None, lambda s: count.__setitem__(0, count[0] + 1), name="toggle")
    w.set_enabled(False)
    w.start()
    try:
        for s in range(1, 20):
            bus.publish(_snap(s))
            time.sleep(0.005)
        assert count[0] == 0  # disabled: no renders
        w.set_enabled(True)
        for s in range(20, 40):
            bus.publish(_snap(s))
            time.sleep(0.005)
        assert count[0] > 0  # resumed
    finally:
        bus.close()
        w.stop()
    assert w.error is None


def test_worker_error_is_surfaced_not_swallowed():
    bus = SnapshotBus()

    def boom(snap):
        raise RuntimeError("renderer died")

    w = _worker(bus, None, boom, name="boom")
    w.start()
    bus.publish(_snap(1))
    w.join(2)
    assert isinstance(w.error, RuntimeError)
    bus.close()


# --------------------------------------------------------------------------------------
# Determinism with the pipeline attached (DESIGN §3.1) — headless, fake renderer
# --------------------------------------------------------------------------------------


def test_physics_trajectory_bit_identical_with_pipeline_attached():
    """Same seed + controls, one Sim bare, one publishing snapshots to a busy (slow,
    janky) fake renderer: qpos/qvel trajectories and the RNG stream must be BIT-equal.
    Renderers get read-only copies; nothing they do can reach back into the sim."""
    from pwrdrive.config.models import Config, RobotEntry
    from pwrdrive.core.sim import Controls, Sim

    cfg = Config(
        seed=11,
        robots=(
            RobotEntry(name="a", start_pose=(6.0, 4.0, 0.0)),
            RobotEntry(name="b", start_pose=(10.0, 4.0, 1.57)),
        ),
    )

    def scripted(t: int) -> Controls:
        c = Controls.zeros(2)
        for i in range(2):
            c.chassis[i, 0] = 2.0 * np.sin(0.05 * t + i)
            c.chassis[i, 1] = 1.0 * np.cos(0.04 * t + i)
            c.chassis[i, 2] = 0.7 * np.sin(0.03 * t)
            c.intake_active[i] = True
        return c

    ticks = 120

    # Run A: bare.
    sim_a = Sim(cfg)
    sim_a.reset(11)
    sim_a.start_match()
    traj_a = []
    for t in range(ticks):
        sim_a.step(scripted(t))
        traj_a.append(sim_a._data.qpos.tobytes() + sim_a._data.qvel.tobytes())

    # Run B: pipeline attached, renderer deliberately slow and jittery.
    sim_b = Sim(cfg)
    state = sim_b.reset(11)
    sim_b.start_match()
    bus = SnapshotBus()
    mailbox = FrameMailbox()

    def janky_render(snap: RenderSnapshot):
        time.sleep(0.003 if snap.seq % 3 else 0.03)
        return snap.qpos.sum()  # reads the snapshot, proving it's consumed

    w = _worker(bus, mailbox, janky_render, name="janky")
    w.start()
    traj_b = []
    try:
        for t in range(ticks):
            state = sim_b.step(scripted(t))
            traj_b.append(sim_b._data.qpos.tobytes() + sim_b._data.qvel.tobytes())
            bus.publish(snapshot_from_sim(sim_b, state, seq=t + 1, labels=("x", "y")))
    finally:
        bus.close()
        w.stop()
    assert w.error is None
    assert mailbox.peek() is not None  # the renderer really ran

    assert traj_a == traj_b  # bit-exact, every tick
    # And the model RNG streams are in identical states afterwards.
    assert sim_a._rng.bit_generator.state == sim_b._rng.bit_generator.state


def test_snapshot_qpos_is_a_private_copy():
    """The snapshot must not alias live sim memory — later steps can't mutate what a
    renderer is reading (the no-torn-reads guarantee at the producer end)."""
    from pwrdrive.config.models import Config, RobotEntry
    from pwrdrive.core.sim import Controls, Sim

    cfg = Config(seed=3, robots=(RobotEntry(name="a", start_pose=(6.0, 4.0, 0.0)),))
    sim = Sim(cfg)
    state = sim.reset(3)
    snap = snapshot_from_sim(sim, state, seq=1)
    before = snap.qpos.copy()
    c = Controls.zeros(1)
    c.chassis[0, 0] = 3.0
    for _ in range(25):
        sim.step(c)
    assert np.array_equal(snap.qpos, before)  # unchanged by stepping
    assert not np.shares_memory(snap.qpos, sim._data.qpos)
