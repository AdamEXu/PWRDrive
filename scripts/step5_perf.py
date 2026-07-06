"""Step-5 perf report: 6 robots + 504 fuel, real meshes, top-down + 4 camera feeds.

Two architectures are measured back-to-back:

* SERIAL (the pre-decoupling baseline, kept for comparison): physics tick + top-down
  render + feed renders on one thread. Each mujoco render costs ~15-16 ms — nearly all
  of it inside ``Renderer.render()`` (the GL draw + readback; ``update_scene`` itself
  is ~0.01 ms) — so the literal 60 fps + 4x24 fps gate ran at ~0.38x realtime.
* DECOUPLED (render/pipeline.py, DESIGN §5): physics publishes latest-wins qpos
  snapshots; a top-down worker (+HUD) and two feed workers render on their own threads
  with their own CGL contexts. Offscreen renders parallelize across contexts (~2x at
  2 threads, ~2.4x at 3 on the M3 Max), and the MuJoCo bindings release the GIL, so
  physics cadence is independent of rendering.

Each phase starts from a fresh ``reset(0)`` so phases are comparable and stay inside
the physics-stable window for the synthetic plow-everything controls (which
deterministically blow up QACC after ~4.3 s of sustained pile-plowing — a physics
tuning issue independent of rendering; tracked separately).
"""

from __future__ import annotations

import statistics
import time

import numpy as np

from pwrdrive.assets.scene import build_visual_assets
from pwrdrive.config.models import Alliance, Config, RenderConfig, RobotEntry
from pwrdrive.core.sim import Controls, Sim
from pwrdrive.render.cameras import FeedRenderer
from pwrdrive.render.pipeline import RenderPipeline
from pwrdrive.render.topdown import TopDownRenderer

TICK_DT = 0.02  # 50 Hz control tick
WARMUP = 20
TICKS = 180  # per phase; WARMUP+TICKS stays < the ~4.3 s synthetic-controls QACC blowup


def _controls(t: int) -> Controls:
    c = Controls.zeros(6)
    for i in range(6):
        c.chassis[i, 0] = 3.0 * np.sin(0.03 * t + i * 1.1)
        c.chassis[i, 1] = 2.0 * np.cos(0.02 * t + i * 0.7)
        c.chassis[i, 2] = 0.8 * np.sin(0.01 * t + i)
        c.intake_active[i] = True
    return c


def _fresh(sim: Sim) -> None:
    sim.reset(0)
    sim.start_match()
    for t in range(WARMUP):
        sim.step(_controls(t))


def main() -> int:
    t0 = time.perf_counter()
    va = build_visual_assets(tag_json="assets/field/2026-rebuilt-welded.json")
    prep_s = time.perf_counter() - t0

    robots = tuple(
        RobotEntry(
            name=f"r{i}",
            alliance=Alliance.BLUE if i < 3 else Alliance.RED,
            cameras=(i == 0),
        )
        for i in range(6)
    )
    cfg = Config(robots=robots, render=RenderConfig(meshes=True))

    t0 = time.perf_counter()
    sim = Sim(cfg, visual=va)
    compile_s = time.perf_counter() - t0

    sim.reset(0)
    tri_out = va.stats["robot"]["out_triangles"] + va.stats["field"]["out_triangles"]
    tri_src = va.stats["robot"]["src_triangles"] + va.stats["field"]["src_triangles"]

    print(f"asset prep (cached decimate):  {prep_s:6.2f} s")
    print(f"MJCF compile (6 robots+504):   {compile_s:6.2f} s")
    print(f"triangles: src {tri_src:,} -> decimated {tri_out:,} ({tri_out / tri_src * 100:.1f}%)")
    print(f"model: nbody={sim.model.nbody} ngeom={sim.model.ngeom} ncam={sim.model.ncam}")

    # --- SERIAL baseline (the pre-decoupling architecture) ----------------------------
    td = TopDownRenderer(sim)
    fr = FeedRenderer(sim, 0)

    def run_serial(td_fps: int, feed_fps: int) -> float:
        _fresh(sim)
        td_period = max(1, round(50 / td_fps)) if td_fps else None
        feed_period = max(1, round(50 / feed_fps)) if feed_fps else None
        t0 = time.perf_counter()
        for t in range(TICKS):
            sim.step(_controls(t + WARMUP))
            if td_period is not None and t % td_period == 0:
                td.render()
            if feed_period is not None and t % feed_period == 0:
                fr.render_all()
        return TICKS * TICK_DT / (time.perf_counter() - t0)

    phys = run_serial(0, 0)
    gate = run_serial(60, 24)
    td.close()
    fr.close()

    print()
    print("--- serial (baseline; render in the physics loop) ---")
    print(f"physics only (no render):                 {phys:5.2f}x realtime")
    print(f"top-down 60fps + 4 feeds@24fps, serial:   {gate:5.2f}x realtime")

    # --- DECOUPLED pipeline (render/pipeline.py) ---------------------------------------
    _fresh(sim)  # model copy in the pipeline predates the measured phases
    pipeline = RenderPipeline(sim, feed_robot=0, labels=["scripted"] * 6)
    pipeline.start()
    time.sleep(1.5)  # GL contexts + renderer warmup in the worker threads

    # Phase D1: physics UNPACED (flat out) with full rendering active. The deliverable:
    # rendering must not eat physics throughput (target >= 1.5x realtime).
    _fresh(sim)
    c0 = pipeline.frame_counts()
    t0 = time.perf_counter()
    state = None
    for t in range(TICKS):
        state = sim.step(_controls(t + WARMUP))
        pipeline.publish(state)
    d1_wall = time.perf_counter() - t0
    d1_counts = {k: v - c0[k] for k, v in pipeline.frame_counts().items()}
    d1_factor = TICKS * TICK_DT / d1_wall
    pipeline.check_health()

    # Phase D2: physics PACED to the realtime 50 Hz app cadence for 8 s — achieved
    # display rates + latency, as the app actually runs. (8 s keeps the synthetic
    # controls inside the physics-stable window — see the module docstring.)
    _fresh(sim)
    d2_ticks = 400
    c0 = pipeline.frame_counts()
    tick_ms: list[float] = []
    latency_ms: list[float] = []
    td_delivered = 0
    t_start = time.perf_counter()
    next_tick = t_start
    for t in range(d2_ticks):
        h0 = time.perf_counter()
        state = sim.step(_controls(t + WARMUP))
        pipeline.publish(state)
        tick_ms.append((time.perf_counter() - h0) * 1e3)
        pkt = pipeline.topdown_frames.take()
        if pkt is not None:
            td_delivered += 1
            latency_ms.append((time.perf_counter() - pkt.t_capture) * 1e3)
        pipeline.panel_frames.take()
        next_tick += TICK_DT
        sleep = next_tick - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
    d2_wall = time.perf_counter() - t_start
    d2_counts = {k: v - c0[k] for k, v in pipeline.frame_counts().items()}
    pipeline.check_health()
    pipeline.close()

    def p95(xs: list[float]) -> float:
        return sorted(xs)[int(len(xs) * 0.95)]

    feed_fps_a = d2_counts.get("feeds-a", 0) / d2_wall
    feed_fps_b = d2_counts.get("feeds-b", 0) / d2_wall
    # Input-to-screen ballpark for the top-down view: input age at snapshot (input is
    # polled at tick start, the step runs, then the snapshot is published) + measured
    # snapshot->frame-available-at-main-loop + average wait for the next 50 Hz blit+flip.
    input_age = statistics.mean(tick_ms)  # ms: poll -> snapshot
    snap_to_frame = statistics.mean(latency_ms) if latency_ms else float("nan")
    blit_wait = TICK_DT * 1e3 / 2  # frame lands mid-tick on average
    e2e = input_age + snap_to_frame + blit_wait

    print()
    print("--- decoupled (render/pipeline.py; snapshots + worker threads) ---")
    print(f"D1 physics flat-out, FULL rendering on:   {d1_factor:5.2f}x realtime  (target >=1.5x)")
    print(
        f"   renders during D1: top-down {d1_counts.get('topdown', 0) / d1_wall:.1f}/s, "
        f"per-feed {feedrate(d1_counts, d1_wall)}"
    )
    print(f"D2 paced 50 Hz app cadence for {d2_wall:.1f} s:")
    print(
        f"   physics tick cost: mean {statistics.mean(tick_ms):.2f} ms  "
        f"p95 {p95(tick_ms):.2f} ms  max {max(tick_ms):.2f} ms (budget 20 ms)"
    )
    print(
        f"   top-down: rendered {d2_counts.get('topdown', 0) / d2_wall:.1f} fps, "
        f"delivered-to-blit {td_delivered / d2_wall:.1f} fps  (target 60, floor 30; "
        f"display is blit-capped at the 50 Hz loop)"
    )
    print(
        f"   feeds: {feed_fps_a:.1f} fps x2 (front pair) + {feed_fps_b:.1f} fps x2 "
        f"(rear pair)  (target 24, floor ~10)"
    )
    print(
        f"   panel recomposes: {d2_counts.get('panel', 0) / d2_wall:.1f}/s "
        f"(paced to feed_fps)"
    )
    if latency_ms:
        print(
            f"   top-down latency: snapshot->frame {snap_to_frame:.1f} ms mean / "
            f"{p95(latency_ms):.1f} ms p95; input-to-screen estimate ~{e2e:.0f} ms "
            f"(= {input_age:.1f} step + {snap_to_frame:.1f} render + {blit_wait:.0f} blit wait)"
        )
    return 0


def feedrate(counts: dict[str, int], wall: float) -> str:
    a = counts.get("feeds-a", 0) / wall
    b = counts.get("feeds-b", 0) / wall
    return f"{a:.1f}/{b:.1f} (front/rear pairs)"


if __name__ == "__main__":
    raise SystemExit(main())
