# `pwrdrive.perception` — sim-side camera frame export (Wave C)

The sim is the robot's **body**. This package renders the four real OV2311 cameras of
`robot0` at the **real intrinsics + lens distortion** and hands the frames to the infra
feeder, which streams them (MJPEG 800×600, wall-clock stamped) into the emulated Pis where
the team's **unmodified** `april-server` undistorts and detects AprilTags. Pose therefore
comes out of the real perception pipeline, never from sim ground truth
(`docs/perception_plan.md` §2).

- `calibration.py` — the four cameras' K + Brown-Conrady distortion coefficients, verbatim
  from `docs/ground_truth/robot_code.md` §3 (data only; no cv2/MuJoCo — safe to import
  in the feeder process).
- `frame_export.py` — the `FrameExport` service, the `Distorter` (distortion LUTs), the
  `FrameSink` interface, and the two sinks (`LocalDirSink`, `CallbackSink`).

## Distortion math (the fidelity linchpin)

`april-server` **undistorts** every frame with `cv2.undistort(K, dist)` before detection.
Our offscreen MuJoCo render is a *pinhole* image, so to round-trip correctly we must ship a
frame whose undistortion recovers the pinhole render — i.e. we apply `distort(render)`.

We build a per-camera `cv2.remap` LUT. `remap` computes `dst(q) = src(map(q))`, so for each
**distorted** output pixel `q` the map must give the **pinhole** source pixel `p` where
`forward_distort(p) = q` — i.e. `p = inverse-distort(q)`. The forward Brown-Conrady model
(coefficient order `[k1, k2, p1, p2, k3]`, the exact model `cv2.undistort` inverts) is

```
x = (u−cx)/fx,  y = (v−cy)/fy,  r² = x²+y²
radial = 1 + k1·r² + k2·r⁴ + k3·r⁶
x_d = x·radial + 2·p1·x·y + p2·(r²+2·x²)
y_d = y·radial + p1·(r²+2·y²) + 2·p2·x·y
forward_distort(p) = (fx·x_d+cx, fy·y_d+cy)
```

We invert it **per pixel** with `cv2.undistortPoints(q_grid, K, dist, P=K)` — the same
Newton solve `cv2.undistort` runs internally — and use the result as `map_x/map_y`.

> **Direction matters.** Applying the *forward* model to `q` directly (the naive reading)
> is off by the full distortion (~3 px at 800×600). The map must be the *inverse*. This was
> caught and fixed during development; the tests assert the correct direction.

**Round-trip fidelity** (`test_image_round_trip_subpixel_central_80pct`): distort a synthetic
pinhole frame, then `cv2.undistort` with the team's K/dist, and measure blob-centroid
displacement vs the original:

| camera | central-80% RMS | central-80% max | edge RMS |
|---|---|---|---|
| front_left  | 0.0131 px | 0.0305 px | 0.0230 px |
| front_right | 0.0149 px | 0.0266 px | 0.0217 px |
| rear_left   | 0.0143 px | 0.0275 px | 0.0198 px |
| rear_right  | 0.0119 px | 0.0268 px | 0.0213 px |

**Worst central-80% RMS: 0.015 px** — two orders of magnitude under the 0.5 px gate.

**Edge behavior:** near the frame edge the distorted ray maps outside the pinhole render and
`remap` samples the constant black border; the real camera sees a slightly wider FOV there,
so the extreme edge is the one region the round-trip cannot fully recover. Tags live well
inside the central 80% (and the detector rejects partially-cropped tags), so the gate is
scoped there.

## FrameSink contract (for the infra feeder)

`FrameExport` never knows about transport — it pushes finished frames to a `FrameSink`:

```python
class FrameSink(Protocol):
    def push(self, camera_name: str, frame_bgr: np.ndarray, t_wall: float) -> None: ...
    def close(self) -> None: ...   # optional
```

What the feeder can rely on:

- **`camera_name`** — one of `front_left`, `front_right`, `rear_left`, `rear_right`
  (matching the team's config sensor ids exactly).
- **`frame_bgr`** — a C-contiguous `uint8` `ndarray` of shape **`(600, 800, 3)`** in **BGR**
  order (OpenCV convention — the same layout `cscore` hands the real `CvSink`), already
  lens-distorted. The feeder must not mutate it in place; it may JPEG-encode / copy /
  enqueue it. A fresh array is produced per frame, so holding a reference is safe.
- **`t_wall`** — a POSIX `time.time()` capture timestamp (seconds, float), wall-clock,
  matching how the real stack stamps at publish (`backend_recon` §1). **Monotonically
  non-decreasing** per camera.
- **Threading** — `push` is called from the single `FrameExport` worker thread; cameras are
  pushed sequentially per rendered frame. A slow sink slows the export rate but never the
  physics loop. Exceptions propagate to the worker's `error` (fail-loud).

Two sinks are provided:
- **`LocalDirSink`** — debug: writes `<camera>_<seq>.jpg` to a directory (the
  `pwrdrive run --cameras-export DIR` path).
- **`CallbackSink`** — wraps a plain `callable(name, frame, t)`; the feeder adapts onto this
  (or subclasses `FrameSink`). The feeder process may import this module in-process, which
  is why the package stays dependency-light (numpy + cv2 only; no MuJoCo at import).

## Observation-only (determinism)

`FrameExport` attaches a paced `RenderWorker` onto the render pipeline's `SnapshotBus` — it
consumes the **same immutable qpos snapshots** the display feeds do, rebuilding kinematics on
its own private `MjData`. It never touches the physics loop, the live `MjData`, or the sim
RNG. `test_export_does_not_perturb_physics_bit_identical` asserts the physics trajectory and
RNG stream are **bit-identical** with the export on vs off.

## Rates & costs (measured, M3 Max)

Default rate: **30 fps per camera**, independent of the display feeds (`FrameExportConfig.rate_hz`).

| stage | cost (per 800×600 frame) |
|---|---|
| MuJoCo offscreen render (per camera) | ~13 ms |
| RGB→BGR contiguous convert | ~1.3 ms |
| distort (`cv2.remap`) | ~0.36 ms |
| handoff (`sink.push`) | negligible (a slow sink is the feeder's cost, not ours) |
| distort-LUT build (one-time, per camera at construction) | ~8.5 ms |

The render dominates; distort + handoff add **< 2 ms/frame** on top. Four cameras ×30 fps is
~120 render-passes/s (~1.6 s of GL work per wall-second) — carried on the render pipeline's
worker thread(s), off the physics hot path. The MuJoCo bindings release the GIL inside the C
render call, so this does not inflate physics-tick latency (see `render/pipeline.py`).

## Wiring

```bash
pwrdrive run --cameras-export [DIR]   # writes distorted JPEGs (needs the CAD mesh cache)
```

Additive + observation-only; requires the built visual assets (cameras only exist in the
MJCF when meshes are built — `make assets`).

## The closed loop (Wave D/E)

Wave C's `FrameSink` seam is now closed end-to-end (perception_plan.md §5, results §8):

```bash
pwrdrive run --perception                       # the FULL loop, windowed + NT4
pwrdrive run --perception --headless --frames N # scripted real-time session
```

- `bridge.py` — `FeederSink`: frames → MJPG over the feeder wire protocol → the in-VM
  receivers → `/dev/video10`/`11` → the team's REAL april-servers (per-camera
  latest-wins sender threads; a dead VM costs freshness, never physics).
- `proto/` — byte-copies of the team's generated protobuf bindings (the host encodes/
  decodes with the exact classes the Pi processes use).
- `orchestrator.py` — `PerceptionStack`: FeederSink + FrameExport + the fakerobot
  autobahn bridge (`robot/odometry` out at 50 Hz from the DRIFTING integrator,
  `pos-extrapolator/robot-position` in → NT `Global/pose`) + a 5 s status line.
  `run_perception_headless` is the scripted variant the E2E acceptance run used.
- `frame_export.py` also carries the E2E kill-switch (`set_tags_visible`) — a
  visual-only geom-group toggle on the export worker's render model that starves the
  real detector of tags without touching physics.

Measured acceptance (perception_plan.md §8): extrapolator vs sim truth p50 ~6 cm with
tags visible, degrading to odometry drift when tags are hidden and snapping back on
unmask; physics bit-identical with the stack on or off (`tests/test_perception_loop.py`).
