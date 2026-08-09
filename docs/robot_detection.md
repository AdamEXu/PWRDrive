# Robot detection: architecture, geometry, error budget

What the policy needs and does not have: other robots' **positions and velocities**.
This document picks the detection architecture and defends it against the occlusion
census rather than against preference.

Everything numeric here is produced by:

```
uv run python scripts/perception/measure_detectors.py       # the 17-placement head-to-head
uv run python scripts/perception/robot_detect_diag.py       # per-stage attrition
uv run python scripts/perception/bumper_geometry.py         # geometry, error budget, filter
uv run pytest tests/test_robot_detect_geometry.py           # the estimators, round-tripped
```

Part II (§13 onward) records what was actually built and what it measured under
occlusion, including the places where measurement contradicted Part I (§18).

> **Read Part III (§20 onward) first, and treat it as authoritative.** An adversarial
> review of the Part II build found two false headline claims and eight defects, seven
> of them fixed here. **Every accuracy number in Parts I and II is CONDITIONAL on a
> 0.75 m match gate and must not be read as unconditional.** Part III restates the
> measurement without that gate, records what each fix cost and bought, and carries the
> belief-integration diff. Where Part III and Parts I–II disagree, Part III is right.

**The decision in one paragraph.** One cue — the rule-mandated alliance-coloured BUMPER
ZONE — read as a set of per-column vertical runs rather than as a rectangle, ranged by
two estimators with complementary failure modes (a known-height *edge*, and the band's
angular *span*), with a covariance whose **cross-range** axis absorbs partial occlusion
and whose along-range axis stays tight. No second positive cue: the census says a
presence-only silhouette detector buys 10–28% of blind time, and it buys it without
range, which is the quantity the policy is missing. The *free-space* byproduct of the
same column scan — "this bearing is clean carpet out to R" — is kept, because it is the
only thing that constrains a track during a full-occlusion episode, and it is free.

---

## 1. Why the existing detector achieves p50 1.48 m and 0/17 within 0.5 m

Reproduced on this machine (`scripts/perception/measure_detectors.py`):

```
robot_detect over 68 rendered frames, 17 opponent placements
  detect cost      p50 25.4 ms   p90 28.8 ms
  raw detections   99
  BEST-of-4-cam err to the true opponent (m): p50 1.48  p90 2.74
  placements with a detection within 0.5 m: 0/17
```

Note the metric is already generous: `measure_detectors.py:136-138` takes the **minimum**
error over every detection in every camera — oracle association, no false-positive
penalty. 1.48 m is the best case.

`scripts/perception/robot_detect_diag.py` decomposes it. The results, per camera-frame
that actually contains the opponent:

```
frames with opponent in FOV: 11   (of 68 placement x camera pairs)
  scan fires on opponent columns: mean 1.00
  at least one detection: 11
  a detection within 6 deg of the true bearing: 6
  those: range bias +2.97 m, |range err| p50 2.97 m
  contact bias +2.97 m   width bias +4.08 m
  all reported ranges: p10 2.11  p50 5.57  p90 6.55
```

### 1.1 The algorithm is fine; it has no carpet model

`carpet_reference` (the removed detector's, `robot_detect.py:103-125` before this change) estimated carpet from
the **bottom 60 rows of the image**. On this rig those rows contain no carpet. Measured
references, one frame per camera:

| camera | carpet reference RGB | what it actually is | MAD |
|---|---|---|---|
| front_left | `[111, 96, 18]` | shaded FUEL | `[20.8, 17.8, 4.5]` |
| front_right | `[97, 84, 15]` | shaded FUEL | `[1, 1, 1]` (floored) |
| rear_left | `[20, 22, 26]` | the ego's own chassis / its shadow | `[1, 1, 1]` |
| rear_right | `[20, 22, 26]` | the ego's own chassis / its shadow | `[1, 1, 1]` |

Two independent reasons the bottom band is not carpet:

- **Fuel.** REBUILT stages 504 balls; the front cameras are looking at them. The
  `yellowness > 0.55` exclusion removes the *bright* balls only, and the surviving
  shaded ones dominate the median. The docstring's own warning about this
  (`robot_detect.py:106-113`) is correct about the mechanism and wrong about the fix
  having worked.
- **The ego robot.** The plates sit at z = 0.253–0.494 m inside a 0.5 m body
  (`config.models.RobotParams.robot_height`), so the lower frame is the robot's own
  chassis and the shadow it casts. The `carpet_reference` fallback — "the darkest
  quartile of the band" — *selects* that shadow by construction.

With the reference set to fuel or to chassis, the classification inverts. Measured
not-carpet fraction by 50-row band, top of frame to bottom:

```
front_left  1.00 1.00 1.00 1.00 1.00 1.00 0.97 0.64 0.39 0.14 0.00 0.00
rear_right  1.00 1.00 1.00 1.00 1.00 1.00 0.50 0.01 0.00 0.00 0.00 0.00
```

The whole upper frame is "obstacle" and the whole lower frame is "carpet". Walking up
from the bottom therefore terminates at the same image row in every frame, whatever the
scene contains. That row back-projects to a constant range — **5.57 m appears verbatim
across three different placements** in the diag output — which is precisely the "same
range regardless of where the opponent is" signature the file's old note recorded as an
unexplained symptom and blamed on the ego superstructure. The superstructure is involved,
but as a *contaminant of the carpet estimator*, not as a spurious foreground object.

Three follow-on consequences, all visible in the numbers:

1. `cols_fire = 1.00` on the opponent's columns in **every** frame. Segmentation is not
   missing the target; it fires everywhere, so a "run" delimits nothing and both the
   run's width and its endpoints are meaningless.
2. The MAD collapses to its 1.0 floor on three of four cameras, so `carpet_tol = 2.6`
   (`robot_detect.py:82`) is inert and only the absolute gate `carpet_tol_abs = 14.0` is
   live. The robust z-score the design leans on does not exist at runtime.
3. Both range estimates are biased **long** — contact +2.97 m, width +4.08 m — because
   the terminating row sits near the horizon. The file's claim that "width is
   systematically SHORT" (`robot_detect.py:271-277` before this change) was inferred from
   a handful of frames and is the opposite of the measured median. The `score` field,
   which rewards agreement between the two estimates, therefore reports **high confidence
   on agreeing-but-both-wrong** answers: `r_contact 5.57 / r_width 6.90` scores 0.19, but
   `6.55 / 6.66` scores 0.98 at a true range of 2.80 m.

### 1.2 A second, independent failure that is not this detector's fault

Of the 68 (placement, camera) pairs, only **11** had the opponent inside any frustum at
all. That is the as-built 4× OV2311 ring gap, quantified independently at 17.6% of
band-blind frames in the census and at 52.8% blind inside 1.2 m. No detector recovers a
target no camera is pointed at. It does mean that any evaluation on the 4-camera rig is
measuring coverage as much as detection.

### 1.3 The design premise that has to go

The module chose **width-primary** ranging on the argument that a robot's contact line is
routinely hidden by the 0.165 m BUMP while its rule-constrained 0.9144 m footprint is
not (`robot_detect.py:30-36` before this change). The first half is right — the BUMP
crest at 0.16542 m is 19.4 mm above the top of the BUMPER ZONE, so a grazing sightline
takes the whole band, and the census charges the BUMP 8.1% of all band-blind frames.

The second half is wrong, and it is wrong in exactly the regime the census says is
normal. Width requires **both** ends of the target to be visible and to be real corners.
The census measures the modal state as *partial* — 45.1% of all (observer, target, frame)
triples, 57.1% within 6 m, **91.7% when pinned**. In every one of those, one or both ends
of the width are an occlusion boundary, so the width is a lower bound and the range an
upper bound with no scale. The detector knows this — it sets `truncated` and inflates the
along-range covariance 4× (`robot_detect.py:330-334`) — but a 4× inflation of a quantity
with no information content is not a covariance, it is a placeholder.

**Width is the wrong primitive because horizontal truncation destroys it and horizontal
truncation is the dominant occlusion mode.** §3 shows a horizontal edge of known height
is not destroyed by it at all.

---

## 2. What transfers from `fuel_detect` (p50 0.091–0.216 m) and what does not

Re-measured here at 0.216 m p50 / 3.07 m p90 over 16 frames, with a range breakdown that
says everything: 0.068 m inside 1.5 m, 0.232 m at 1.5–3 m, 0.839 m at 3–4.5 m, 3.145 m
beyond 4.5 m. The headline is a near-field number.

**Transfers.**

- *The ranging primitive.* `ray_to_plane` (`fuel_detect.py:224-232`) intersects an
  undistorted ray with a horizontal plane a known distance below the camera. The bumper
  band is the same computation with a different plane. `undistort_point`
  (`fuel_detect.py:179-194`) transfers verbatim: four Newton steps on the blob boundary
  only, never the whole image.
- *The `r²/(h·f)` error law*, which is the same law with `h` reinterpreted (§3).
- *Two independent estimators plus a consistency score.* Fuel cross-checks a plane
  back-projection against an apparent-size estimate and rejects elevated markings on the
  disagreement. The band's edge/span pair does the same job and, unlike fuel's pair,
  the two members fail on **disjoint** systematics (§3.3).
- *Run-based connected components* (`fuel_detect.py:97-176`), 100–330 ms → ~12 ms per
  800×600 frame, and flat in how much of the frame is lit up.
- *The bottom-edge lesson.* Range comes off a **boundary at known height**, never a
  centroid. Centroid ranging sent a depot row to 63 m; centroid ranging on a partly
  occluded bumper does the analogous thing.

**Does not transfer.**

- *The segmentation cue's reliability.* Fuel is a near-perfect two-class colour problem
  against carpet. A robot is not one object of one colour: the band is, the rest is not.
  This is why the cue set (§7) has to be argued rather than assumed.
- *"The object touches the visible carpet."* A ball's contact line is visible whenever
  the ball is; a robot's is hidden by the BUMP, by its own bumper overhang and by every
  nearer robot. The band's own edges must supply the known height instead.
- *The absolute pixel gates.* `min_area_px = 12`, `min_ball_px = 1.2`
  (`fuel_detect.py:62-65`) are pixel counts tuned at fx 455; at fx 1187 they are 2.6×
  too loose. Measured consequence (`docs/camera_hardware.md` §6): the detector passes
  unchanged at 960×600 and **fails outright at 1920×1200**.
- *The thresholds.* `chroma_min = 0.65` was tuned on rendered frames. §7.3 is about what
  that costs on a Bayer sensor under venue lighting.

---

## 3. Bumper geometry, worked out

### 3.1 The band

From the game manual glossary p161, mirrored at `docs/ground_truth/manual.md:366`:

> **BUMPER ZONE**: the space between **2.5 in (6.35 cm) and 5.75 in (14.61 cm) from the
> floor**.

So `z ∈ [0.0635, 0.14605] m`, height **`H_band = 0.08255 m`**, and G410
(`manual.md:365`) forbids extensions that lift bumpers out of it. Every robot on the
field wears alliance colour across this band and across no other band. Footprint is
rule-bounded near `0.9144 m` (`config.models.RobotParams.bumper_width`). The BUMP crest
is `0.16542 m` — **above the entire band**, which is the whole of the structural-occlusion
story.

### 3.2 The two estimators

Write `f` for focal length in px, `cam_h` for mount height above carpet, `z` for a
feature's height above carpet, `e` for the carpet elevation under the *target*, and
`drop = cam_h − z − e`. For a nose-down pitch `θ`, a normalised ray `(x_n, y_n)` has
`A = (cos θ − y_n sin θ)/(y_n cos θ + sin θ)`, and the forward distance to a feature is
`drop · A`. At `θ = 0` this is the familiar `v − c_y = f · drop / r`.

**(A) EDGE.** One horizontal band edge of known height:

```
r = f · (cam_h − z_edge − e) / (v_edge − c_y)          [θ = 0 form]
sigma_r = r² · sigma_v / (f · drop)
```

Identical in form to fuel's `r²/(h·f)`, with the ball's full camera height replaced by
the **drop to the edge**. `band_range_from_edge`, `pwrdrive/perception/robot_detect.py`.

**(B) SPAN.** Both edges, solving jointly for range *and* target elevation. Writing
`A_t, A_b` for the two edges' ratios, `cam_h` and `e` both cancel:

```
r = H_band · A_t · A_b / (A_t − A_b)
e = cam_h − (z_hi·A_t − z_lo·A_b) / (A_t − A_b)
```

`band_range_from_span`. At `θ = 0` this reduces to `r = f · H_band / Δv`. Algebraically
it is the edge law with `drop → H_band = 0.0826 m`, so it is ~4× less precise from a
front plate — and it is immune to mount height, to mount pitch and to the target
standing on a BUMP. Both are round-tripped against forward projection across mount
heights, pitches, lateral offsets and elevations in
`tests/test_robot_detect_geometry.py` (51 tests, all passing).

The recovered `e` is not a byproduct to discard: it is the cheapest false-positive filter
available. A real bumper on carpet gives `e ≈ 0`; on a BUMP crest, `e ≈ 0.165`; painted
field trim at any other height gives neither and is rejected.

### 3.3 The error budget

`sigma_r` at **1 px** edge noise, AR0234 at 1920×1200 (`f = 1186.7`), by mount:

| estimator | drop | 1 m | 2 m | 3 m | 4 m | 6 m | 8 m |
|---|---|---|---|---|---|---|---|
| front plate C (0.4937), top edge | 0.3477 | 0.002 | 0.010 | 0.022 | 0.039 | 0.087 | 0.155 |
| front plate C, bottom edge | 0.4302 | 0.002 | 0.008 | 0.018 | 0.031 | 0.071 | 0.125 |
| rear plate B (0.2527), top edge | 0.1066 | 0.008 | 0.032 | 0.071 | 0.126 | 0.284 | 0.506 |
| rear plate B, bottom edge | 0.1892 | 0.004 | 0.018 | 0.040 | 0.071 | 0.160 | 0.285 |
| **rear raised to 0.4747**, top edge | 0.3286 | 0.003 | 0.010 | 0.023 | 0.041 | 0.092 | 0.164 |
| SPAN (any mount) | 0.0826 | 0.010 | 0.041 | 0.092 | 0.163 | 0.367 | 0.653 |
| *fuel_detect, for scale* | 0.4937 | 0.002 | 0.007 | 0.015 | 0.027 | 0.061 | 0.109 |

Relative error from a front plate's top edge is **0.5% at 2 m, 1.0% at 4 m, 1.9% at 8 m**.

Three things follow.

- **Range precision is not the constraint.** At 1 px the band ranges to a few centimetres
  everywhere the census says a target is visible at all. The existing detector's 1.48 m
  is a segmentation failure with two orders of magnitude of headroom underneath it.
- **The band's pixel budget is comfortable and the census understated it.** Band height
  is `f·H_band/r`, independent of mount: **98 px at 1 m, 49 at 2 m, 24 at 4 m, 16 at 6 m,
  12 at 8 m, 8 at 12 m.** The census's "6.7 px at 8 m" used `fx = 834.5` from the assumed
  98° HFOV; the derived optics give `fx = 1186.7` (`docs/camera_hardware.md` §1), so
  every band-pixel figure in the census is **1.42× pessimistic**. Binned 960×600 halves
  it (12.2 px at 4 m, 8.2 at 6 m) and the old OV2311 rig is 9.4 px at 4 m.
- **Mount height is a range-precision lever, not only an occlusion lever.** The rear pair
  at 0.2527 m is **3.3× worse** than the front plates on the same pixel. Raising them to
  0.4747 m — the existing plate A height, which the mount-height study already recommends
  for occlusion — recovers all of it. That is a second, independent argument for the same
  change.

**Systematics, and which estimator they hit:**

| perturbation | edge estimator | span estimator |
|---|---|---|
| 10 mm mount-height error | front 2.9%, **rear 9.4%** of range | 0 (height cancels) |
| 1.0° mount-pitch error | front 0.20 m @2 m, 0.80 m @4 m, **1.81 m @6 m** | ~0 (2nd order) |
| target on the BUMP crest (+0.165 m), uncorrected | front reports **1.91× the true range**; rear's drop changes sign and the estimate is rejected | exact |
| target elevation unknown | biased | **also recovers it** |

The pitch row is the operational one: **mount pitch must be calibrated to ~0.1°** for the
edge estimator to beat the span estimator at 6 m. This is exactly why both exist, and why
the span estimator — the noisier one — is the *reference*: it validates the edge
estimator in the field without a calibration rig.

### 3.4 Partial visibility: the error law extended

This is the part the design turns on. **Horizontal and vertical occlusion do completely
different things to a band detector**, and the census says which one dominates.

**Horizontal truncation** — another robot, or the frame edge, removing whole *columns*.
This is what a robot occluder does: a nearer robot's 0.5 m body spans, from a 0.25 m
camera at 2 m, rows from 147 px *above* the horizon to 112 px below it, while a 4 m
target's band lies 32–56 px below. The nearer robot takes those columns entirely. So
robot-on-robot occlusion is column-wise and all-or-nothing per column — which the census
confirms indirectly: median best-camera band fraction is 0.50 at <1.5 m, 0.42 at 1.5–3 m,
0.33 at 3–5 m, i.e. large contiguous fractions, not thin slivers.

For an estimator that ranges off a **row**, losing columns costs almost nothing. The edge
row is one estimate per visible column, so `sigma_v = sigma_0/sqrt(n_cols)`:

| r | band width px | visible frac | n_cols | σ_r edge | σ_r span | **σ_cross** |
|---|---|---|---|---|---|---|
| 1.5 | 723 | 1.00 | 723 | 0.000 | 0.001 | 0.001 |
| 1.5 | 723 | 0.25 | 181 | 0.000 | 0.002 | **0.198** |
| 3.0 | 362 | 1.00 | 362 | 0.001 | 0.007 | 0.003 |
| 3.0 | 362 | 0.25 | 90 | 0.002 | 0.014 | **0.198** |
| 3.0 | 362 | 0.10 | 36 | 0.004 | 0.022 | **0.238** |
| 5.0 | 217 | 0.25 | 54 | 0.008 | 0.049 | **0.198** |
| 5.0 | 217 | 0.10 | 22 | 0.013 | 0.077 | **0.238** |

**A 10%-visible band still ranges to under 1.5 cm.** What it loses is the *centre*: with
one end of the band cut by an occluder, the robot's centre lies anywhere in the
`0.9144 − w_visible` the occluder could be hiding, so

```
sigma_cross = sqrt( (r·sigma_bearing)² + ((0.9144 − w_vis)/sqrt(12))² )
```

which saturates at 0.264 m and is **independent of range**. That is the correct
anisotropy for a band detector and it is the *opposite axis* from the one the current
code inflates.

**Vertical truncation** — the BUMP, or a nearer bumper, cutting the band from **below**.
This kills the span estimator (it needs both edges) and the bottom-edge estimator, and
leaves the top edge. If which edge survived is ambiguous, the drop is known only to lie
in `[cam_h − 0.14605, cam_h − 0.0635]`, a range scale uncertainty of **±10.6% from a
front plate, ±27.9% from a rear plate at 0.2527 m** — degraded, still a detection, and
still a far better bearing than nothing.

**Minimum visible evidence that still yields a range: one horizontal chroma edge, ≥3
columns wide, whose row is consistent with the BUMPER ZONE.** Not a rectangle, not both
edges, not the contact line. This is the concrete content of "design for graceful
degradation".

**What this is worth, in census units.** A detector gated on a complete band works on
12.8% of frames globally and 17.0% within 6 m — and **1.2% when pinned**. A detector that
accepts any free edge works on full + partial = 57.9% globally, **74.1% within 6 m**, and
**92.9% when pinned**. Within 6 m that is a **4.4× increase in usable detections**, and
it is the single largest number in this document.

---

## 4. Architecture

```
YUY2 frame (the AR0234's native USB format)
  |
  |-- Cb/Cr planes at 960x1200          full VERTICAL resolution, half horizontal
  |
  v
[1] horizon-anchored ROW WINDOW per camera
      rows where a band at r in [1, 8] m can be, given cam_h, pitch, calib
      front plate: v-c_y in [52, 511]  (38% of frame)
      rear plate:  v-c_y in [16, 225]  (17% of frame)
      below 1 m the band leaves the bottom of the frame -- that is the contact-range
      regime handled by 4.1, not by widening the window
  v
[2] ALLIANCE CHROMA classification (3-way: red / blue / neither) on Cb/Cr
  v
[3] per-COLUMN vertical runs of alliance chroma  (not blob labelling)
      per column: run [v_top, v_bot], plus the class of the pixel above and below
  v
[4] FRAGMENTS: adjacent columns whose runs are row-compatible
      per fragment, four EDGE-FREEDOM flags:
        top_free    run's upper boundary is chroma -> chassis        (the real band top)
        bot_free    run's lower boundary is chroma -> carpet         (the real band bottom)
        left/right_free  the column run ends against carpet or chassis, not an occluder
                         or the frame edge
  v
[5] RANGE
      both vertical edges free  ->  SPAN   (r, e) ; cross-check against EDGE
      top only                  ->  EDGE off z_hi, with e from the field map at that bearing
      bottom only               ->  EDGE off z_lo, same
      neither free              ->  EDGE with the ambiguous drop, sigma per 3.4
  v
[6] GATES  (all three cheap, all three geometric, none learned)
      recovered/assumed elevation in {0 +- 0.05} u {0.165 +- 0.05}
      implied band height 0.0826 +- 25%   (span case only)
      back-projected XY not inside a static field footprint (field_static_boxes)
  v
[7] COVARIANCE  ->  DetectionBatch(pos, cov, kind=ROBOT, ident=alliance)
  |
  '-> [8] FREE-SPACE, from the SAME column scan:
          per column, the range at which carpet first stops -> FrustumReport.p_detect_fn
```

Two structural choices are worth stating explicitly.

**Per-column runs, not connected components.** Occlusion splits a band into an
unpredictable number of fragments; connected-component labelling merges and splits them
in ways that depend on single-pixel bridges, and its output (a bounding box) is exactly
the rectangle the design is trying not to fit. A column-run representation degrades
continuously: lose columns, keep the rest, and `n_cols` falls out as the natural
precision weight. It is also cheaper — no union-find, one pass.

**Edge freedom is the load-bearing metadata.** Every decision downstream (which
estimator, which drop, how wide the cross-range) is a function of the four freedom flags.
A boundary is *free* if the pixel across it belongs to the expected neighbour class
(carpet below, chassis-grey above, either sideways); it is *cut* if it is another
alliance colour, another robot's body, a field element or the frame edge. This is a
one-pixel test, not a classifier.

### 4.1 Multi-camera fusion falls out for free

At contact range the band overflows a single camera's frame — the census's <1.5 m row is
**87.5% partial and only 6.9% blind**, and 33% of those blind frames are pure FOV. Both
overflowing fragments are truncated at *opposite* frame edges, so their cross-range
ellipses point in opposite directions. The tracker's ordinary Kalman update of two
anisotropic measurements recovers the centre. No new machinery — it requires only that
the covariances be correct, which is the point of §5.

---

## 5. Every detection carries a covariance

```
sigma_along = sqrt( (r² · sigma_0 / (f · drop · sqrt(n_cols)))²        # edge/span noise
                  + (r · delta_drop / drop)²                          # edge ambiguity
                  + (r · sigma_h / drop)²                             # mount-height error
                  + (r² · sigma_pitch / drop)² )                      # mount-pitch error

sigma_cross = sqrt( (r · sigma_bearing)²
                  + ((0.9144 − w_visible)/sqrt(12))² · [one end cut] )

cov = R(bearing) · diag(sigma_along², sigma_cross²) · R(bearing)ᵀ  +  sigma_pose² · I
```

`band_sigma_range`, `band_sigma_cross`, `band_cov` in
`pwrdrive/perception/robot_detect.py`; asserted anisotropic, symmetric and
positive-definite in `tests/test_robot_detect_geometry.py`.

The contract the task asks for — *fewer visible pixels → larger covariance, never a
dropped detection* — is enforced structurally: `n_cols` enters `sigma_along` as
`1/sqrt(n_cols)` and `w_visible` enters `sigma_cross` monotonically. There is no
`truncated` boolean and no fixed inflation factor, because a boolean cannot express the
difference between a 90%-visible and a 10%-visible band, and those differ by 0.26 m of
cross-range and nothing at all in range.

Worked example, a 25%-visible band at 3 m from a front plate (90 visible columns):
`sigma_along` = 0.0023 m from edge noise, 0.0086 from a 1 mm mount-height error, **0.045
from a 0.1° pitch error** → **0.046 m**; `sigma_cross = 0.198 m`. A 4.3:1 ellipse
pointing *across* the line of sight, and dominated by extrinsic calibration rather than
by the occlusion. The existing code would have produced a 4×-inflated along-range
ellipse: right shape, wrong axis, wrong quantity.

---

## 6. The three occlusion cases, separately

### (a) PARTIAL — part of the band visible

**What the architecture does.** Ranges off whichever edge is free, weights by `n_cols`,
widens cross-range by the hidden width. §3.4: a 10%-visible band still ranges to <1.5 cm
and localises cross-range to 0.24 m. Within 6 m this converts the census's 57.1% partial
population from "dropped" to "usable", taking usable frames from 17.0% to 74.1%.

**What it honestly cannot do.** It cannot recover the *centre* of a band cut at one end;
0.264 m of cross-range uncertainty is irreducible from one view. It cannot range a
fragment with both vertical edges cut better than ±10.6% (front) / ±27.9% (rear). And it
cannot tell two adjacent robots' bumper fragments apart when they are the same alliance
and touching — that is an association problem, handed to the tracker with an ambiguity
flag rather than resolved in the detector.

### (b) FULL — the target hidden entirely

**No detector fixes this, and this architecture does not pretend to.** The census sets
the requirement: within 6 m, episodes are median 0.30 s, p90 **1.70 s**, p99 **6.24 s**,
and 64% of all blind time is spent in episodes longer than 1 s. At 4.4 m/s a p90 coast is
7.5 m of unobserved travel.

Three responses, none of them detection:

1. **Reachability-clipped coasting** (§8). The shipped CV covariance claims a 1σ speed
   above the robot's own `vmax` after **1.10 s** and a position spread larger than the
   entire reachable set after ~2 s. Growing uncertainty honestly means growing it to the
   reachable set and stopping.
2. **Free-space, the negative channel.** A column of uninterrupted carpet out to R proves
   no robot occupies that bearing inside R. During a blind episode this is the *only*
   information arriving about the target, and it is strictly informative: it carves the
   reachable set down to the shadow behind the occluder. `FrustumReport.p_detect_fn`
   already exists as the wire for this (`belief/types.py:68-84`); today nothing computes
   it from real imagery. Stage [8] does, at zero marginal cost — the column scan has
   already found where carpet stops.
3. **An encoding that can say "I don't know"** (§9.4). Currently `conf` multiplies
   existence probability by localisation quality (`BeliefSnapshot` docstring), so the
   policy cannot distinguish "probably not there" from "definitely there, position
   unknown". Those warrant opposite behaviour.

**What none of this fixes:** a robot that is hidden for 6 s and re-emerges 20 m away has
no track continuity, and identity must be re-established from alliance colour alone
(→ 3 candidates). Beyond ~2 s of coast the honest belief is "somewhere in this alliance's
half of the field", and the policy must be trained against that, not against a decayed
point estimate.

### (c) STRUCTURAL — the BUMP and field geometry

The BUMP crest at 0.16542 m sits **19.4 mm above the top of the band**, so a grazing
sightline takes the entire band while leaving the superstructure. The census charges it
8.1% of all band-blind frames, 13% when the target is at a bump, and the mount-height
study measures the fix: raising the rear pair 0.2527 → 0.4747 m recovers 8.6–22.7% of
occluded cases by range bin and takes the bump's share of blind frames from 8% to ~0%.

**What the architecture does.** (i) It ranges off the **top** edge when the bottom is
cut, which is precisely the BUMP's signature, so a bump-shadowed target degrades to a
top-edge detection rather than disappearing. (ii) It carries the target's elevation
explicitly — supplied by the field map at the detection's bearing, or recovered by the
span estimator — because an uncorrected bump target reports **1.91× its true range** from
a front plate. (iii) It rejects rather than fabricates from a rear plate, where the drop
changes sign (`test_rear_plate_looking_up_at_a_bumped_robot`).

**The mounting-height answer, and its limit.** Height is worth ~a third of the structural
problem and none of the crowding problem: robot + hub occlusion stays at 77–95% of blind
frames at every height. And height is capped by the field, not by the team's willingness
to drill — the trench clear opening is **0.5652 m** (`render/cameras.TRENCH_CEILING_Z`),
and the stowed intake occupies the front above ~0.5 m (`belief/sensor.py:70-73`). Within
that envelope the recommendation is unambiguous and is now doubly motivated: **raise the
rear pair from 0.2527 to 0.4747 m** — an existing plate height, no new bracket — for
~4 points of blindness within 6 m, ~0% bump share, **and** a 3.3× improvement in rear
range precision (§3.3).

---

## 7. The cue set: one positive cue, defended

### 7.1 Bumper chroma is the identity + range cue

It is the only feature on an FRC robot that is *simultaneously* rule-mandated to exist,
rule-mandated to a known height band, and alliance-coded. Known height buys range from a
single edge (§3.2); alliance coding buys identity for free, which the belief layer
already has a channel for (`DetectionBatch.ident` / `ident_conf`, narrowing to 3
candidates — `belief/types.py:44-49`).

### 7.2 A complementary *presence* cue is NOT warranted — the census says so

The census measured exactly this question. Within 6 m, blind time under a band-only cue
is **0.143**; under a silhouette-based presence cue it is **0.128**. A whole second
detector removes **10%** of blind time (28% under the optimistic open-frame occluder
model). And the rescue is not general: `P(silhouette >10% visible | band blind)` is 57%
at <1.5 m, **2.2% at 1.5–3 m**, 6.9% at 3–5 m, 16.0% at 5–8 m.

Read that middle row. At the ranges where a policy most needs an opponent's position, a
silhouette cue rescues **one blind frame in forty-five**. The reason is stated in the
census and is decisive: when a robot is hidden it is usually hidden by something ≥0.5 m
tall — another robot's superstructure, the hub, a trench leg — which takes the whole
target, not just its band.

Worse, a silhouette detection carries **no range**. Its bottom is the contact line, which
is occluded by construction in the cases where it would be invoked, and its top is at an
unknown height (robots vary from 0.5 m to the 30 in expansion limit). A bearing-only
measurement is what it delivers, into a policy whose deficit is positions and velocities.

So: **no second positive cue.** The two regimes where rescue is real are addressed
without one — contact range by multi-camera fragment fusion (§4.1), and long-range
bump shadowing by top-edge ranging (§6c).

### 7.3 What the single cue costs, honestly

- **The sim's thresholds will not survive real hardware.** `chroma_min = 0.65` was tuned
  on rendered frames. The first probe run here found the failure immediately: the field's
  BUMP is orange (`core/model.py:69-70`, `rgba 0.90 0.42 0.14`), giving redness 0.53
  against a red bumper's 0.92 — separable in the sim at a 0.75 threshold, *not* reliably
  separable on a Bayer sensor under venue lighting with AWB, where orange HDPE and red
  bumper cloth are a genuine hue confusion at low saturation. The elevation gate (§4 [6])
  is what catches it: the BUMP crest ranges to `e ≈ 0.165`, and a bump is not 0.9144 m
  wide with free ends.
- **Black-bumper and mismatched-bumper robots.** The old module's objection
  (`robot_detect.py:21-25`) was that appearance-based detection is defeated by black
  bumpers and mismatched front-red/back-blue pairs. Under current rules that objection
  does not survive: bumpers must be alliance-coloured across the whole perimeter for the
  match. It does mean a detector that requires *saturation* will fail on faded, dirty or
  in-shadow cloth; the classifier must be a hue/chroma decision with a wide value
  tolerance, as `yellowness` already is for fuel (`fuel_detect.py:76-83`).
- **Everything measured here is geometric.** No contrast, motion-blur, exposure or
  lighting model. The census carries the same caveat. These are upper bounds.

---

## 8. Velocity

Position differencing at these rates is hopeless and the numbers say by how much:
`sigma_v = sqrt(2)·sigma_p/T` is **2.12 m/s** at T = 0.1 s, σ_p = 0.15 m, against robots
reaching 4.4 m/s. The current p50 0.63 m/s already reflects a filter, not differencing.

The shipped filter (`belief/tracker.py:84-121`: damped CV with `robot_vel_tau = 1e6`, so
pure CV, `robot_accel_sigma = 4.0`) is measured here against a truth trajectory driven by
bounded, correlated acceleration (OU, τ = 0.35 s, clipped to the measured
`max_accel = 6.2 m/s²` and `vmax = 4.4 m/s` from `docs/swerve_envelope_calibration.md`):

| T (s) | σ_p (m) | reported σ_v | **actual rms v** | actual rms p | consistency |
|---|---|---|---|---|---|
| 0.05 | 0.08 | 0.376 | 0.442 | 0.059 | 0.85 |
| 0.10 | 0.08 | 0.500 | **0.397** | 0.065 | 1.26 |
| 0.10 | 0.15 | 0.605 | **0.545** | 0.113 | 1.11 |
| 0.20 | 0.15 | 0.783 | 0.540 | 0.131 | 1.45 |
| 0.33 | 0.30 | 1.163 | 0.772 | 0.270 | 1.51 |

**The recommendation is: keep the CV filter, and spend the effort on σ_p.** Two negative
results support that, and both are worth having because they close off tempting work:

- **Rate is not the lever.** Velocity rms is essentially flat from T = 0.02 s to
  T = 0.33 s at fixed σ_p (0.31–0.34 m/s at σ_p = 0.05 excluding the T = 0.33 point;
  0.54–0.57 at σ_p = 0.15; 0.82–0.88 at σ_p = 0.40). Faster revisit does not buy
  velocity here.
- **A better motion model is not the lever either.** A Singer model (first-order
  Gauss-Markov acceleration, τ = 0.35 s) — which *exactly matches* the truth generator,
  the most favourable possible case — beats CV by **0.95–1.28×** over the whole grid
  (`sec5c`), with one 2.28× outlier at T = 0.33 s / σ_p = 0.05 that is a single-seed
  artefact, not a trend. An IMM or a constant-acceleration model will do no better
  against a swerve drive that changes its acceleration vector faster than any filter at
  these rates can follow.

σ_p is the only lever, and §3.3 says the band detector delivers **0.03–0.09 m within
4 m** where the band is visible. That predicts **velocity error ≈ 0.31–0.40 m/s p50**
against the current 0.63 — roughly 2×, and close to the floor set by how fast a swerve
robot actually changes velocity. **Do not promise better than ~0.3 m/s.**

### 8.1 Coasting, honestly

| coast (s) | CV σ_v (m/s) | CV σ_p (m) | reachable radius (m) | ratio |
|---|---|---|---|---|
| 0.30 (census p50) | 1.28 | 0.26 | 0.88 | 0.29 |
| 1.00 | 4.03 | 2.05 | 4.40 | 0.47 |
| 1.70 (census p90) | 6.81 | 5.83 | 7.48 | 0.78 |
| 3.00 | 12.01 | 18.05 | 13.20 | **1.37** |
| 6.24 (census p99) | 24.96 | 77.93 | 27.46 | **2.84** |

The CV covariance crosses the physical envelope at ~1 s of coast: it reports a 1σ speed
above `vmax` after **1.10 s** and, past ~2.5 s, a position spread larger than the whole
reachable set — and the field is only 16.5 × 8.1 m, so past 3 s it is claiming
uncertainty larger than the field. Uncertainty must be **clipped to reachability**, not
extrapolated:

```
sigma_v  <-  min(sigma_v, VMAX)
sigma_p  <-  min(sigma_p, |v|·age + 0.5·AMAX·age²,  VMAX·age)   # then clip to the field
```

and the **free-space channel** (§6b) subtracts from that set every bearing seen to be
clean carpet, which is what keeps a long coast from degenerating to "somewhere on the
field".

---

## 9. Specified diffs (not applied — these files are out of this task's ownership)

### 9.1 `pwrdrive/core/model.py` — the sim's robot cannot validate band ranging today

Two separate defects, and the second is the bigger one. Both are measured, the second by
`scripts/perception/sim_band_calibration.py`, which ray-casts each chroma boundary pixel
back to its 3-D hit and reads off the height — no assumption about the target's depth,
footprint or aspect enters.

**(i) The band is at the wrong height.** From the built model (mesh vertices → world):

```
robot0_mesh_chassis        z[-0.0054, +0.4721]
robot0_mesh_bumper         z[-0.0437, +0.0833]   rgba [0.067 0.067 0.867 1]
robot0_mesh_climber_outer  z[+0.0245, +0.1599]
```

The alliance-coloured mesh spans **z ∈ [−0.0437, +0.0833]** — the right thickness
(0.127 m, a legal 5 in bumper) planted **0.044 m below the carpet**, so its top face is
0.063 m below the rule's 0.14605 and its lower boundary is a carpet clip.

**(ii) The robot covers its own bumper.** Measured over 18 placements × 15 columns:

| boundary | measured height | sd | what it is |
|---|---|---|---|
| top | **0.0828 m** | 0.0015 | the bumper mesh's own top face — a real, constant height |
| bottom | **0.0168 m** | **0.0150** | where the climber and chassis meshes stop covering the bumper |

So the *rendered* alliance band is **0.066 m tall against the rule's 0.0826**, and its
lower boundary is not a height at all — it drifts with aspect and range. Two consequences
the detector had to be designed around:

- **The span estimator's elevation channel is dead against this asset.** It amplifies the
  edge heights by `r / band_height` — 36× at 3 m — so a 15 mm doubt about the bottom
  becomes 0.55 m of doubt about elevation, against the 0.165 m it has to resolve. The
  detector therefore ranges off the **top** edge and uses the span only as a *shape* gate
  (§13.2).
- **The coloured region does not trace the footprint.** The nearest visible coloured
  pixel sits ~0.25 m behind the footprint's nearest vertex (measured as the residual
  along-range bias, `SIM_BAND.silhouette_inset`), because the CAD bumper is inset and its
  corners are covered. On a real robot the bumper *is* the footprint's outer surface by
  rule, so `RULE_BAND.silhouette_inset = 0`.

**Fix**: raise the bumper mesh so its top face lands at `z = 0.14605` (shift the bumper
node up by `0.14605 − 0.0833 = 0.0628 m` relative to the mesh root — the meshes are
nested in the `box_hz` offset child body at `core/model.py:560+`), and either move the
climber/chassis meshes clear of `z < 0.14605` or accept that the sim's band is a stripe.
Then add a regression test asserting the `robot*_mesh_bumper` world z-extent covers
`[0.0635, 0.14605]` and that the alliance-chroma boundary heights, ray-cast, agree.

**Until that lands, every end-to-end number in §14 is taken with `SIM_BAND` and is a
measurement of the detector against a defective target, not a prediction of hardware.**

### 9.2 `pwrdrive/belief/sensor.py` — known-wrong constants

`B0610_HFOV_DEG = 98.0` / `B0610_VFOV_DEG = 70.0` (`sensor.py:83-85`) came from a
recommendation for a part the team did not buy. The modules are B0495 and the derived
optics give **77.94° H / 53.64° V** (`docs/camera_hardware.md` §1). `PROPOSED_MOUNTS` and
`OPTIMAL4_MOUNTS` were optimised against the 98° figure and their *aims* are therefore
provisional. The synthetic robot-detection noise model should also be re-fitted to §5's
covariance law rather than to `p_detect_robot = 0.90` with a hard occluder radius —
`docs/perception_readiness.md:1097` already flags the hard-binary occlusion model as the
wrong shape, and §3.4 now supplies the right one.

### 9.3 `pwrdrive/belief/tracker.py` + `config.py` — reachability clipping

In `_predict_arrays`, after `P_new[idx] = ... + Q`, clamp to the physical envelope:

```python
# A CV covariance grows without bound; a swerve robot does not. Past ~1 s of coast the
# unclipped filter reports a 1-sigma speed above its own vmax and, past ~2.5 s, a
# position spread larger than the reachable set (docs/robot_detection.md §8.1).
age = t - self.t_meas[idx]
v_mag = np.linalg.norm(x_new[idx][:, 2:], axis=1)
reach = np.minimum(self._c.vmax * age, v_mag * age + 0.5 * self._c.amax * age**2)
for k in (0, 1):
    P_new[idx, k, k] = np.minimum(P_new[idx, k, k], reach**2)
    P_new[idx, k + 2, k + 2] = np.minimum(P_new[idx, k + 2, k + 2], self._c.vmax**2)
```

with `vmax = 4.4`, `amax = 6.2` added to `TrackerConfig` (measured,
`docs/swerve_envelope_calibration.md`). Also raise `max_coast_robot_s` from **3.0 to
8.0** (`config.py:103`): the census p99 blind episode within 6 m is **6.24 s**, so 3.0
deletes tracks in the top few percent of episodes and forces a re-spawn with no identity.
A clipped, low-confidence, honestly-huge track is strictly better than a deleted one.

### 9.4 `pwrdrive/belief/encode.py` — an "I don't know" the policy can read

`_ROBOT_FEATS = 8` (`encode.py:37`) carries `conf` and `age` but no uncertainty
magnitude, and `conf` is *existence × localisation quality* multiplied together
(`types.py:88-92`), so "probably not there" and "definitely there, position unknown" are
the same number. Add two features (8 → 10):

```
sigma_pos = tanh(sqrt(max eigenvalue of P_pos) / POS_SIGMA_SCALE)
sigma_vel = tanh(sqrt(max eigenvalue of P_vel) / VEL_SIGMA_SCALE)
```

Both are already in the tracker's `P`; only the snapshot and the encoder need widening.
Without this the reachability clipping in §9.3 is invisible to the policy.

### 9.5 `FrustumReport.p_detect_fn` from real imagery

Stage [8] emits, per camera, per column, the range at which carpet first stops. A target
hypothesis at `(x, y)` maps to a column and a range; `p_detect` is high when that range
is beyond the hypothesis (clean line of sight), near zero when it is short (something is
in the way) or when the bearing is outside every frustum. That is a measured
`p_detect_fn` rather than a geometric one, and it is what makes negative information
trustworthy enough to act on.

---

## 10. Compute

Deployment is `pi-main` + `pi-cam1` + `pi-cam2`, 4 vCPU / 8 GB each
(`infra/pis/README.md:13-23`), with AprilTag detection already on CPU, going from
4 × 800×600 to 5 × 1920×1200 — **4.6× the pixels**.

Measured on one M3 Max core (`scripts/perception/bumper_geometry.py` §6; the 800×600 row
reproduces `fuel_detect`'s measured 11 ms, so the benchmark is calibrated):

| stage | Mpx | threshold ms | label ms | total |
|---|---|---|---|---|
| 1920×1200 RGB, full frame | 2.30 | 28.4 | 10.9 | **39.3** |
| 1920×1200 RGB, band rows only | 0.88 | 11.7 | 4.1 | 15.8 |
| 960×1200 YUY2 chroma plane | 1.15 | 15.5 | 5.6 | 21.1 |
| **960×1200 chroma, band rows only** | 0.44 | 6.0 | 2.2 | **8.1** |
| 800×600 RGB (old rig) | 0.48 | 6.5 | 2.4 | 8.9 |

Two hardware facts do the work, and they compose:

- **YUY2 is 4:2:2** — the AR0234's native USB format (`calibration.py:74-79`). Chroma
  arrives at 960×1200: **half horizontal, full vertical**. Range is a *row* measurement,
  so the subsampled axis is the one the detector does not need; the cost is 0.5 px of
  bearing at f = 1187, i.e. 0.024°. And it needs no debayer and no RGB conversion at all.
- **The band lives in a horizon-anchored row window.** For r ∈ [1, 8] m the band
  occupies 38% of the rows from a front plate and **17%** from a rear plate. The window
  is a function of `cam_h`, pitch and calibration — known constants, not a search.

Together: **the whole-frame naive port is 39.3 ms/camera and the designed path is
8.1 ms/camera**, i.e. the 5-camera 1920×1200 rig costs slightly *less* per camera than
the old 4-camera 800×600 rig did. Split 2/2/1 across the three Pis at 15 Hz per camera,
that is ~0.25 core per camera on this machine.

**The Pi derating is the part I have not measured.** A Pi 5 Cortex-A76 core is
plausibly 3–5× slower than an M3 Max P-core on this NumPy/SIMD workload, which would put
2 cameras at 15 Hz at 0.7–1.2 of one core — fitting alongside AprilTag on a 4-core Pi,
but only just, and the fifth camera needs a home (`pi-main` has no camera today).
**This must be measured on the actual Pi before the layout is committed**; the two
levers if it does not fit are the sensor's own binned 960×600 @ 80 fps mode (halves the
band pixels, §3.3 says that is still 12.2 px at 4 m) and dropping to 10 Hz, which §8
shows costs essentially nothing in velocity.

---

## 11. What remains unsolvable by detection alone

Stated plainly, so nothing downstream pretends otherwise.

1. **Full occlusion.** 25.9% of frames within 6 m, 20.1% within 3 m. No cue, no lens, no
   mount height changes this; 51.7% of it is another robot and 33.6% is the hub, which is
   1.53 m tall. The only responses are a motion model with reachability-clipped
   uncertainty, the free-space channel, and a policy trained to behave sanely on stale
   information.
2. **The centre of a one-end-cut band.** 0.264 m of cross-range uncertainty is
   irreducible from a single view. Two cameras or two frames fix it; one cannot.
3. **Beyond ~8 m.** 68.3% of pairs are geometrically blind there anyway. The band is
   12 px, which is workable, but the occlusion makes it moot: that regime needs an honest
   "unknown", not a detector.
4. **Identity through a scrum.** Alliance colour narrows to 3 candidates and no further.
   Bumper *numbers* need OCR at a resolution the census's pixel budget does not support
   past ~2 m. After a multi-second occlusion, track-to-robot association is a guess with
   a prior, and the belief layer's identity decay
   (`identity_forget_tau = 25.0`) is the right shape but is not evidence.
5. **The dead-ahead azimuth wedge.** 42.9° at 1.5 m on the AR0234's real 77.9° lens,
   worse than the OV2311 rig it replaces. That is a **lens** problem with a lens fix
   (98° H needs EFL 2.50 mm, M12, ~an order of magnitude cheaper than the cameras
   already bought — `docs/camera_hardware.md` §3) and no detection architecture touches
   it.

---

## 12. What I could not verify

- **End-to-end detector accuracy.** The sim's bumper mesh is at the wrong height (§9.1),
  so the architecture's accuracy is *predicted* from the verified geometry and the
  census, not measured against rendered frames. Fix §9.1 first, then re-run
  `measure_detectors.py`. Everything in §3 and §5 is round-tripped against forward
  projection in `tests/test_robot_detect_geometry.py`, which is a real check of the
  mathematics and not of the pipeline.
- **The chroma classifier on real hardware.** No real AR0234 frames exist in this repo.
  The red-vs-orange separation demonstrated here (0.92 vs 0.53) is a property of the
  sim's materials, not of an AWB'd Bayer sensor in a venue.
- **Pi 5 throughput.** §10's derating is an estimate. Measure it.
- **Edge-localisation noise.** The whole error budget is quoted at `sigma_0 = 1 px`.
  Subpixel chroma-edge fitting on a clean edge should beat that; motion blur, MJPG
  artefacts and a 5 ms exposure (2.18° of yaw at `max_omega`, `docs/camera_hardware.md`
  §5) will be worse. 1 px is a guess in the middle, and every σ in §3.3 scales linearly
  with it.
- **How opaque a real FRC robot is above its bumper.** The census's largest modelling
  uncertainty, bracketed at blind 42.1% (solid) vs 26.7% (see-through). It moves the
  robot share of blind frames from 51.7% to 6.6%. It does not change this architecture —
  the band cue and the free-space channel are the right answer under both brackets — but
  it changes how much of the residual is worth attacking.
- **Mount pitch calibration.** §3.3 requires ~0.1°. The CAD says all plates are perfectly
  vertical (`render/cameras.py:31-35`); nobody has measured an assembled robot.
- **Whether the five modules are physically mounted at all.** `robot_code.md` still
  describes 4 × OV2311 at 800×600.

---

# Part II — built, and measured under occlusion

Everything below is produced by:

```
uv run python scripts/perception/sim_band_calibration.py                     # SIM_BAND
PWRDRIVE_CAMERA_RIG=ar0234_5cam \
  uv run python scripts/perception/robot_detect_eval.py --rollouts 6 --seconds 16
PWRDRIVE_CAMERA_RIG=ar0234_5cam uv run python scripts/perception/robot_detect_diag.py
uv run python scripts/perception/measure_detectors.py                        # head-to-head
uv run pytest -q tests/test_robot_detect.py tests/test_robot_detect_geometry.py
```

## 13. What was built

`pwrdrive/perception/robot_detect.py` — the floor-interruption detector is gone; its
failure decomposition is preserved in §1 because the code that produced it no longer
exists. What replaced it:

```
band_row_window   horizon-anchored rows a band at r in [0.8, 8] m can occupy
alliance_mask     (C - max(others))/C > t  written as  max(others) < (1-t)*C
column_runs       one flatnonzero over the window; runs never straddle a column
_group_fragments  chain runs across adjacent columns; four edge-cut flags
_resolve          span shape gate -> top-edge range -> square-footprint centre -> cov
_merge            fuse fragments of one target split by an occluder
RobotTracker      CV, alliance-gated, reachability-clipped coasting
```

Each detection carries robot-frame position, field-frame position, a full 2×2
covariance, alliance, visible fraction, confidence, `n_cols`, recovered elevation and
which estimator produced it. There is no `truncated` boolean.

### 13.1 Three things the architecture did not anticipate, all found by measuring

**(a) The band ranges to a SURFACE, and §3 never said what to do about it.** The old
detector had no model of this at all and the architecture document glossed it. For a
square footprint of half-side `a` at line-of-sight-relative yaw `ψ`, the silhouette is
`2a(cos ψ + sin ψ)` wide and the body's nearest point is `a(cos ψ + sin ψ)` in front of
the centre — the *same* quantity. So

```
r_centre = r_nearest_visible_surface_point + W_apparent / 2
```

is exact for an unoccluded silhouette and needs no footprint constant, and when an end is
cut it degrades to `+ a·E[κ] = + 0.582 m` with the spread carried in σ. Anchoring on the
**nearest** visible column rather than the median one is worth **+0.09 m of p50 accuracy
and takes badly-centred detections from 37.5% of the output to 12.4%** — the median
column's range is whatever part of the target happens to be visible.

**(b) The field wears the detector's cue on the floor.** `_TAPE_RED_RGBA`
(`core/model.py:77`) is redness **0.81** and `_TAPE_BLUE_RGBA` blueness **0.65**, both
past any usable chroma gate; the orange BUMP reaches 0.54. A detector that ranges off one
horizontal edge will happily range a painted line. The **shape gate** — the observed band
height in units of the modelled one, `r_edge / r_span ∈ [0.35, 2.20]` — plus the apparent
width cap is what stops it: **51.8% of detections were false positives without them and
8.7% with them.** This is not a sim artefact; real fields have alliance-coloured tape.

**(c) The chroma classifier does not need floating point.**
`(C − max(others))/C > t` is exactly `max(others) < (1−t)·C`, two integer compares on the
uint8 frame. That plus restricting the run extractor to columns that contain any alliance
chroma took the detector from **21 ms to 4.1 ms per 1920×1200 frame**.

### 13.2 Which estimator is believed, and why it is not a preference

`BandModel` carries `z_hi_sigma` / `z_lo_sigma` — how well each boundary is a *known
height* rather than an accident of the target's own structure. The elevation the span
estimator recovers is those sigmas amplified by `r / band_height`:

| band | height | z_lo σ | σ_e at 3 m | can it resolve a 0.165 m BUMP? |
|---|---|---|---|---|
| RULE_BAND | 0.0826 | 0.005 | 0.18 m | only inside ~1.2 m |
| SIM_BAND | 0.0658 | 0.0150 | 0.55 m | no |

So the top edge supplies the number, the span supplies the shape gate, and elevation is
taken from the **field map** (`field_static_boxes`) with the span allowed to vote only
while `σ_e ≤ elev_tol`. That is a correction to §3.2, which presented the span as the
elevation recoverer without bounding its resolution.

## 14. Measured: occlusion-stratified accuracy

6 rollouts × 16 s × 15 Hz of the occlusion census's own 6-robot scenario model, robot0
observing, 5 × AR0234 at 1920×1200, every frame rendered through the real intrinsics.
**n = 7200 (frame, target) observations over 1440 frames × 5 cameras.** Every stratum is
cut on GROUND TRUTH — visible fraction by `mujoco.mj_ray` against the geometry the
renderer draws, range from the true poses. Nothing is bucketed by the detector's own
estimate; that self-confounding flaw is what `measure_detectors.py:95` did to the fuel
detector.

**Headline, over targets with any band sample in any frustum (n = 6018):**

| | |
|---|---|
| position error | **p50 0.213 m, p90 0.598 m** |
| within 0.5 m | **82.1%** |
| recall | 26.7% (60% of the population is fully occluded — see the strata) |
| alliance ID correct | **98.6%** |
| track position error (what the policy reads, incl. coasting) | p50 0.385 m, p90 1.120 m |
| velocity error | p50 1.58 m/s, p90 3.79 m/s |
| badly-centred (0.75–1.5 m from a real robot) | 12.4% of detections |
| **phantom** (>1.5 m from every robot) | **8.7% of detections, 0.24 per 5-camera frame** |
| detect cost | p50 **4.1 ms**, p90 8.5 ms per camera-frame |

**By ground-truth visible fraction (best camera):**

| stratum | n | recall | p50 pos | p90 pos | <0.5 m | alliance | p50 track |
|---|---|---|---|---|---|---|---|
| **full ≥0.95** | 463 | 80.8% | **0.124** | 0.187 | **100.0%** | 100.0% | 0.190 |
| partial 0.60–0.95 | 613 | 72.6% | **0.166** | 0.304 | 97.8% | 100.0% | 0.201 |
| partial 0.30–0.60 | 610 | 70.3% | **0.250** | 0.509 | 89.3% | 99.8% | 0.300 |
| partial 0.05–0.30 | 737 | 53.1% | **0.390** | 0.659 | 66.0% | 95.7% | 0.476 |
| occluded <0.05 | 3595 | 5.5% | 0.584 | 0.676 | 29.6% | 96.5% | 0.768 |

**By ground-truth range:**

| range | n | recall | p50 pos | p90 pos | <0.5 m | p50 track |
|---|---|---|---|---|---|---|
| 0–1.5 m | 385 | 91.7% | 0.531 | 0.657 | 45.9% | 0.554 |
| 1.5–3 m | 678 | 88.2% | **0.163** | 0.433 | 92.1% | 0.228 |
| 3–5 m | 560 | 70.9% | **0.150** | 0.493 | 90.4% | 0.276 |
| 5–8 m | 1142 | 37.5% | 0.240 | 0.492 | 90.4% | 0.458 |
| >8 m | 3253 | 1.9% | 0.334 | 0.650 | 80.6% | 1.044 |

**Partially occluded only (0.05 ≤ visible fraction < 0.95), by ground-truth range** —
this is the table the task asks for, because a detector that is excellent when unoccluded
and useless otherwise has not solved the stated problem:

| range | n | recall | p50 pos | p90 pos | <0.5 m | alliance |
|---|---|---|---|---|---|---|
| 0–1.5 m | 243 | 97.1% | 0.419 | 0.664 | 59.7% | 98.7% |
| **1.5–3 m** | 410 | **97.6%** | **0.179** | 0.417 | **93.5%** | 99.0% |
| **3–5 m** | 228 | **97.8%** | **0.200** | 0.564 | **86.5%** | 100.0% |
| 5–8 m | 471 | 73.2% | 0.256 | 0.455 | 92.5% | 99.4% |
| >8 m | 608 | 10.0% | 0.333 | 0.652 | 80.3% | 85.2% |

**Recently occluded** (fully hidden at some point in the last 1.0 s):

| stratum | n | recall | p50 pos | p50 vel | p50 track |
|---|---|---|---|---|---|
| recently occluded | 5409 | 24.8% | 0.247 | 1.703 | 0.480 |
| continuously seen | 609 | 81.8% | 0.144 | 1.165 | 0.216 |

### 14.1 Is the covariance honest?

The question that matters most for a detector whose whole design is "report a wider
ellipse rather than nothing". Mahalanobis distance from each detection to the nearest
real robot within 1.5 m, 2 dof (χ²₂ median 1.39, 95% at 5.99):

| version | p50 d² | inside 68% | inside 95% |
|---|---|---|---|
| geometric budget only (§5 as written) | **12.53** | 24.5% | 40.9% |
| + empirical floors, + measured asset inset | **2.14** | 50.6% | 72.1% |

The geometric budget of §5 is **confidently wrong** on real imagery — it assumes the
visible chroma *is* the silhouette and the footprint *is* a square of known size, and
neither holds. Two empirical floors close most of the gap and are declared as such in
`RobotDetectorConfig` (`sigma_centre_m = 0.16` cross-range, `sigma_depth_m = 0.10`
along-range), fitted to the measured residuals rather than derived. **They are fitted to
the SIM asset and must be re-fitted on hardware.** Residuals after:

| axis | bias | \|err\| p50 | \|err\| p90 | declared σ p50 |
|---|---|---|---|---|
| along-range | +0.139 m | 0.212 | 0.635 | 0.253 |
| cross-range | −0.003 m | 0.167 | 0.413 | 0.277 |

Still 1.5× overconfident at the median, and the residual +0.14 m along-range bias is
real. Both are honest to report and neither should be papered over with a bigger σ.

## 15. The bar, head-to-head

Same protocol, same 17 placements, same generous BEST-of-N metric (minimum error over
every detection in every camera: oracle association, no false-positive penalty), same
as-built 4 × OV2311 rig at 800×600 (`measure_detectors.py`):

| | floor-interruption detector | band detector |
|---|---|---|
| p50 position error | 1.48 m | **1.06 m** |
| p90 | 2.74 m | 3.57 m |
| placements within 0.5 m | **0/17** | **4/17** |
| detect cost p50 | 25.4 ms | **1.0 ms** |

That is a real but unimpressive win, and the reason is worth stating: **on 800×600 the
sim's 0.066 m band is 10 px tall at 3 m and 5 px at 6 m**, and only 11 of 68
(placement, camera) pairs have the opponent inside any frustum at all — the 4-camera
ring's 42.9° dead-ahead wedge. The band cue does not survive that rig. On the 5 × AR0234
rig the same isolated-placement diagnostic gives:

| | 4 × OV2311 @ 800×600 | 5 × AR0234 @ 1920×1200 |
|---|---|---|
| range residual bias | +3.78 m | **+0.050 m** |
| \|range err\| p50 / p90 | 3.78 / 4.57 m | **0.108 / 0.225 m** |
| bearing \|err\| p50 | 3.46° | **2.80°** |

**Stated plainly.** Against the bar of p50 1.48 m and 0/17 within 0.5 m: on the honest
occlusion-stratified harness the band detector achieves **p50 0.213 m overall and 82.1%
within 0.5 m**; **0.124 m with 100% within 0.5 m when the target is fully visible**; and
in the stratum that decides whether the problem is solved — **partially occluded targets
at 1.5–5 m — p50 0.18–0.20 m, 86–94% within 0.5 m, at 97–98% recall.** The detector is
*not* excellent-when-unoccluded and useless otherwise: the 1.5–5 m partial stratum is
within 25% of the fully-visible stratum's accuracy, and its recall is higher (97.6% vs
80.8%, because a fully-visible target is often fully visible *and* 9 m away).

Where it is genuinely weak, and these are not hidden by the aggregate:

- **Inside 1.5 m: p50 0.53 m.** From a pitch-0 front plate at 0.47 m the near half of the
  target's band is below the bottom of the frame, so the fragment that remains is the far
  structure. This is the contact-range regime §4.1 said multi-camera fusion would carry;
  it does not carry it well. A few degrees of nose-down pitch is the obvious fix and is
  untested.
- **Beyond 8 m: recall 1.9%.** By design (`max_range = 8`), and the census says 68.3% of
  those pairs are geometrically blind anyway.
- **Phantoms at 8.7% of detections / 0.24 per 5-camera frame.** Alliance-coloured field
  paint and fragments of the ego's own alliance. Not zero, and the tracker's spawn
  threshold has to hold the line.

## 16. Velocity — measured, and the negative result confirmed

**p50 1.58 m/s, p90 3.79 m/s** against the belief layer's recorded p50 0.63 m/s. That
comparison is not like-for-like and saying otherwise would be dishonest: **0.63 m/s was
measured with `belief/sensor.py`'s SYNTHETIC robot detections** (`p_detect_robot = 0.90`,
a hard occluder radius, small injected noise), not with any detector reading imagery.
This is the first velocity number taken from real frames.

The tracker sweep re-runs the *recorded detection stream* through alternative filters, so
the detector is held fixed and only the filter varies:

| accel_sigma | gate | p50 vel | p90 vel | p50 vel (smoothed truth) | p50 track pos |
|---|---|---|---|---|---|
| 1.5 | 99% | 1.259 | 3.424 | 1.228 | 0.505 |
| 2.5 | 99% | 1.345 | 3.508 | 1.300 | 0.500 |
| 4.0 | 99% | 1.344 | 3.542 | 1.316 | 0.506 |
| 6.0 | 99% | 1.318 | 3.429 | 1.319 | 0.468 |
| 1.5 | 95% | 1.247 | 3.289 | 1.227 | 0.488 |
| 6.0 | 95% | 1.328 | 3.654 | 1.325 | 0.471 |

**Flat.** §8's negative results survive contact with real detections: the filter is not
the lever. The floor is set by σ_p and the revisit pattern, and the CV filter is already
at it — `kf_mc` at the measured operating point (T ≈ 0.25 s from 27% per-frame recall at
15 Hz, σ_p ≈ 0.30 m) predicts an rms velocity error of 0.758 m/s per axis, i.e. a 2-D
median of ~0.89 m/s. Measured 1.25–1.58. The gap is correlated detection bias (§14.1's
+0.14 m along-range residual is not white) and the scenario generator's own p99
acceleration of 40 m/s² against a robot's real 6.2 — the smoothed-truth column moves the
answer by 3%, so that is not the main term.

**§8 predicted "velocity ≈ 0.31–0.40 m/s p50, do not promise better than ~0.3".** That
prediction assumed σ_p = 0.03–0.09 m, the pixel-noise-limited edge budget. The measured
σ_p is 0.21 m — 3–7× larger, because the band's edges are not pixel-noise-limited, the
footprint is not exactly known, and partial occlusion moves the centre. **The honest
number to promise is ~1.3 m/s at the current σ_p, and the only way to 0.4 m/s is to get
σ_p to ~0.08 m**, which needs the sim asset fixed (§9.1) before it can even be measured.

Coasting behaves as designed — the reachability clip holds:

| coast age | n | p50 track pos err | p50 σ_p | p50 σ_v |
|---|---|---|---|---|
| fresh <0.15 s | 2738 | 0.294 | 0.160 | 0.714 |
| 0.15–0.5 s | 313 | 0.676 | 0.421 | 0.945 |
| 0.5–1.5 s | 299 | 0.721 | 1.168 | 1.303 |
| >1.5 s | 123 | — | 2.462 | 1.661 |

σ_p overtakes the actual error by 0.5 s and keeps growing; σ_v never passes `vmax = 4.4`.
An unclipped CV filter would report σ_v = 6.8 m/s at 1.7 s of coast (§8.1).

## 17. Compute, against the Pi budget

Measured inside the evaluation, on rendered 1920×1200 frames on one M3 Max core:

| | p50 | p90 |
|---|---|---|
| per camera-frame | **4.1 ms** | 8.5 ms |
| 5 cameras | **20.6 ms** | 42.5 ms |
| per camera-frame, 4 × OV2311 @ 800×600 | 1.0 ms | 2.6 ms |

Against §10's design budget of 8.1 ms/camera: **the measured path is 2× under it at the
median and at it at p90**, and the naive full-frame port §10 costed at 39.3 ms was
measured at 21 ms before the integer-chroma and active-column changes. The row window is
605 rows of 1200 for a front plate at `min_range = 0.8` — wider than §10's 38% because
that figure assumed `r ≥ 1 m`.

Split 2/2/1 across `pi-main` + `pi-cam1` + `pi-cam2` at 15 Hz, that is 2 × 4.1 ms × 15 =
0.12 core per Pi on this machine. **The Pi 5 derating remains unmeasured**; at the
estimated 3–5× it is 0.4–0.6 core per Pi, which fits alongside AprilTag. That must still
be measured on the actual hardware before the layout is committed.

## 18. Corrections this measurement forces on Part I

1. **§5's covariance is overconfident by 3× in scale on real imagery** (p50 Mahalanobis
   12.53 against 1.39). The geometric terms are right; what was missing is that the
   visible chroma is not the silhouette and the footprint is not exactly square. Two
   empirical floors are now declared in `RobotDetectorConfig` and must be re-fitted on
   hardware.
2. **§3.2 oversold the span estimator's elevation channel.** It resolves elevation only
   while `r/band_height × σ_z ≤ 0.05 m` — inside ~1.2 m for a real bumper, never for the
   sim's. The field map is the primary elevation source; the span votes when it can.
3. **§3.4's "partial occlusion damages cross-range only" is 80% right.** Not knowing
   where along the silhouette you are also costs range, at `E[tan ψ] = 0.44` of the
   cross-range cost, because the surface is not flat. `sigma_cross` still dominates
   (2.3:1 at 30% visible), so the anisotropy claim stands; the along-range axis is not
   untouched.
4. **§4's stage [5] "both edges free → SPAN" is inverted in practice.** The top edge is
   the number and the span is the gate. §13.2.
5. **§8's velocity prediction was optimistic by 3×**, entirely through σ_p. The negative
   results (rate is not the lever, the motion model is not the lever) are confirmed.
6. **§4.1's claim that contact range is carried by multi-camera fragment fusion is not
   supported.** Inside 1.5 m the measured p50 is 0.53 m, the worst range bucket. The
   fragments are there and the covariances point the right way, but the near half of the
   band is below the frame from a level 0.47 m mount. Nose-down pitch is the untested fix.
7. **§9.1 is bigger than a mesh offset** — the robot covers its own bumper. §9.1 above.

## 19. What I still could not verify

- **Anything about hardware.** No real AR0234 frames exist in this repo. The chroma
  thresholds, the two empirical covariance floors, `sigma_bearing`, and every claim about
  separating a red bumper from orange HDPE are properties of the sim's materials under
  the sim's lighting. On a Bayer sensor with AWB under venue lighting they are guesses.
- **The rule band end-to-end.** Every measured number is against `SIM_BAND`. The
  detector's `RULE_BAND` path is exercised only by `tests/test_robot_detect.py`'s
  synthetic frames, where the geometry is exact by construction.
- **Pi 5 throughput.** Still an estimate.
- **The scenario distribution.** Inherited from the census: a hand-written behaviour
  model, not logged play, and its p99 acceleration is 6× a real swerve's.
- **Mount pitch.** Every number is at pitch 0 because the CAD says the plates are
  vertical. Nobody has measured an assembled robot, and §3.3 wants 0.1°.
- **Two same-alliance robots touching.** Their merged fragment exceeds the width gate and
  is dropped rather than split. The census puts pinning at ~0.98 m separation, which is
  usually two fragments, but "usually" is not measured.
- **The free-space channel is emitted but not consumed.** `unobstructed_bearings` says
  "no bumper band was *observed* inside R at this bearing", which is weaker than "no robot
  is there" — a fully occluded robot produces the same profile. Wiring it into
  `FrustumReport.p_detect_fn` needs the occlusion prior folded in (§9.5) and is not done.

---

# Part III — after adversarial review: what is fixed, what it costs, and what it measures

Everything below is produced by:

```
PWRDRIVE_CAMERA_RIG=ar0234_5cam uv run python scripts/perception/robot_detect_eval.py --rollouts 6 --seconds 16
PWRDRIVE_CAMERA_RIG=ar0234_5cam uv run python scripts/perception/forward_seam.py
PWRDRIVE_CAMERA_RIG=ar0234_5cam uv run python scripts/perception/sim_band_calibration.py
uv run python scripts/perception/measure_detectors.py
uv run pytest tests/test_robot_detect.py tests/test_robot_detect_geometry.py
```

## 20. The approach, and why it survived review

An FRC robot is required by rule to wear alliance colour across a **known height band**
(`manual.md:366`, BUMPER ZONE 2.5–5.75 in; G410 forbids lifting it out). That is the
only feature on an opponent that is simultaneously *required to exist*, *required to sit
at a known height*, and *alliance-coded*. A known height is what converts a bearing into
a **range**, by exactly the geometry `fuel_detect` uses against the floor plane to reach
p50 0.091 m. Nothing else on a robot offers all three.

The team lead's objection — "a slightly occluded bumper becomes fully undetectable" — is
correct about *a detector that fits a rectangle to the band*, and it is what the
representation is built to avoid. The band is read as **per-column vertical runs**. An
occluder removes whole columns; the range estimator does not care, because the edge row
is one independent estimate per surviving column and `sigma_r` falls as `1/sqrt(n_cols)`.
There is no `truncated` flag and no completeness gate anywhere in the pipeline: `n_cols`
and the visible width enter the covariance monotonically, so **fewer visible pixels
means a larger reported covariance, never a dropped detection**.

The measurement says the objection does not bite in the band that matters. Partially
occluded targets at 1.5–5 m are localised within 0.5 m **81.1–83.7% of the time**,
against **79.0%** for fully visible targets — the partial stratum is *not* materially
worse than the clean one, and its recall is *higher* (91.7–93.4% vs 79.0%), because a
partially occluded robot is by definition a near one.

Where the objection does bite is elsewhere, and honestly: **full** occlusion (§23b) and
**structural** occlusion by field geometry (§23c) are not detection problems and no
detector fixes them.

## 21. Geometry and the error law

### 21.1 Ranging

For a band edge at known height `z` seen at normalised image row `yn` from a camera at
height `h` under nose-down pitch `p`, with `A = fwd/down` the ray's forward-to-down
ratio:

```
r_forward = (h - z - e) * A            e = carpet elevation under the TARGET
sigma_r   = r^2 * sigma_v / (f * (h - z - e) * sqrt(n_cols))
```

The **drop** `h - z - e` is the whole story. A front plate at 0.4747 m has 0.392 m of
drop to the sim band's top; a rear plate at 0.2527 m has 0.170 m. The same pixel of row
noise is worth **2.3x more range error on the rear pair**, and every covariance term
(noise, mount height, mount pitch) divides by the same drop. That is the single
strongest argument for the mount-height recommendation in §26.

The band's angular **span** gives a second range, immune to mount height, mount pitch
and target elevation, at ~6x the noise:

```
r_span = H_band * A_top * A_bot / (A_top - A_bot)
e_span = h - (z_top A_top - z_bot A_bot) / (A_top - A_bot)
```

`r_span` is **not** used as the number. It is used as a **shape gate** (§22) and, only
where its elevation resolution beats what it must resolve, as the elevation channel.
That resolution is `sigma_e = (r / H_band) * hypot(z_hi_sigma, z_lo_sigma)` — an
amplification of **36x at 3 m** — so it can separate carpet from a 0.165 m BUMP crest
only inside ~1.2 m for a real bumper and never for the sim's asset. Which estimator is
believed follows from `BandModel`'s own edge sigmas, not from preference.

### 21.2 The band ranges to a SURFACE

For a square footprint of half-side `a` at line-of-sight-relative yaw `psi`, the
silhouette is `2a(cos psi + sin psi)` wide and the body's nearest point is a vertex at
that same distance in front of the centre. So

```
r_centre = r_nearest_visible_column + a * kappa,     kappa = 0.5 * apparent_width / a
```

is exact for an unoccluded view and needs no fitted footprint constant. Anchoring on the
**nearest** visible column rather than the median is worth +0.09 m at p50 and takes
badly-centred detections from 37.5% of output to 11.8%.

### 21.3 Which axis partial occlusion damages

With one end of the silhouette cut, the centre lies anywhere in the width the occluder
could be hiding: `sigma_cross` saturates at ~0.26 m, independent of range. Not knowing
*where along the silhouette* you are also costs range, but only at `E[tan psi] = 0.44`
of what it costs cross-range. The damaged axis is **cross-range**; the previous detector
inflated the along-range axis, which is the wrong one.

## 22. The gates, and what each one is worth

Measured by ablation over 240 frames x 5 cameras of the census scenario
(`/tmp/adv`-style harness; unconditional P(err<0.5 m) over all targets, phantom = a
detection more than 1.5 m from every robot):

| variant | P(err<0.5 m) | detections | phantom |
|---|---|---|---|
| all gates on | 23.7% | 505 | **4.0%** |
| no depth-extent gate | 23.4% | 523 | 5.5% |
| **no shape gate** | 24.0% | 763 | **19.1%** |
| no field bounds | 23.7% | 506 | 4.2% |
| no width gate | 22.9% | 495 | 4.0% |
| hard chroma only (no soft gate) | 24.9% | 525 | 8.0% |
| merge without the width guard | 22.9% | 495 | 4.0% |

Read that as: **the gates cost essentially nothing in accuracy and are worth a factor of
five in phantoms.** The shape gate alone is the difference between 4.0% and 19.1%.

- **Shape gate** — `r_edge / r_span` in `[0.35, 2.20]`: the observed band height in units
  of the modelled one. Now applied whenever *any column* shows both boundaries, not only
  when the whole fragment does. Restricting it to uncut fragments was the hole through
  which 41 of 64 empty-field tape detections arrived.
- **Depth-extent gate** — `r_cols` p95 − p5 must fit `1.15 x footprint` plus 3 sigma. A
  square footprint spans at most `2a max(cos psi, sin psi)` = one full side in depth,
  whatever is occluded; a painted line receding across the image spans metres. This is
  the only gate that fires on a floor stripe whose near edge is off-frame, which is
  exactly the near-field case where no span exists.
- **Width gate** — a square cannot subtend more than its own diagonal.
- **Field bounds** — a robot CENTRE cannot come within half a footprint of the wall
  (`bounds_inset_m = 0.30`), and cannot be inside a HUB (`reject_static`, filtered on
  height so a robot on a BUMP or in a TRENCH survives). Both are now applied **inside**
  `detect_robots`; previously they were left to a caller and no caller applied them.

### 22.1 The tape lines, and why chroma cannot be the gate

`_TAPE_RED_RGBA` (`core/model.py:77`) is redness **0.81**; `_TAPE_BLUE_RGBA` is blueness
**0.65**. Both are past any chroma threshold that would still admit a shaded bumper. The
painted ALLIANCE ZONE lines at x = 4.0033 and x = 12.5377 are therefore *unfilterable by
colour*, and they are present in every match. They must be rejected **geometrically** —
which is what the shape and depth-extent gates do, because a stripe lying on the carpet
has a completely different apparent depth from a vertical band at a known height.

A margin-based rejection around the known tape x-coordinates was considered and
**rejected**: robots drive across the alliance line constantly, and a 0.6 m exclusion
strip across the field would blind the detector exactly where scoring happens.

Result, `staticfp.py` (ego alone on the field, 300 poses x 5 cameras):

| | before | after |
|---|---|---|
| false detections | 64 (0.21 / 5-camera frame) | **7** (0.02) |
| ... above the tracker's spawn threshold | 95.3% | 40% (0.04 / frame) |
| reported outside the field | 9.4% | **0%** |

With the soft chroma gate re-enabled (§25) the raw count is 30 (0.10/frame), of which
40% clear `spawn_confidence` — **0.04 spawnable phantoms per frame against 0.20 before**.

And the outcome that actually mattered: on an empty field with the ego parked
(`/tmp/adv/dynamics.py` case C), the old code held **three stationary "opponents" at
sigma_pos 0.067–0.079 m after 5 s**, one outside the field. The same script now reports
**`ndet=0 ntracks=0` at every timestep**.

## 23. The three occlusion cases

### (a) PARTIAL — part of the band visible

Handled by construction: per-column runs, `sigma_r ~ 1/sqrt(n_cols)`, `sigma_cross`
saturating at the hidden width, no completeness gate. Measured (§24): partial targets at
1.5–5 m are within 0.5 m 81–84% of the time at 92–93% recall, against 79% / 79% for
fully visible ones.

One partial case is **not** handled by the covariance alone, and is now flagged
explicitly. A fragment seen past the edge of a *nearer* robot anchors its centre solve
on the occluder's boundary rather than on its own near vertex, and it can do so while
showing a plausible width and a clean top edge — a confident wrong answer, not a wide
one. Visible width does not detect this; the presence of a **nearer alliance band
angularly adjacent** to this one does. `_flag_occluded` inflates both axes by the
footprint's own depth extent and cross extent and drops confidence 20% when that
condition holds. It costs nothing in accuracy (ablation: 23.7% either way) and it is the
only cheap signal available.

### (b) FULL — the target hidden entirely

No detector fixes this and this one does not pretend to. What the system does instead:

- The tracker coasts on a constant-velocity model with uncertainty **clipped to the
  reachable set** (`P_xx <= P_at_fix + reach^2`, `P_vv <= vmax^2`, then to the field), so
  a long coast is expressible as "I do not know where this robot is" rather than as a
  number the policy will read as a position. Unclipped, a CV filter reports a 1-sigma
  speed above the robot's own vmax after 1.10 s and a position spread larger than the
  field after 3 s.
- Coast honesty, measured: at 0.5–1.5 s of coast `P(|err| > sigma_p)` is **23.9%** and at
  >1.5 s it is **0.0%** — the declared sigma overtakes the actual error, which is the
  property that matters. On fresh tracks it is 58.1%, against the 2-D isotropic nominal
  of 60.7%: **calibrated, not overconfident.** (The critic's 71.9% figure was against the
  same nominal and *was* overconfident.)
- `unobstructed_bearings` emits the free-space byproduct of the same column scan. Read it
  exactly as stated: it says a band was not **observed**, which is weaker than "no robot
  is there" — a fully occluded robot produces the same profile. §27 specifies how it
  enters `FrustumReport.p_detect_fn` with the occlusion prior, not as a hard carve. **It
  is emitted but not yet wired.**
- `max_coast_s = 8.0` against the census p99 blind episode within 6 m of 6.24 s.

### (c) STRUCTURAL — field geometry and the observer's own body

This is a mounting question and it now has a measured answer. See §26.

## 24. Measured accuracy, stratified on ground truth

`robot_detect_eval.py`, 6 rollouts x 16 s x 15 Hz of the census's own 6-robot scenario,
5 x AR0234 @ 1920x1200, every frame rendered through the real intrinsics with
Brown-Conrady distortion. **n = 7200 (frame, target) over 1440 frames x 5 cameras; 6018
of them have a band sample inside some frustum.** Every stratum is cut on **ground
truth** — visible fraction by `mujoco.mj_ray` against the geometry the renderer draws,
range and bearing from true poses. Nothing is bucketed by the detector's own estimate.

**The headline is UNCONDITIONAL.** `P(<0.5 m)` below is the probability that the nearest
detection *anywhere in the frame* is within 0.5 m of the target. A target whose closest
detection is 2 m away scores a 2 m error, not a missed sample. The earlier build quoted
`within 0.5 m` **conditional on a 0.75 m match gate** — i.e. `P(err<0.5 | err<=0.75)` —
next to an unconditional 17-placement bar. That was the single most misleading number in
Part II and it is retracted.

**Overall, all in-frustum targets (n = 6018):**

| | |
|---|---|
| P(nearest detection < 0.5 m) | **22.9%** |
| nearest-detection distance p50 / p90 | 7.079 m / 15.195 m |
| P(nothing within 1.5 m) | 68.9% |
| recall (a detection inside 0.75 m) | 27.2% |
| position error given a match, p50 / p90 | 0.203 m / 0.582 m |
| within 0.5 m given a match | 84.4% |
| alliance ID correct | 97.1% |
| **track** position error p50 / p90 (what the policy reads) | **0.369 m / 1.089 m** |
| track within 0.5 m | 61.2% |
| near-miss (0.75–1.5 m of a real robot) | 11.8% of detections |
| **phantom (>1.5 m from every robot)** | **5.6% of detections, 0.14 per 5-camera frame** |

Those overall numbers are dominated by the 3595 of 6018 observations in which the target
is **fully occluded** and the 3253 beyond 8 m, where the detector reports nothing by
design. They are the right *unconditional* headline and the wrong number to design
against. The strata are where the information is.

**By ground-truth visible fraction:**

| stratum | n | P(<0.5 m) | p50 near | recall | p50 given match | alliance |
|---|---|---|---|---|---|---|
| full ≥0.95 | 463 | **79.0%** | 0.138 | 79.0% | 0.122 | 100.0% |
| partial 0.60–0.95 | 613 | 64.8% | 0.239 | 68.5% | 0.171 | 99.5% |
| partial 0.30–0.60 | 610 | 54.6% | 0.407 | 63.9% | 0.259 | 97.7% |
| partial 0.05–0.30 | 737 | 25.4% | 3.878 | 39.5% | 0.405 | 97.3% |
| occluded <0.05 | 3595 | 2.7% | 9.717 | 4.6% | 0.443 | 83.2% |

**Partially occluded only, by ground-truth range — the stratum that decides the question:**

| stratum | n | **P(<0.5 m)** | p50 near | recall | p50 given match | p50 track |
|---|---|---|---|---|---|---|
| 0–1.5 m | 243 | 53.5% | 0.467 | 88.9% | 0.417 | 0.434 |
| **1.5–3 m** | 410 | **83.7%** | **0.213** | **91.7%** | 0.190 | 0.219 |
| **3–5 m** | 228 | **81.1%** | **0.215** | **93.4%** | 0.196 | 0.246 |
| 5–8 m | 471 | 49.7% | 0.507 | 57.1% | 0.241 | 0.378 |
| >8 m | 608 | 4.1% | 9.099 | 4.4% | 0.247 | 0.784 |

**By ground-truth range, all visibilities:**

| stratum | n | P(<0.5 m) | recall | p50 given match | P(track err > 3 sigma) |
|---|---|---|---|---|---|
| 0–1.5 m | 385 | 39.2% | 65.7% | 0.418 | **20.1%** |
| 1.5–3 m | 678 | **76.1%** | 84.1% | 0.166 | 1.9% |
| 3–5 m | 560 | 61.8% | 68.4% | 0.148 | 4.3% |
| 5–8 m | 1142 | 29.2% | 34.4% | 0.238 | 5.5% |
| >8 m | 3253 | 1.0% | 1.1% | 0.263 | 2.1% |

**Continuity matters more than anything else in the table:** targets continuously seen
for the last second are within 0.5 m **70.3%** of the time (p50 0.184 m, recall 75.0%);
targets fully hidden at any point in the last second are at **17.6%**.

### 24.1 The covariance

Mahalanobis distance to the nearest real robot, **over every detection with no distance
censoring** (the earlier build conditioned on being within 1.5 m of a robot, which
discards exactly the detections that are by construction outside any ellipse):

| sample | n | p50 (chi2_2 median 1.39) | inside 68% | inside 95% | inside 99% |
|---|---|---|---|---|---|
| ALL detections | 3549 | 2.28 | 50.0% | **66.9%** | 83.1% |
| within 1.5 m only | 3351 | 1.86 | 53.0% | 70.8% | 87.8% |

`P(error > 3x the declared 1-sigma major axis) = 17.6%` over all detections. Residuals:
along-range bias **+0.131 m** (|err| p50 0.325 m, declared sigma p50 0.241 m),
cross-range bias −0.031 m (|err| p50 0.201 m, declared 0.300 m).

**Say it plainly: the detection-level covariance is calibrated near the median and
overconfident in the tail.** The error distribution is heavy-tailed — the tail is
phantoms and occluder-anchored detections, which are outside *any* finite ellipse, not a
sigma that is 1.5x too small. Adding more sigma does not fix a heavy tail; it only makes
the good detections useless. What fixes it is (a) the phantom reduction above, and (b) a
**posterior covariance floor in the tracker**, because the residual bias is systematic
and a Kalman filter shrinks `P` as `1/n` on measurements whose error is a constant.

Three mechanisms were adding certainty the measurement chain cannot deliver, all fixed:

1. **Multi-camera deflation.** Every camera's view of one robot was folded as an
   independent measurement in one cycle: `sigma_pos` 0.250 → 0.177 (k=2) → **0.112**
   (k=5), on errors dominated by ego pose, extrinsics and the band model — which are
   *common-mode* and do not average down. `RobotTracker._fuse` now collapses
   same-alliance detections within 0.60 m into one measurement, combining only the
   independent part `R - sigma_common^2 I` by inverse-variance weighting and adding the
   common part back once. Measured: 0.250 → 0.226 (k=2) → **0.211** (k=5).
   *0.60 m is a physical statement, not a heuristic: two robot centres cannot be closer
   than a bumper side (0.87–0.914 m), so anything inside 0.60 m is two views of one
   target.*
2. **Greedy many-to-one association.** Two detections 0.6 m apart both claimed one track
   and planted it at their midpoint. Association is now one-to-one (a track, once
   claimed in a cycle, is not offered again).
3. **No posterior floor.** 75 repeats of an identical detection drove `sigma_pos` to
   **0.058 m**. The posterior is now floored at `common_sigma_m = 0.25 m`, which is the
   *measured* detection-level 2-D median error. Same test: **0.200 m**, flat.

Track-level honesty after all three, which is what the policy actually reads:

| coast age | n | p50 \|err\| | p50 sigma_p | P(\|err\| > sigma_p) | P(\|v err\| > sigma_v) |
|---|---|---|---|---|---|
| fresh <0.15 s | 2447 | 0.368 | 0.250 | **58.1%** | 65.4% |
| 0.15–0.5 s | 472 | 0.550 | 0.438 | 63.3% | 60.1% |
| 0.5–1.5 s | 360 | 0.677 | 0.994 | **23.9%** | 46.4% |
| >1.5 s | 242 | 1.113 | 3.176 | **0.0%** | 40.1% |

The correct reference for `P(|err| > sigma)` on a 2-D isotropic Gaussian is **60.7%**,
not 50%. Position is calibrated at every age. Velocity is still ~5 points overconfident
on fresh tracks.

### 24.2 The bar, head-to-head, on the rig the robot actually wears

`measure_detectors.py`, unchanged protocol, same 17 placements, same as-built
**4x OV2311 mono @ 800x600**:

| | before | after |
|---|---|---|
| best-of-4-camera error to the true opponent, p50 / p90 | 1.48 m / 2.74 m | **0.32 m** / 1.22 m |
| placements with a detection within 0.5 m | **0 / 17** | **4 / 17** |
| detect cost per camera-frame p50 | 25.4 ms | **1.1 ms** |

4/17 is not a working detector and is not claimed as one. The ceiling on this rig is
geometric, not algorithmic: **only 11 of 68 (placement, camera) pairs have the opponent
inside a frustum at all**, and restricted to those the detector is within 0.5 m on 3 of 5
placements at p50 0.34 m. On 800x600 the sim's 0.066 m band is 10 px at 3 m. **The
colour-camera purchase is not an optimisation of this number; it is the precondition for
it.**

## 25. Colour: a cliff, replaced by a slope

`chroma = (C - max(other two)) / C`, normalised by the dominant channel so cloth in
shade is darker but no less red, and using the **max** of the other two — not the mean —
because that is what separates a red bumper from the field's orange BUMP. Measured on
rendered frames: bumper 0.929, BUMP crest 0.54, fuel 0.14, hub 0.13. A mean-based score
puts the BUMP at 0.69 and the gap disappears.

A single hard threshold at 0.62 gave the detector **~1.5x headroom on a quantity that
has never been measured on hardware**, and failed *totally* below it. Desaturating the
sim's bumper toward grey over 26 unoccluded placements:

| saturation scale | P(err<0.5 m) — hard gate only | P(err<0.5 m) — soft gate | no detection (soft) |
|---|---|---|---|
| 1.00 | 80.8% | 80.8% | 3.8% |
| 0.50 | 80.8% | 76.9% | 7.7% |
| 0.45 | **34.6%** | 76.9% | 7.7% |
| 0.40 | **0.0%** | 76.9% | 7.7% |
| 0.30 | 0.0% | 73.1% | 11.5% |
| 0.25 | 0.0% | **0.0%** | 100.0% |

The gate is now two-level. `chroma_soft = 0.45` decides what is **looked at**;
`chroma_min = 0.62` decides how much a fragment is **believed** — below it, confidence is
scaled continuously by how far short the fragment fell and `sigma_along` gains a term
proportional to the shortfall. Rejection is carried by the geometric gates, which is the
point: a colour threshold should not be the thing holding this up. **The cliff moves from
0.45 to 0.25 — roughly 4x headroom instead of 1.5x** — and degradation before it is
graceful (80.8 → 76.9 → 73.1%).

It costs 1.2 points of unconditional accuracy in sim (24.9% → 23.7%, §22), roughly halves
the phantom rate, and costs ~50% compute. That trade is made for hardware, where the
quantity is unmeasured, and it should be revisited once real AR0234 frames of the team's
actual bumper cloth under venue lighting exist.

Everything else that was corrupted barely moved the result at all — exposure x0.5–x2.0,
gamma 0.7/1.5, AWB ±15% per channel, Gaussian noise to 10 DN, JPEG q60 at 4:2:0, and
21 px of horizontal motion blur all keep P(err<0.5 m) between 73% and 81%. That
robustness is real and it is the robustness of a *ratio* test.

## 26. The forward wedge, and the mount recommendation

`coverage_geometry.py` asks "is this bearing inside some frustum" and answers yes almost
everywhere on the 5 x AR0234 rig. That is the wrong question: a band 4 deg inside an
image edge is clipped by the frame, loses the silhouette end that carries its centre, and
sits where distortion is largest. `forward_seam.py` reports the **margin to the nearest
image edge** instead, and then measures the detector against a fine bearing sweep.

**As built, there is a hole dead ahead.** The two front cameras inherit the OV2311
robot-code yaws (+45.0 deg and −52.904 deg). At a 98 deg HFOV that puts their *image
edges* at −4 deg and −3.9 deg — the forward direction lands exactly on the seam:

| | as built | fifth camera re-aimed forward |
|---|---|---|
| bearings in NO image | **38 of 360** | 31 of 360 |
| bearings under 8 deg from an image edge | 54 of 360 | 48 of 360 |
| worst margin within \|bearing\| ≤ 30 deg | **none (uncovered) at −13 deg** | +13.0 deg at −26 deg |

Detector sweep, unoccluded opponent, ego yaw 0, `#` = err < 0.5 m, `-` = no detection,
bearings −40..+40 deg in 2 deg steps:

```
as_built    r=1.5  ooooo##ooxx#x#-##---#######xxxx#oooooooxo  14/41
            r=2.0  ##############-------#-##################  33/41
            r=3.0  #############-#----------xo##############  28/41
            r=4.0  --###########---------------##oo###o###--  19/41
            P(err<0.5 m) over |bearing| <= 40 deg = 94/164 = 57.3%

fifth_fwd   r=1.5  ###o####################################o  39/41
            r=2.0  #########################################  41/41
            r=3.0  ################x--------xo##############  30/41
            r=4.0  --############----------xxx-##oo###o###--  20/41
            P(err<0.5 m) over |bearing| <= 40 deg = 130/164 = 79.3%
```

**Recommendation, and it is cheap.** `rear_left_out` is the **only** mount in
`AR0234_MOUNTS` marked `PROPOSED` — no such bracket exists yet. Aim it **forward** (yaw
0 deg) on a third front plate at (0.313, 0.008, 0.475), alongside the existing Plate A and
Plate C positions, instead of at 202.6 deg. That is a bracket, not a re-mount, and it
takes forward coverage from **57.3% to 79.3%** and closes the 1.5–2.0 m wedge completely
(14/41 → 39/41 and 33/41 → 41/41). It costs the rear-left coverage the PROPOSED mount was
optimised for against a 98 deg HFOV the lens does not have — an aim that
`docs/camera_hardware.md` §4 already flags as provisional.

**What re-aiming does NOT fix, and this is the honest half.** The hole at 3–4 m dead
ahead survives a forward-aimed camera. Ray-casting from that mount with the ego's own
geometry left in (`forward_seam.ego_self_occlusion`; the census and the eval both
*remove* the ego so their rays do not die in the chassis the camera sits inside) shows
the blocker at 4 m and 6 m is **`world` — field geometry, not the ego and not the aim**:

```
    range   -20   -16   -12    -8    -4    +0    +4    +8   +12   +16   +20
      1.5   ok    ok    ok    ok    ok    ok    ok    ok    ok    ok    ok
      2.0   ok    ok    ok    ok    ok    ok    ok    ok    ok    ok    ok
      3.0   ok    ok    ok    ok    ok    ok    ok    ok    ok    ok    ok
      4.0world world world world world    ok world world world world world
      6.0   ok    ok    ok world world world world world    ok    ok    ok
```

That is occlusion case (c), it is a **mount-height** question, and
`scripts/perception/mount_height_study.py` is the tool for it. The ceiling is hard and
the FIELD sets it: the TRENCH clear opening is `ceiling_z = 0.5652 m`, and the stowed
intake occupies the front above ~0.5 m, so `FRONT_MOUNT_Z_MAX = 0.4937`. **A front
camera cannot usefully go higher than it already is.** "Hardware is not a constraint"
does not lift this one.

The bearing stratum in `robot_detect_eval.py` now carries the same signal from the match
scenario: at |bearing| < 20 deg the conditional position error is **0.44–0.54 m** against
**0.17–0.22 m** everywhere else, and this is what produces the ~0.5 s detection dropouts
on a straight-line pass (`/tmp/adv/dynamics.py` case A, twice in a 4 s run).

## 27. Compute

Per 1920x1200 camera-frame, quoted **conditioned on scene density**, because a median
over all frames is a median over frames in which nothing is visible and the frames the
policy needs are the crowded ones:

| scene | per-camera p50 | p90 | max | x5 per frame p50 |
|---|---|---|---|---|
| empty field | 4.36 ms | 5.19 | 8.53 | 21.8 ms |
| 1 opponent at 4 m | 3.69 | 9.39 | 10.05 | 18.4 ms |
| 3 opponents at 1.5–3 m | 3.89 | 9.86 | 10.81 | 19.4 ms |
| **5 robots inside 2.5 m (scrum)** | **7.33** | 10.79 | 11.05 | **36.7 ms** |
| parked facing a tape line | 3.00 | 3.33 | 4.04 | 15.0 ms |

At 15 Hz the scrum is **0.55 core on an M3 Max** for robot detection alone. At the
estimated 3–5x Pi 5 derating that is **1.6–2.7 cores split across three Pis** — feasible
on the 2/2/1 camera split, tight, and **still unmeasured on real hardware**.

Getting there needed three things. `(C - max(others))/C > t` is exactly
`max(others) < (1-t) C` — two integer compares on the uint8 frame. Only columns
containing alliance chroma reach the run extractor. And `np.nanpercentile`, called three
times per fragment per elevation hypothesis on a 1000-column array, was 40% of the
detector — one `np.sort` and four index lookups replaced it. `_group_fragments` is now
bounded (`max_runs = 20000`, `max_open_frags = 256`), far above anything a legal field can
produce, so a pathological frame cannot become an unbounded Python loop.

## 28. Failure modes, ranked

1. **Inside 1.5 m: P(<0.5 m) = 39.2%, p50 given a match 0.418 m, P(track err > 3 sigma)
   = 20.1%.** From a level 0.4747 m plate the near half of the band falls below the
   frame. §4.1's claim that multi-camera fusion covers this **is not supported**. The
   untested fix is nose-down pitch on the front pair; all numbers here are at pitch 0
   because the CAD says the plates are vertical.
2. **The forward seam** (§26) — 38 of 360 bearings in no image at all, costing ~22 points
   of forward accuracy. Fixable by re-aiming the one PROPOSED mount.
3. **Phantoms: 5.6% of detections, 0.14 per 5-camera frame.** Down 2.8x, not gone. They
   are alliance-coloured field furniture surviving the geometric gates.
4. **Beyond 8 m: recall 1.1%.** By design (`max_range = 8.0`); past it the band is under
   12 px and 68% of pairs are blind anyway.
5. **Two same-alliance robots at the same bearing.** Merging is now blocked when the
   combined silhouette exceeds one footprint diagonal, so the pair is no longer collapsed
   into a fabricated midpoint. Measured cleanly (fresh scene, two red robots at 3 m,
   0.95–1.8 m apart): **3 detections resolving to 2 tracks**, errors 0.22 m and 0.75 m.
   *The critic's 13-detection "ghost swarm" for this case is an artefact of its own
   harness — `battery3.py` leaves robots elevated at BUMP height from its previous case,
   and `Stage.set` preserves z. Re-run with a fresh Stage it does not reproduce.*
6. **Targets on a BUMP.** Now correct in direction: supplying the field map takes the
   best error from **1.06 m to 0.26 m** where it previously made things *worse*. The cost
   is hypothesis duplication (9 detections vs 3 for one target), because from one band
   edge the carpet and crest solutions are genuinely both self-consistent and the bias is
   one-sided, so no symmetric sigma covers it. Two hypotheses at half confidence is the
   honest output; a single averaged one is not.
7. **Velocity p50 1.595 m/s** against robots reaching 4.4 m/s. §29.

## 29. Velocity, and why the filter is not the lever

The detector produces no velocity. It comes from the tracker's CV model, and the tracker
sweep re-runs the *recorded detection stream* through `accel_sigma` in {1.5, 2.5, 4, 6}
x two gates: **flat at 1.278–1.432 m/s**. §8's negative results survive real detections —
rate is not the lever and neither is the motion model. Only `sigma_p` moves the number.
§8 predicted 0.31–0.40 m/s assuming `sigma_p` = 0.03–0.09 m; the measured detection-level
`sigma_p` is 0.21 m, so **the honest promise is ~1.3 m/s** and reaching 0.4 m/s needs
`sigma_p` ~ 0.08 m — a 2.6x improvement in detection accuracy, not a better filter.

The 0.63 m/s in the belief layer's records is **not comparable**: it was measured with
`belief/sensor.py`'s *synthetic* detections, never with a detector reading imagery.

## 30. Sim-validated vs needing real hardware

**Validated in sim, and I believe these transfer as *shapes* not as *values*:** the
ranging geometry (round-tripped against forward projection in
`tests/test_robot_detect_geometry.py`), the `1/sqrt(n_cols)` partial-occlusion law, the
`1/drop` mount-height law, the shape and depth-extent gates, the tracker's reachability
clipping and posterior floor, the compute profile's *shape* (not its absolute values).

**Needs real hardware before any of it is trusted:**

- **Chroma, all of it.** The bumper's redness (0.929), the BUMP's (0.54), the tape's
  (0.81/0.65) and both gate thresholds are properties of sim *materials*, not of a Bayer
  sensor under venue lighting with AWB. The red-vs-orange separation is a genuine hue
  confusion at low saturation on real hardware. **Measure the team's actual bumper cloth
  through an AR0234 before fixing any threshold.**
- **Both covariance floors.** `sigma_centre_m = 0.16`, `sigma_depth_m = 0.10` and
  `common_sigma_m = 0.25` are declared as **fitted to the sim asset** and must be
  re-fitted.
- **Pi 5 throughput.** The 3–5x derating is an estimate.
- **Mount pitch.** Every number is at pitch 0.
- **The `RULE_BAND` path end to end.** Exercised only by synthetic frames.
- **No real AR0234 frames exist.** None. The whole hardware claim rests on a datasheet.

### 30.1 The blocking sim defect (unchanged, and it is larger than §9.1 said)

`sim_band_calibration.py` ray-casts each chroma boundary pixel back to its 3-D hit, over
18 placements x 15 columns. The **top** boundary is a real height, 0.0828 ± 0.0015 m. The
**bottom** boundary is **not a height at all** — 0.0168 ± 0.0150 m, wherever the robot's
own climber and chassis meshes stop covering its bumper. The rendered band is **0.066 m
tall against the rule's 0.0826**, and the coloured region's nearest visible pixel sits
**~0.25 m behind the footprint's nearest vertex** (`SIM_BAND.silhouette_inset`;
`RULE_BAND` is 0). So the §9.1 mesh-height shift is **necessary and not sufficient** —
the superstructure must also clear `z < 0.14605`. **Every end-to-end number in Part III
is measured against a defective target.**

## 31. Critique: applied, and rejected

| # | severity | defect | disposition |
|---|---|---|---|
| 1 | fatal | headline accuracy conditional on a 0.75 m match gate | **applied.** `Rec.near_err` is ungated; every table leads with unconditional `P(<0.5 m)` and reports recall/conditional as decomposition. |
| 2 | fatal | tape-line phantoms the tracker converges on | **applied.** Shape gate universalised, depth-extent gate added, field bounds + `reject_static` inside `detect_robots`. 64 → 7 (30 with the soft gate, 40% spawnable). Empty-field track count 3 → **0**. |
| 3 | fatal | covariance deflated by multi-camera folding, greedy association, no floor | **applied.** Per-cycle fusion with a common-mode block, one-to-one association, posterior floor at 0.25 m. Track `P(\|e\|>sigma_p)` 58.1% vs 60.7% nominal. |
| 4 | major | two same-alliance robots → ghost swarm | **partly applied, partly rejected.** Merge width guard added. The 13-detection reproduction is **rejected**: `battery3.py` case 4c inherits elevated robot z from its own case 3c. Clean: 3 detections, 2 tracks. |
| 5 | major | ~16 deg forward blind wedge, invisible to every table | **applied.** Bearing stratum added; `forward_seam.py` written; wedge decomposed into an aim seam (fixable, 57.3% → 79.3%) and field geometry (not fixable by aim). |
| 6 | major | BUMP elevation channel never fires; the map makes it worse | **applied.** Elevation is now a fixed point of the field map, not a span vote. Best error with the map 1.06 m → **0.26 m**; genuine ambiguity emits two hypotheses. |
| 7 | major | chroma is a cliff with 1.5x headroom | **applied.** Two-level gate; cliff at 0.45 → **0.25**; chroma scores continuously into confidence and sigma. |
| 8 | major | compute quoted at a median dominated by empty frames | **applied.** Reported by scene density; `_group_fragments` bounded. Scrum p50 36.7 ms / 5-camera frame. |
| 9 | major | occluder-clipped fragments are confidently wrong | **applied.** `_flag_occluded` inflates on a *nearer adjacent band*, not on visible width. |
| 10 | minor | off-field detections; `reject_static` never called | **applied.** Both inside `detect_robots`; bound is a 0.30 m **inset**, not an outset. 9.4% → 0%. |
| 11 | minor | `field_static_boxes()` relative path | **applied.** Package-anchored; `tests/test_robot_detect.py` covers a foreign cwd. |

**The one thing the fixes cost:** unconditional `P(err<0.5 m)` on the critic's own
unmodified scorer went **31.7% → 28.0%**, while phantoms went **8.7% → 3.1%** and
well-centred detections went 59.7% → 63.5% of output. The old detector produced 18% more
detections and got 3.7 more points of coverage for them. That is not a trade worth taking
back: the extra coverage was bought with 0.24 confident phantoms per frame, and §22
demonstrates those converge into stationary "opponents" the policy cannot distinguish
from real ones.

## 32. Belief integration — SPECIFIED, NOT APPLIED

`pwrdrive/belief/**` is outside this task's ownership. Nothing below is applied. Each
item states the file, the change, and the measurement that forces it.

### 32.1 How detections enter — `robot_detect.py` (this module, already built)

`robot_detections_to_batch(dets, t_capture, camera)` packs into `DetectionBatch` with the
covariance **as computed and no inflation factor**: the detector's covariance already
expresses partial occlusion in the axis it damages (§21.3), and multiplying it would be
adding noise to a measured number. Two fields must additionally be filled:

```python
# pwrdrive/perception/robot_detect.py  (mine; specified here so 32.2 reads coherently)
     return DetectionBatch(
         t_capture=t_capture,
         camera=camera,
         pos=np.stack([d.field_xy for d in dets]),
         cov=np.stack([d.cov for d in dets]),
         kind=np.full(len(dets), int(TargetKind.ROBOT), dtype=np.int8),
+        # Alliance is a SET observation, not a roster index: it narrows 6 candidates to
+        # 3. -1 means "unread" to the existing single-index path; the set likelihood
+        # rides ident_alliance instead (32.2). Measured alliance accuracy is 97.1%
+        # overall, 99.5-100% when the target is more than 30% visible, and 83.2% when it
+        # is fully occluded (i.e. when the "detection" is something else).
+        ident=np.full(len(dets), -1, dtype=np.int16),
+        ident_conf=np.zeros(len(dets)),
+        ident_alliance=np.array([d.alliance == "red" for d in dets], dtype=np.int8),
+        ident_alliance_conf=np.full(len(dets), 0.97),
     )
```

### 32.2 Alliance identity aids association — `belief/types.py`, `belief/tracker.py`

```python
# pwrdrive/belief/types.py, class DetectionBatch
     ident: np.ndarray | None = None       # (M,) int16 roster index, -1 unread
     ident_conf: np.ndarray | None = None  # (M,) 0..1
+    # Alliance is the identity channel that is ALWAYS available from a bumper band, and
+    # it is a set observation: 1 = red, 0 = blue, -1 = unknown. It cannot use `ident`,
+    # which carries a single roster index.
+    ident_alliance: np.ndarray | None = None       # (M,) int8
+    ident_alliance_conf: np.ndarray | None = None  # (M,) 0..1
```

```python
# pwrdrive/belief/tracker.py, MultiTargetTracker
+    _ALLIANCE_OF = np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)  # roster -> alliance
+
+    def _ident_update_alliance(self, slot: int, red: int, c: float) -> None:
+        """Bayes on a SET observation: alliance splits the roster 3/3.
+
+        _ident_update assumes one candidate carries `c` and the other five share
+        `(1-c)/5`. Alliance carries `c` spread over THREE and `(1-c)` over the other
+        three, which is a different likelihood and cannot be expressed by the existing
+        call.
+        """
+        if red < 0:
+            return
+        c = float(np.clip(c, 0.0, 0.999))
+        same = self._ALLIANCE_OF == red
+        like = np.where(same, c / same.sum(), (1.0 - c) / (~same).sum())
+        post = self.identity[slot] * like
+        s = post.sum()
+        if s > 0:
+            self.identity[slot] = post / s
```

and in `_associate`, gate on alliance before the Mahalanobis test, exactly as
`compat` already gates on kind:

```python
         compat = batch.kind[:, None] == self.kind[alive_idx][None, :]  # (M, A)
+        # A red detection may not claim a track the identity posterior says is blue.
+        # This is the cheapest association help available and it is free: it comes off
+        # the same pixels as the range. It is a SOFT gate (0.80) because alliance ID is
+        # 97.1% correct overall but only 83.2% on fully-occluded observations, and a
+        # hard gate would turn a colour error into a permanent track split.
+        if batch.ident_alliance is not None:
+            p_red_track = self.identity[alive_idx][:, self._ALLIANCE_OF == 1].sum(1)
+            det_red = batch.ident_alliance[:, None].astype(bool)
+            p_agree = np.where(det_red, p_red_track[None, :], 1.0 - p_red_track[None, :])
+            compat &= (p_agree > 0.20)
```

Also call it from both `_apply_identity` (matched) and `_spawn` (first sighting), the
same two places `_ident_update` is called today.

**Why this is worth doing.** Alliance is 97.1% correct and free. `identity_swap_radius`
is 1.2 m and `identity_swap_gain` 0.35/s: without an alliance gate, two robots of
*different* alliances passing within 1.2 m bleed identity into each other at exactly the
rate the config intends for genuinely confusable ones. They are not confusable, and the
detector says so on every frame.

### 32.3 The covariance must not deflate — `belief/config.py`, `belief/tracker.py`

This is the fix that matters most and it is the one the belief layer does not have.
`MultiTargetTracker.update` is called **once per camera**, so five cameras seeing one
robot in one cycle produce five independent Kalman updates of the same common-mode error
— the exact mechanism measured at `sigma_pos` 0.250 → 0.112 in §24.1.

```python
# pwrdrive/belief/config.py, class TrackerConfig
+    # The part of a robot detection's error common to every camera in a cycle: ego pose,
+    # extrinsics, the band model. It does not average down with camera count and it does
+    # not average down over time. MEASURED, not chosen: it is the detection-level 2-D
+    # median error in docs/robot_detection.md §24.1, and it is FITTED TO THE SIM ASSET.
+    robot_common_sigma: float = 0.25   # m
+    robot_fuse_radius: float = 0.60    # m; below one bumper side, so two views not two robots
```

```python
# pwrdrive/belief/tracker.py, at the end of _apply_hits
+        # POSTERIOR FLOOR. A Kalman filter shrinks P as 1/n on repeated measurements.
+        # The robot detector's error is not white — the along-range residual carries a
+        # persistent +0.131 m bias (§24.1) — so without this floor a static false
+        # positive becomes a confident opponent (measured: three stationary "robots" at
+        # sigma_pos 0.067-0.079 m after 5 s on an EMPTY field) and a real track claims a
+        # precision the measurement chain cannot deliver.
+        is_robot = self.kind[trk] == TargetKind.ROBOT
+        if is_robot.any():
+            idx = trk[is_robot]
+            c2 = self._c.robot_common_sigma**2
+            w, v = np.linalg.eigh(self.P[idx][:, :2, :2])
+            self.P[idx, :2, :2] = np.einsum(
+                "nij,nj,nkj->nik", v, np.maximum(w, c2), v)
```

and, before `update` is called per camera, fuse the cycle's robot detections:

```python
# pwrdrive/belief/pipeline.py — where per-camera batches are submitted
+# Fuse the SAME CYCLE's robot detections across cameras into one measurement per target
+# before any of them reaches the tracker. robot_detect.RobotTracker._fuse is the
+# reference implementation: combine only the independent part (R - sigma_common^2 I) by
+# inverse-variance weighting and add the common part back ONCE. Submitting five
+# per-camera batches instead deflates sigma_pos from 0.250 to 0.112 on errors that are
+# common-mode, which is not a smaller error, only a smaller number.
```

`gate_mahalanobis = 3.5` (d2 < 12.25) is wider than the detector's own 9.21 and should
stay wider — it is the belief layer's job to be forgiving where the detector is not.
`ambiguity_radius = 0.35` is **below** `robot_common_sigma`; leave it, but understand
that for robots it will now flag ambiguity on essentially every close pass, which is
correct.

### 32.4 Velocity: the tracker wins, always

The detector emits **no velocity**, and this is deliberate. The two candidate sources
disagree and the disagreement is not close:

- **Frame differencing detections** would inherit the detection error directly:
  `sigma_v ~ sqrt(2) sigma_p / dt` = `sqrt(2) x 0.21 / 0.067` = **4.4 m/s** at 15 Hz,
  which is the robot's entire speed envelope. Useless.
- **The tracker's CV model** gives a measured p50 of **1.595 m/s**, and the sweep over
  `accel_sigma` in {1.5, 2.5, 4, 6} x two gate widths is flat at 1.278–1.432 m/s.

So the tracker's motion model wins, unconditionally, and there is nothing for the
detector to override. The reason it wins is that it *integrates*, and integration is
exactly what a `sigma_p = 0.21 m` measurement stream needs. **`robot_accel_sigma = 4.0`
is already correct and should not be tuned** — §29 shows tuning it moves the answer by
under 12%. The lever is `sigma_p`, i.e. the detector.

One consequence for the encoder: **do not present velocity to the policy at the same
confidence as position.** Track velocity exceeds its own declared `sigma_v` 65.4% of the
time on fresh tracks against a 60.7% nominal, while position is calibrated. Velocity is
the weaker channel and the observation encoding should say so.

### 32.5 Coasting through a full-occlusion episode

The census measures blind episodes within 6 m: **p50 0.53 s, p90 2.9 s, p99 6.24 s**, and
91.7% of frames partial when pinned. `max_coast_robot_s = 3.0` therefore kills a robot
that the census says will reappear **10% of the time** — and it kills it during a pin,
which is when knowing where the opponent is matters most.

```python
# pwrdrive/belief/config.py, class TrackerConfig
-    max_coast_robot_s: float = 3.0
+    # The census p99 blind episode within 6 m is 6.24 s (p50 0.53, p90 2.9). At 3.0 s a
+    # track is killed during ~10% of ordinary occlusion episodes and re-spawns as a new
+    # identity when the robot reappears, which is worse for the policy than a wide track.
+    # 8.0 s is safe because the covariance is CLIPPED to the reachable set below: a track
+    # this old reports "somewhere in this half of the field", which is honest and which
+    # the policy can act on. Kill on CONFIDENCE, not on age.
+    max_coast_robot_s: float = 8.0
```

The kill rule is three conditions, in this order, and only the first is a timer:

1. **Age > `max_coast_robot_s` (8.0 s).** A hard backstop, not the normal path.
2. **The reachable set covers the whole field.** Once `sigma_pos` is clipped to the field
   dimension the track carries no information; delete it. This fires at roughly 3.5 s at
   `vmax = 4.4 m/s` from a standstill and sooner from speed.
3. **Negative information has accumulated past the occlusion prior.** A track that has
   been *inside a serviced frustum with clean free space along its bearing* for several
   consecutive frames and produced nothing is evidence of absence; a track nobody looked
   at is not. This is `_apply_negative_information` and it needs the free-space channel
   (§32.6) to be usable for robots. **Until §32.6 lands, rule 3 must not fire on robots**
   — `unobstructed_bearings` proves only that a band was not *observed*, and a fully
   occluded robot produces exactly the same profile.

The covariance clipping that makes an 8 s coast safe is `robot_detect.RobotTracker._clip`,
already specified in §9.3 and now measured: at 2 s of coast `sigma_pos` is 4.46 m against
a reachable set of 8.8 m; unclipped CV would report 6.8 m/s of speed at 1.7 s on a robot
whose vmax is 4.4. Coast honesty end to end (§24): `P(|err| > sigma_p)` is 23.9% at
0.5–1.5 s and **0.0%** past 1.5 s.

**What the policy must be told, and cannot be told today.** `BeliefSnapshot.conf`
multiplies existence probability by localisation quality, so "probably not there" and
"definitely there, position unknown" arrive as the same number. Those require opposite
behaviour. §9.4 specifies the `encode.py` split; it is a prerequisite for a policy that
behaves sanely on an 8 s coast, and it is not optional if `max_coast_robot_s` is raised.

### 32.6 The free-space channel — `FrustumReport.p_detect_fn` (NOT wired)

`unobstructed_bearings(dets, calib)` returns, per bearing bin, the range inside which no
alliance band was seen. Wiring it means composing it with the occlusion prior:

```
p_detect(x) = p_detect_geometric(range, bearing) * P(not occluded | scene)
```

where the second factor is the census's own measured occlusion rate at that range
(45.1% partial globally, 25.9% full within 6 m), **not** 1.0. Reading the profile as a
hard carve would delete exactly the tracks the coast exists to preserve. This is
specified and deliberately not applied.

## 33. The most important thing still unresolved

**It is not the detector. It is that 60% of the observations in the evaluation are of a
target nobody can see, and the system has no honest way to tell the policy so.**

Of 6018 in-frustum (frame, target) pairs, **3595 are fully occluded** and 3253 are beyond
8 m. Continuity is worth more than any algorithmic change measured here: a target
continuously seen for the last second is within 0.5 m **70.3%** of the time; the same
target hidden at any point in the last second is at **17.6%**. Everything in Part III —
gates, covariance, fusion, the seam — moves numbers by single-digit points inside the
seen stratum. The gap between 70.3% and 17.6% dwarfs all of it, and it is not a detection
problem.

What that requires is an **observation encoding that can express "I do not currently
know"**, and today there is none. `BeliefSnapshot.conf` multiplies existence probability
by localisation quality, so **"probably not there" and "definitely there, position
unknown" arrive at the policy as the same number** — and they demand opposite behaviour.
A tracker that coasts honestly for 8 s (§32.5) with covariance clipped to the reachable
set produces exactly the second kind of state, constantly, and hands it to a policy that
cannot read it. Raising `max_coast_robot_s` without the `encode.py` split (§9.4) makes
things *worse*, not better: it replaces a track that vanishes with a track that lies
quietly.

That is one file, it is specified, it is outside this task's ownership, and it is the
prerequisite for the whole channel being usable. Everything else on the list — the
forward re-aim (§26), the sim band fix (§30.1), a hardware chroma measurement (§25) — is
downstream of it.

**Second, and cheaper: nothing here has ever seen a real AR0234 frame.** Not one. Both
covariance floors, both chroma thresholds and the entire red-versus-orange separation are
properties of sim *materials*. The single highest-value hour available is photographing
the team's actual bumper cloth through an AR0234 under venue lighting and measuring its
redness. Until that exists, every number in Part III is a statement about MuJoCo.
