# Camera hardware truth, and what it changes

What the team's cameras actually are, what the simulator now models, and which prior
conclusions do not survive the correction.

Everything below is reproducible:

```
uv run python scripts/perception/camera_hw_coverage.py     # coverage + wedge + height sweep
uv run python scripts/perception/mount_height_study.py     # field-occlusion vs mount height
uv run python scripts/perception/shutter_and_motion.py     # shutter / smear / sync
PWRDRIVE_CAMERA_RIG=ar0234_5cam uv run python scripts/perception/coverage_geometry.py
uv run pytest tests/test_cameras_hw.py
```

---

## 1. Headline

1. **The AR0234's stock lens is NARROWER than the OV2311 rig the team already has** —
   77.9° H against 82.6° H. The upgrade buys colour, 2.6× angular resolution and a
   bigger sensor. It does **not** buy field of view. It costs field of view.
2. **The 98° figure the purchase case rested on is the DIAGONAL, not the horizontal.**
   `docs/perception_readiness.md:822,1010,1282,1363` and `belief/sensor.py:88` all read
   98° as horizontal. The module the team owns quotes 98°(D) × 85°(H) × 69°(V),
   and its EFL implies 78° H. The 96.9%-coverage / 0°-wedge purchase case is built on a
   lens nobody owns.
3. **`B0610` is not the part number.** The USB-3 colour AR0234 module is **B0495**
   (back cover) / **B0495C** (enclosure).
4. **The OV2311 was already a global shutter sensor.** The upgrade removes exactly
   0.00° of rolling-shutter skew, because there was none. §7.
5. **The BUMP is a minor occluder** — 1.7–3.1% of placements. The field's real
   occluders are the HUB (≈15%, 1.53 m tall, no mount height helps) and the TRENCH.
   §6.
6. **Mount height is capped by the field, not the budget.** The trench clear opening is
   at z = 0.5652 m; a camera above it cannot be driven under the trench, and a camera
   between 0.5652 m and the trench structure top (1.0224 m) is *worse* than one below
   it, because it loses the trench as a window. §6.4.

---

## 2. What was confirmed, and from where

Corroborated across the Arducam spec table (mirrored by mybotshop.de, robotshop.com,
antratek.com, amazon.com — arducam.com itself blocks automated fetch) and the
onsemi/Luxonis sensor pages:

| item | AR0234 module (B0495 / B0495C) | source |
|---|---|---|
| sensor | onsemi AR0234, **colour**, **global shutter** | vendor + Luxonis sensor page |
| optical format | 1/2.6" | vendor + Luxonis |
| active array | 1920 (H) × 1200 (V) | vendor + Luxonis |
| pixel pitch | 3.0 µm × 3.0 µm | vendor + Luxonis |
| ⇒ active area | **5.76 × 3.60 mm**, 6.792 mm diagonal | derived from the two above |
| lens | M12 mount, **EFL 3.56 mm**, F2.5, fixed focus 2 m–∞ | vendor spec table |
| vendor FOV | 98°(D) × 85°(H) × 69°(V) | vendor spec table |
| frame rate | 1920×1200 @ 50 fps; 960×600 @ 80 fps (USB 3) | vendor spec table |
| output | YUY2 (uncompressed) | vendor spec table |
| interface | USB 3.2 Gen 1, Type-C, UVC, no driver | vendor spec table |
| board | 34 × 34 mm | vendor spec table |
| price | ~$140 (B0495C ~€155 ex-VAT in EU) | arducam.com / antratek |

And for the outgoing rig, from the **Arducam B0322 datasheet** (uctronics PDF, v1.0
2021-01-06) — this is a primary document, not a listing:

| item | OV2311 module (B0322) |
|---|---|
| sensor | **Monochrome global shutter** OV2311, 1/2.9" |
| resolution | 1600 H × 1200 V, 3.0 µm pixels |
| lens | M12, **EFL 2.8 mm**, **distortion < 1%**, FOV 75°(H) |
| IR | **no IR filter**, sensitive to IR |
| rate | MJPG up to 50 fps @1600×1200; **YUY2 only 5 fps** @1600×1200 |

**Assumed, not confirmed:** that the five AR0234 modules are physically on the robot.
Nothing in `docs/ground_truth/robot_code.md`, the CAD, or the config has been updated —
robot_code.md §3 still describes four OV2311s at 800×600. This document treats the
*sensor swap* as reported-but-unverified and the *mounts* as unchanged. See §5.

**Could not verify:**
- Whether the B0495 exposes MJPG as well as YUY2. The spec table lists YUY2 only and an
  Arducam forum reply says "raw, uncompressed YUYV"; a third-party listing for a
  different AR0234 USB3 board claims MJPG. This matters — see §8.
- The lens's true distortion profile. Decisive; see §3.
- Whether the team bought the B0495 or B0495C. The enclosure version will not fit the
  existing plates without new brackets; the bare board (34×34 mm) fits inside the
  B0322's 38×38 mm footprint.

---

## 3. Intrinsics: derived from optics, not from the vendor's FOV numbers

### 3.1 Why the vendor FOV is not usable

The quoted triple **98°(D) × 85°(H) × 69°(V)** cannot be produced by any radially
symmetric lens on a 16:10 sensor. Fitting the horizontal (42.5° at r = 960 px) and the
vertical (34.5° at r = 600 px) simultaneously requires k1 = −1.10, k2 = +1.14 — a
non-monotone mapping that folds the image. The same page's own marketing copy says
"95° diagonal" while the table says 98°(D). Arducam's numbers here are approximate.

### 3.2 The method, validated on the one rig that has a measurement

`EFL ÷ pixel pitch` gives the paraxial focal length in pixels. Checked against the
team's **measured** OV2311 calibration (`perception/calibration.py:189`):

| | derived from datasheet | measured by the team | vendor's own FOV claim |
|---|---|---|---|
| fx @ 800×600 | 466.7 px | 455.3 px (**2.5% off**) | — |
| HFOV | 81.2° | **82.6°** | 75° (**7.6° off**) |

The optical derivation predicts the measurement to 2.5%; the vendor's FOV figure is
wrong by 7.6°. So intrinsics are derived from EFL and pixel pitch, and the vendor angles
are carried only as a bracket. `tests/test_cameras_hw.py` pins this.

### 3.3 The two AR0234 models now in the repo

`perception.calibration.ar0234_calib(model=...)`, both at f = 3.56 mm / 3.0 µm =
**1186.67 px** at 1920×1200:

| model | k1 | HFOV | VFOV | DFOV | reading |
|---|---|---|---|---|---|
| `"efl"` (default) | 0 | **77.94°** | **53.64°** | 87.30° | rectilinear — consistent with the module's own "low-distortion lens" claim |
| `"vendor"` | −0.1395 | 85.00° | 55.48° | 99.81° | barrel fitted to the quoted H; then predicts 99.8° D against a quoted 98° ✓ but 55.5° V against a quoted 69° ✗ |

Note that the vendor model *does* reconcile H and D. Only V is irreconcilable. So the
truth is very likely between 78° and 85° H — but it is not knowable from paper.

> **Action, ~20 minutes, blocks every downstream number:** print a checkerboard, run
> `cv2.calibrateCamera` on one physical B0495, and replace `derived_calib` with the
> measured K and 5-vector. Everything in §4–§6 shifts with the answer.

### 3.4 Distortion sign flips, and the renderer must change

The OV2311s have **positive** k1 (+0.050 … +0.053), so `frame_export.Distorter` pushes
content outward and the rendered pinhole rectangle covers the distorted image. Under the
`"vendor"` AR0234 model k1 is **negative** (barrel): a distorted pixel at the corner
samples the pinhole image at normalized radius 1.187 while the rendered half-diagonal is
only 0.954. **`frame_export.py` must render ~24% overscan and crop after distorting**,
or the corners of every AR0234 frame will be black. Not applied here —
`pwrdrive/perception/frame_export.py` is outside this task's ownership. Under the
default `"efl"` model (k = 0) there is nothing to do.

---

## 4. Coverage: the re-derivation

`scripts/perception/camera_hw_coverage.py`, half-angles taken through the full lens
model (asymmetric principal point + Brown-Conrady), mounts carpet-relative as
`core.model` builds them.

### 4.1 Baseline reconciliation

The cited 48.3 / 63.4 / 73.0 / 80.5 / 84.7% comes from
`scripts/belief_diag/azimuth_coverage.py`, which places cameras 0.15 m below the mount
table (`EGO_Z - BODY_HZ`, line 21-22) **and** uses symmetric ±hfov/2 from
`belief.default_mounts`. Reproducing that convention here gives 46.1 / 63.3 / 72.9 /
80.5 / 84.7 — identical from 1.0 m out; the 0.75 m cell differs (46.1 vs 48.3) purely
because the real principal point is off-centre and this script honours that. On the
corrected carpet-relative height the same four cameras give **53.5** / 63.3 / 72.9 /
80.5 / 84.7.

### 4.2 Azimuth coverage, opponent robot at z = 0.35 m

| layout | ring | 0.75 m | 1.0 m | 1.5 m | 2.5 m | 4.0 m | forward wedge @1.5 m |
|---|---|---|---|---|---|---|---|
| OV2311 4-cam (published convention) | 4 × 82.6° | 46.1 | 63.3 | 72.9 | 80.5 | 84.7 | 37.9° [−22.1, +15.7] |
| **OV2311 4-cam, as-built (today)** | 4 × 82.6° | **53.5** | **63.3** | **72.9** | **80.5** | **84.7** | 37.9° |
| AR0234 on the 4 built plates | 4 × 77.9° | 50.1 | 59.5 | **68.7** | 75.9 | 79.9 | **42.9°** [−24.7, +18.2] |
| **AR0234 5-cam (4 built + 1 new)** | 5 × 77.9° | **65.4** | **72.2** | **78.2** | **82.9** | **85.6** | **42.9°** |
| AR0234 5-cam, vendor-FOV bracket | 5 × 85.0° | 69.8 | 76.5 | 83.0 | 88.2 | 91.0 | 36.6° |
| *AR0234 5-cam, 98° lens (what was assumed)* | 5 × 98.0° | 76.9 | 84.6 | 92.0 | 95.9 | 97.5 | 24.7° |
| *AR0234 5-cam, 120° lens* | 5 × 120° | 88.4 | 95.2 | 98.9 | 100.0 | 100.0 | **0.0°** |

Same layouts against fuel at z = 0.075 m:

| layout | 0.75 m | 1.0 m | 1.5 m | 2.5 m | 4.0 m |
|---|---|---|---|---|---|
| OV2311 4-cam, as-built | 25.5 | 42.0 | 72.9 | 80.5 | 84.7 |
| AR0234 on the 4 built plates | 17.0 | 31.2 | 68.7 | 75.9 | 79.9 |
| AR0234 5-cam | 19.9 | 42.8 | 78.2 | 82.9 | 85.6 |
| AR0234 5-cam, vendor bracket | 25.5 | 47.9 | 83.0 | 88.2 | 91.0 |
| *98° lens* | 42.4 | 84.6 | 92.0 | 95.9 | 97.5 |
| *120° lens* | 88.4 | 95.2 | 98.9 | 100.0 | 100.0 |

### 4.3 The dead-ahead blind wedge

The wedge is **azimuthal**: the two front plates point outward at +45° and −52.9° and
their inner image edges do not meet. Under every buildable AR0234 layout, a target dead
ahead is invisible at **every range out to 8 m**, for both fuel and robot height:

| layout | first dead-ahead sighting |
|---|---|
| OV2311 4-cam (today) | never < 8 m |
| AR0234 4-cam, built plates | never < 8 m |
| AR0234 5-cam | never < 8 m |
| AR0234 5-cam, vendor bracket | never < 8 m |
| *98° lens* | 4.735 m |
| *120° lens* | 1.295 m |

The narrower lens makes the wedge **wider**: 37.9° → 42.9° at 1.5 m, bounds moving from
[−22.1°, +15.7°] to [−24.7°, +18.2°]. The fifth camera does not touch it (it aims
rearward). Only a wider lens or a re-aimed front pair closes it, and re-aiming the front
pair inward trades the flanks for the centre.

**Hypothetical forward camera, off by default.** `robot_sight.forward_camera = true` gives
the simulated robot a fifth camera that looks straight ahead. **No such camera or plate
exists, and whether the robot can get one is undecided.** Assumed
(`render/cameras.py:FORWARD_MOUNT`): x = +0.30 m, y = 0, z = 0.49 m, yaw 0°, level, with the
sensor and lens of front_left. That height is no more than Plate C's, so it is under the
stowed intake; that a bracket fits there has not been checked in the CAD. It feeds the robot
tracks of the 2D simulator, of MuJoCo and of `/dash/robots`, and the strategist's fuel map,
through the same detection, noise, delay and occlusion code as the built cameras. It adds no
AprilTag sightings to the pose estimate and no rendered feed.
`scripts/strategist_v4_test.py --forward-camera` plays matches with it.

Strategist v4.0 with it and without it, 2400 paired seeds (930000 to 932399) in the 2D
simulator, per match:

| | without | with | difference (95% interval) |
|---|---|---|---|
| penalties (47 and 38 in all) | 0.020 | 0.016 | -0.004 (-0.012 to +0.004) |
| hits of 1.2 m/s or more on its intake | 0.887 | 0.718 | -0.168 (-0.221 to -0.118) |
| contacts with a partner, closing at 2 m/s or more | 0.187 | 0.134 | -0.053 (-0.076 to -0.030) |
| hits of 1 m/s or more on walls and structures | 0.495 | 0.553 | +0.058 (+0.017 to +0.099) |
| lead, points | 60.2 | 64.9 | +4.7 (+3.4 to +5.9) |

The lead includes what the camera adds to the fuel map, which assumes colour cameras in every
place; the cameras on the robot are monochrome and see no fuel. MuJoCo was not measured.

### 4.4 What lens would actually deliver

Rectilinear, on this 5.76 mm-wide sensor:

| target HFOV | required EFL | note |
|---|---|---|
| 77.9° (stock) | 3.56 mm | what the team owns |
| 85° | 3.15 mm | the vendor's H claim, if it were rectilinear |
| 98° | **2.50 mm** | what the purchase case assumed |
| 120° | 1.66 mm | closes the ring at 5 cameras |

The B0495's lens is M12 and user-replaceable, and it is the cheap end of this problem
(an M12 lens is single-digit to low-double-digit dollars against $140/camera). The lens
must cover a **6.79 mm image circle** (1/2.6"); an M12 lens specified for 1/2.9" or
1/3" will vignette. This is the single highest-leverage purchase on the table, and it is
about ten times cheaper than the cameras that were already bought.

---

## 5. As-built vs proposed — the mount table

`pwrdrive/render/cameras.py:AR0234_MOUNTS`, with `MOUNT_STATUS` alongside. Robot frame:
x forward, y left, z above carpet, yaw CCW from +x.

| camera | x (m) | y (m) | z (m) | yaw | pitch | **status** | provenance |
|---|---|---|---|---|---|---|---|
| front_left | +0.0813 | +0.324 | 0.4747 | +45.000° | 0° | **AS_BUILT** | robot-code config x/y/yaw + CAD Plate A height |
| front_right | +0.1360 | −0.324 | 0.4937 | −52.904° | 0° | **AS_BUILT** | config + CAD Plate C (the 52.9° anchor) |
| rear_left | −0.0813 | +0.324 | 0.2527 | +135.000° | 0° | **AS_BUILT** | config + Plate B height (borrowed; no plate of its own) |
| rear_right | −0.2970 | −0.297 | 0.2527 | +225.000° | 0° | **AS_BUILT** | config + CAD Plate B |
| rear_left_out | −0.3400 | +0.260 | 0.3800 | +202.600° | 0° | **PROPOSED** | **no plate exists.** x/y/yaw from `belief/sensor.PROPOSED_MOUNTS` |

Reading of "AS_BUILT" and its limits:

- **The MOUNT is as-built.** The plate exists, and the pose is the one reconciled from
  the robot-code extrinsics and the CAD in `render/cameras.py` (module docstring).
- **The SENSOR on it is not verified.** Fitting an AR0234 to an existing plate is a
  swap, not a re-mount, and the 34×34 mm board fits inside the B0322's 38×38 mm
  footprint — but nothing in this repo's ground truth has been updated to say it
  happened. Treat "AR0234 on these four plates" as reported.
- **`rear_left` has never had a plate of its own** — it borrows Plate B's height. That
  predates this work and is unchanged.
- **`rear_left_out` is a new bracket.** Its aim (+202.6°) came from an optimiser run
  against a 98° HFOV that this lens does not have, so the *position* may be buildable
  but the *aim* is provisional. Re-run `belief_diag/propose_layout.py` at the real
  HFOV before drilling.
- **Pitch is 0 everywhere** because every CAD plate is perfectly vertical. Down-pitch
  is a real lever for near-field fuel (`coverage_geometry.py` §8) and no lever at all
  for the azimuthal wedge.

Two hard bounds are now constants rather than prose:

- `TRENCH_CEILING_Z = 0.5652` — the trench clear opening
  (`assets/field/rebuilt_2026.toml`). Above this the robot cannot drive the trench.
- `FRONT_MOUNT_Z_MAX = 0.4937` — the highest front plate that demonstrably clears the
  stowed intake today (Plate C). `belief/sensor.py:72` claims "nothing here exceeds
  0.49 m"; Plate C is 0.4937.

### 5.1 Selecting the rig

`PWRDRIVE_CAMERA_RIG` picks the model: `ov2311_4cam` (**default, unchanged**),
`ar0234_5cam` (1920×1200), `ar0234_5cam_binned` (960×600, the sensor's real 80 fps
mode). The default is deliberately still the OV2311 rig: it is what `robot_code.md`
describes and what every measured number in `docs/` was taken against, and flipping it
changes resolution, intrinsics **and camera count** for `core.model`, `assets.scene`,
`belief.sensor`, `render.pipeline`, `perception.frame_export` and
`perception.depth.*` at once. Blast radius, measured, is in §9.

---

## 6. Mounting height: what raising the cameras actually recovers

`scripts/perception/mount_height_study.py`. 33 950 ordered (ego, opponent) placements on
a 0.75 m grid over the whole field, ray-cast against the real field MJCF (visual groups
0–2 — the geom set the perception renderers draw). All robot bodies are removed from the
world, so this measures **field geometry only**: occlusion by other robots is a
different problem and is not conflated with this one. No frustum is applied — this is
pure line of sight, isolating the one thing mount height can change.

### 6.1 The BUMP, closed form

BUMP crest z = **0.16542 m**; bumper zone is 0.0635–0.14605 m
(`RobotParams.bumper_z_lo/hi`). **The crest sits 19.4 mm above the top of the bumper
band.** A sightline grazing the crest therefore hides the *entire* band, not part of it
— which is exactly the failure mode the team lead named.

With d1 = camera-to-crest and d2 = crest-to-target, the band edge is visible while
d1/d2 stays below:

| camera z | band TOP visible while d1/d2 < | band BOTTOM visible while d1/d2 < |
|---|---|---|
| 0.2527 (rear plates today) | 4.51 | 0.86 |
| 0.3500 | 9.53 | 1.81 |
| 0.4747 (front plates today) | 15.97 | 3.03 |
| 0.5500 | 19.85 | 3.77 |
| 0.9000 | 37.92 | 7.21 |
| 1.1000 | 48.25 | 9.17 |

Read the second column: a camera at 0.2527 m loses the bottom of an opponent's bumper
as soon as the opponent is more than ~1.16× as far past the crest as the camera is
short of it. **Partial band visibility near a bump is the normal case, not the
exception** — which is the argument for a detector that ranges off whichever band edge
it can see rather than fitting a full rectangle.

### 6.2 Whole-field line of sight vs mount height

Percentage of placements where the opponent's **entire bumper band** (both edges) is
unoccluded by field geometry:

| camera z | 0.75–1.5 m | 1.5–2.5 m | 2.5–4.0 m | 4.0–6.0 m | 6.0–9.0 m |
|---|---|---|---|---|---|
| **0.2527** (rear pair today) | 84.8 | 76.2 | 62.8 | 47.7 | 31.2 |
| 0.30 | 85.2 | 77.2 | 64.8 | 51.3 | 38.3 |
| 0.35 | 85.6 | 77.7 | 65.9 | 53.2 | 41.7 |
| 0.40 | 86.0 | 78.5 | 67.3 | 55.1 | 44.2 |
| **0.4747** (front pair today) | 86.1 | 78.9 | 68.3 | 57.1 | 46.8 |
| 0.55 (at the trench limit) | 86.4 | 79.3 | 69.3 | 58.6 | 49.2 |
| *0.70 (illegal — above trench)* | 86.4 | 79.5 | 69.3 | 58.8 | 49.1 |
| *0.90* | 86.3 | 80.2 | 71.1 | 61.5 | 52.6 |
| *1.10* | 85.7 | 80.7 | 71.8 | 63.0 | 54.2 |

**At least one band edge** visible (the graceful-degradation case):

| camera z | 0.75–1.5 m | 1.5–2.5 m | 2.5–4.0 m | 4.0–6.0 m | 6.0–9.0 m |
|---|---|---|---|---|---|
| 0.2527 | 86.9 | 78.8 | 68.2 | 56.4 | 46.4 |
| 0.4747 | 88.5 | 81.3 | 71.7 | 61.2 | 51.8 |
| 0.55 | 88.7 | 81.7 | 72.2 | 62.2 | 52.7 |
| *1.10* | 88.5 | 82.9 | 74.4 | 65.5 | 57.1 |

The gap between the two tables is the size of the prize for a partial-band detector:
at 6–9 m and z = 0.2527, **15.2 points of placements show one edge but not both**
(46.4% vs 31.2%). A detector that requires the whole band throws all of that away.

Chassis at z = 0.35 m (a non-bumper cue) is visible in 89.7% / 82.2% / 73.0% / 62.4% /
53.8% of placements at z = 0.2527 — **strictly more than the bumper band at every
range**, by 5–23 points. That is the quantitative case for not making the bumper the
only cue.

### 6.3 The actionable number

Raising the **rear pair** from its as-built 0.2527 m to the front pair's 0.4747 m, as
a fraction of the cases that were occluded:

| range | occluded at 0.2527 | occluded at 0.4747 | **recovered** |
|---|---|---|---|
| 0.75–1.5 m | 15.2% | 13.9% | **8.6%** of them |
| 1.5–2.5 m | 23.8% | 21.1% | **11.3%** |
| 2.5–4.0 m | 37.2% | 31.7% | **14.8%** |
| 4.0–6.0 m | 52.3% | 42.9% | **18.0%** |
| 6.0–9.0 m | 68.8% | 53.2% | **22.7%** |

Going the further 0.0753 m to the trench limit (0.55 m) adds only 0.3–2.4 more points.
So: **raise the rear pair to ≈0.47 m; do not chase height beyond that.** It is a
plate-height change on an existing bracket, and it recovers a fifth of the long-range
occlusions the rear cameras currently suffer.

### 6.4 Why higher is not better

| camera z | first-hit blocker of the bumper top edge, 1.5–4.0 m placements |
|---|---|
| 0.2527 | blocked 27.6% — Hub 14.0, Trench 10.0, **Bump 3.1**, Tower 0.4 |
| 0.4747 | blocked 24.5% — Hub 14.7, Trench 7.7, **Bump 1.7**, Tower 0.4 |
| 0.70 | blocked 24.1% — Hub 14.8, Trench 7.0, **Bump 1.7**, Tower 0.6 |
| 1.10 | blocked 22.2% — Hub 14.9, Trench 5.0, **Bump 1.7**, Tower 0.7 |

Three things fall out:

- **The bump is not the problem.** It accounts for 3.1% of placements at the current
  rear height and 1.7% from 0.4747 m up — raising the mount removes 45% of bump
  occlusion, but bump occlusion was a twentieth of the total.
- **The hub is the problem, and height cannot touch it.** It is 1.53 m tall; its share
  *rises* with height only because raising the camera clears bumps and trenches that
  were hiding hub-blocked rays behind them.
- **The trench is a window, and it closes above 0.5652 m.** Coverage at z = 0.70 is
  flat-to-worse than at 0.55 (chassis visibility 84.3 vs 84.9 at 1.5–2.5 m) because a
  camera between the clear opening (0.5652 m) and the structure top (1.0224 m) stares
  into the trench arm instead of through it. Combined with `robot_height = 0.5` needing
  to clear the same opening, **0.55 m is a hard ceiling, and 0.5652 is why.**

### 6.5 Height does not buy azimuth

For completeness, from `camera_hw_coverage.py`: raising all five AR0234 cameras
together leaves azimuth coverage of a robot-height target **completely unchanged**
(65.4 / 72.2 / 78.2 / 82.9 / 85.6% at every height from 0.25 to 0.4937 m) — the ring is
azimuth-bound, not elevation-bound, against a 0.35 m target. At 0.55 m the 0.75 m cell
*drops* to 51.4% as elevation starts to bind at close range. The only thing height
changes in the frustum picture is the nearest visible floor ball, which gets **worse**:
0.346 m at z = 0.25 → 0.829 m at z = 0.4937.

**So the two levers are orthogonal and must not be traded against each other:** height
buys line-of-sight past low field geometry at long range; FOV buys azimuth. Raising the
rear pair costs nothing in azimuth. Buying a wider lens costs nothing in occlusion.

---

## 7. Global shutter: the upgrade removes zero skew

`scripts/perception/shutter_and_motion.py`.

**The premise is false.** The outgoing sensor is an Arducam B0322, and its datasheet's
first line reads "Sensor: **Monochrome global shutter** OV2311". Both rigs are global
shutter. Skew removed by the upgrade: **0.000°, 0.0 px, at every yaw rate.**

For reference, had the old rig been rolling, at the drivetrain's `max_omega` = 7.6045
rad/s (436°/s, `config/models.py:191`):

| full-frame readout | shear | px shear @ OV2311 fx 455 | px shear @ AR0234 fx 1187 |
|---|---|---|---|
| 5 ms | 2.18° | 17.3 | 45.1 |
| 10 ms | 4.36° | 34.7 | 90.4 |
| 20 ms | 8.71° | 69.8 | 181.9 |
| 33.3 ms | 14.51° | 117.8 | 307.1 |

What the swap does **not** remove, and what actually costs bearing accuracy:

**Exposure smear.** A global shutter freezes the frame's geometry, not the scene; every
pixel still integrates for the exposure. At 436°/s:

| exposure | angular smear | px @ AR0234 | linear smear @ 4.412 m/s |
|---|---|---|---|
| 1 ms | 0.44° | 9.0 | 4.4 mm |
| 2 ms | 0.87° | 18.0 | 8.8 mm |
| 5 ms | 2.18° | 45.1 | 22.1 mm |
| 10 ms | 4.36° | 90.4 | 44.1 mm |

Whether the AR0234 can hold a shorter exposure than the B0322 is **not settled on
paper**: the B0495 lens is F2.5 and the B0322 datasheet publishes no F number; the
AR0234 is 1/2.6" against 1/2.9" at the same 3 µm pitch (a bigger array of the same-size
pixels, not bigger pixels); and a Bayer CFA costs roughly a stop against mono, while the
B0322 has **no IR filter** at all and the B0495 has one. Under FRC venue lighting the
colour module may well need a *longer* exposure than the mono one it replaces. This is
the real motion-quality question and it needs a measurement, not a spec sheet.

**Inter-camera time offset.** Neither module is externally triggered on this rig (the
MIPI AR0234 variants expose a trigger pin; the USB3 B0495 does not), so two cameras'
frames are up to one frame period apart:

| mode | period | bearing disagreement @ 436°/s | translation @ 4.412 m/s |
|---|---|---|---|
| AR0234 1920×1200 @ 50 fps | 20.0 ms | 8.71° | 88 mm |
| AR0234 960×600 @ 80 fps | 12.5 ms | 5.45° | 55 mm |
| OV2311 800×600 @ 100 fps | 10.0 ms | 4.36° | 44 mm |

**The upgrade makes this worse, not better** — 50 fps against the OV2311 rig's 100 fps
halves the revisit rate and doubles the cross-camera skew. Given the standing finding
that *revisit rate is what sets velocity quality*, the 960×600 @ 80 fps binned mode is
probably the right operating point despite throwing away half the resolution the
cameras were bought for. `ar0234_5cam_binned` exists for exactly this comparison.

---

## 8. Bandwidth (flagged, not resolved)

If the B0495 really is YUY2-only, the array is bandwidth-bound before it is
compute-bound:

| mode | per camera | × 5 |
|---|---|---|
| 1920×1200 YUY2 @ 50 fps | 230 MB/s | **1152 MB/s** |
| 960×600 YUY2 @ 80 fps | 92 MB/s | **461 MB/s** |

A USB 3.2 Gen 1 root is 500 MB/s theoretical, ~400 MB/s in practice. **Five cameras at
full resolution need at least three independent USB 3 controllers; even the binned mode
overruns a single bus.** The outgoing B0322s sidestepped this entirely by shipping MJPG
at quality 20 (`camera_constants.ts:1-3`) over USB 2, four cameras across two Pis
(`agatha-king` and `tynan`, two cameras each — robot_code.md §3). Five USB-3 cameras do
not drop into that topology.

Resolve the MJPG question with `v4l2-ctl --list-formats-ext` on a real unit before
planning the host wiring — it is a one-command answer and it changes the topology.

Related, and cheap to check at the same time: the config requests **100 fps** at
800×600 (robot_code.md §3) while the B0322 datasheet caps MJPG at **50 fps** at every
listed resolution. Either the datasheet is conservative or the rig has been running at
half the configured rate — and the belief layer's `per_camera_hz = 30.0` assumption
sits below both, so this has never been forced.

---

## 9. Blast radius of flipping the default rig — measured

```
PWRDRIVE_CAMERA_RIG=<rig> uv run pytest tests/test_cameras.py \
  tests/test_perception_export.py tests/test_fuel_detect.py \
  tests/test_depth_truth.py tests/test_depth_model.py -q -p no:randomly
```

| rig | failures | character |
|---|---|---|
| `ov2311_4cam` (default) | **0** | unchanged |
| `ar0234_5cam_binned` (960×600) | **6** | 5 are hardcoded `(800, 600)` / `66.8°` assertions; 1 is a real scene-setup regression |
| `ar0234_5cam` (1920×1200) | **18** | 9 of them a hard `ValueError` — nothing renders at all |

**The full-resolution rig cannot render today.** `core/model.py:1038` sizes the
offscreen buffer as `max(rw, 800) × max(rh, 600)` — with the default 1600×900 top-down
that is 1600 wide, and MuJoCo refuses `Image width 1920 > framebuffer width 1600`. The
one-line fix, in a file outside this task's ownership:

```diff
-        {"offwidth": str(max(rw, 800)), "offheight": str(max(rh, 600))},
+        {"offwidth": str(max(rw, CAMERA_RES[0])),
+         "offheight": str(max(rh, CAMERA_RES[1]))},
```

with `from pwrdrive.render.cameras import CAMERA_RES` — the surrounding comment already
says the floor exists to fit `CAMERA_RES`, it just hardcodes the value.

The rest of the seams:

- `core.model` emits **5** MJCF cameras per robot instead of 4, at 53.6° fovy instead of
  66.8°, and `assets.scene` gains a mount. `tests/test_cameras.py::
  test_all_camera_fovy_near_66_8` asserts the old angle and is the only camera test that
  fails.
- `render.pipeline` splits `CAMERA_ORDER` in half across two render workers
  (`pipeline.py:387-388`); an odd count of 5 makes that a 2/3 split.
- `FeedRenderer` at 1920×1200 × 5 cameras is **6× the offscreen render cost** of
  800×600 × 4. `ar0234_5cam_binned` is 1.5× — and it is also the sensor's real 80 fps
  mode, so it is the better default for anything but a resolution study.
- **`fuel_detect` survives 960×600 unchanged and breaks at 1920×1200**: every
  `test_fuel_detect` case passes binned; four synthetic-range cases and two
  belief-batch cases report *no detection at all* at full resolution. `min_area_px`,
  `min_ball_px` and `max_cells_x` are absolute pixel counts, not angles, and 2.6× the
  focal length walks straight through them. Re-tune before using the full-res rig.
- `belief.sensor.default_mounts` derives HFOV from `CAMERA_RES[0]` and the fovy, so it
  follows automatically. `PROPOSED_MOUNTS` / `OPTIMAL4_MOUNTS` / `B0610_HFOV_DEG` do
  **not** — they are hardcoded at 98°/70° and are now known-wrong. That is a `belief/`
  change and is specified, not applied, here.
- `perception.frame_export` needs the overscan of §3.4 if the `"vendor"` model is used,
  and its `(600, 800, 3)` frame-shape assertions are resolution-hardcoded.
- `perception.depth.truth` inherits `CAMERA_RES` correctly but
  `test_place_robots_creates_occlusion` fails on both AR0234 rigs — its baseline
  "central patch is open" probe lands inside the wider forward wedge (§4.3). That is a
  real behavioural consequence, not a hardcoded constant.

---

## 10. What changed in the repo

| file | change |
|---|---|
| `pwrdrive/perception/calibration.py` | `SensorSpec` / `LensSpec` for OV2311 + AR0234 with cited sources; `paraxial_focal_px`, `fit_barrel_k1`, `derived_calib`; `ar0234_calib()` in both models; `RIG_RES` / `ACTIVE_RIG` selection; the measured OV2311 dict is renamed `OV2311_CALIB` and `CAMERA_CALIB` now points at the active rig |
| `pwrdrive/render/cameras.py` | intrinsics sourced from `calibration` instead of a duplicated fy table; `AR0234_MOUNTS` with per-mount `AS_BUILT`/`PROPOSED` status; `TRENCH_CEILING_Z`, `FRONT_MOUNT_Z_MAX`; `ov2311_mounts()` / `ar0234_mounts()`; `reconciled_mounts()` dispatches on the active rig |
| `pwrdrive/perception/fuel_detect.py` | obsolete monochrome caveat replaced with what colour and 1920×1200 actually change |
| `scripts/perception/camera_hw_coverage.py` | new — §4 |
| `scripts/perception/mount_height_study.py` | new — §6 |
| `scripts/perception/shutter_and_motion.py` | new — §7 |
| `tests/test_cameras_hw.py` | new — pins the derivation against the measured OV2311, the vendor-FOV contradiction, mount provenance, the trench ceiling, and that the default rig is unchanged |

The default rig is unchanged, so nothing above alters any existing simulation result.
`scripts/perception/coverage_geometry.py` is unmodified and runs against either rig
through the environment variable.

---

## 11. The forward seam — measured with the detector, not with geometry alone

`scripts/perception/forward_seam.py`. §4 asked "is this bearing inside some frustum" and
answered yes almost everywhere on the 5 x AR0234 rig. That is the wrong question: a
bumper band 4 deg inside an image edge is clipped by the frame, loses the silhouette end
that carries its centre, and sits where distortion is largest. The right question is the
**margin to the nearest image edge**, and it exposes a hole this document did not have.

The two front cameras inherit the OV2311 robot-code yaws, **+45.000 deg** and
**−52.904 deg** (§5 mount table). At 98 deg HFOV their image edges land at −4.0 deg and
−3.9 deg. **The forward direction is the seam between them**, and 38 of 360 bearings are
inside no image at all — the worst at −13 deg.

| | as built | `rear_left_out` re-aimed forward |
|---|---|---|
| bearings in NO image | **38 of 360** | 31 of 360 |
| bearings under 8 deg from an image edge | 54 of 360 | 48 of 360 |
| worst margin within \|bearing\| ≤ 30 deg | **uncovered, at −13 deg** | +13.0 deg |
| detector P(err < 0.5 m), \|bearing\| ≤ 40 deg, r ∈ {1.5, 2, 3, 4} m | **57.3%** | **79.3%** |
| ... at r = 1.5 m / 2.0 m | 14/41, 33/41 | **39/41, 41/41** |

**Recommendation.** `rear_left_out` is the only mount in `AR0234_MOUNTS` marked
`PROPOSED` — no such bracket exists. Aim it **forward (yaw 0)** on a third front plate at
(0.313, 0.008, 0.475), alongside the existing Plate A and Plate C positions, rather than
at 202.6 deg. It costs a bracket, not a re-mount, and §5 already flags that mount's aim
as provisional because it was optimised against a 98 deg HFOV this lens does not have.
The price is the rear-left coverage it was aimed at; the census says rear coverage is
worth less than a forward hole in the direction the robot drives.

**What it does not fix.** The hole at 3–4 m dead ahead survives a forward-aimed camera.
Ray-casting from that mount with the ego's own body left in — the census and the detector
evaluation both *remove* it, so their rays do not die in the chassis the camera sits
inside — shows the blocker at 4 m and 6 m is **field geometry**, not the ego and not the
aim. That is a mount-height question and §6 is the study for it. The ceiling is hard and
the FIELD sets it: `TRENCH_CEILING_Z = 0.5652` and `FRONT_MOUNT_Z_MAX = 0.4937` (the
stowed intake). **A front camera cannot usefully go higher than it already is.**

`docs/robot_detection.md` §26 carries the same result from the detector's side, including
the ~0.5 s detection dropouts a straight-line pass through the seam produces.
