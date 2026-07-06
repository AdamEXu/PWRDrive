# GLB Asset Inventory — Robot-Full.glb and field-2026.glb

Generated for the MuJoCo asset pipeline. Analysis environment: standalone `uv`
project at `/private/tmp/.../scratchpad/glb_work` (trimesh 4.12.2, pygltflib
1.16.5, numpy 2.5.1, DracoPy 2.0.0, dracox 0.0.1, Pillow 12.3.0) — isolated
from PWRDrive's own `pyproject.toml`.

Source files:
- Robot: `/Users/adam/Developer/PWRUP-vibecoded-admin-panel/apps/comp/cad-assets/Robot-Full.glb`
- Field: `/Users/adam/Developer/PWRUP-vibecoded-admin-panel/apps/comp/cad-assets/field-2026.glb`
- Rig spec cross-checked against: `/Users/adam/Developer/PWRUP-vibecoded-admin-panel/apps/comp/public/cad/robot-rig.json`

## IMPORTANT — read this before trusting any bbox from a quick script

`Robot-Full.glb` uses **`KHR_draco_mesh_compression` + `KHR_mesh_quantization`
(both listed under `extensionsRequired`)**. Its glTF accessors store
`POSITION` as `normalized=True` signed 16-bit integers with **no
`bufferView`** (data lives only in the Draco-compressed blob referenced from
`primitive.extensions.KHR_draco_mesh_compression`). This breaks naive
tooling in three separate, compounding ways that were each hit and diagnosed
during this inventory:

1. **Accessor `min`/`max` are not real-world bounds.** They report the raw
   signed-short encoding range (e.g. `[-32767, 32767]`), which a naive
   reader will interpret as ~32-meter bounding boxes. A first pass produced
   an apparent robot bbox of **28.7 x 28.3 x 15.4 meters** this way — pure
   artifact, not a real model defect.
2. **trimesh 4.12.2's built-in glTF loader has no Draco decoder registered**
   by default (`extension_draco=False`). Loading normally silently returns
   all-zero vertex arrays for all 1178 Draco-compressed geometries in this
   file (confirmed: 1178/1178 zeroed) while still reporting a *plausible-looking*
   scene bbox (0.673 x 1.092 x 0.709 m) via a separate/cached code path —
   this "looked right" but was actually derived from a different, only-
   partially-correct signal and should not be trusted as authoritative either.
3. Installing `dracox` (the optional handler package trimesh expects,
   distinct from `DracoPy`) and passing `extension_draco=True` decodes the
   Draco stream but trimesh does **not** apply the
   `KHR_mesh_quantization` normalization step afterward — vertices come back
   as raw un-normalized shorts (e.g. `[32769, 0, 3744]`), giving another
   wrong bbox (~34 x 45 x 49 m).

**The fix used for all numbers below**: decode each Draco primitive directly
with `DracoPy.decode()`, manually apply glTF's signed-normalized-integer
rule (`value / 32767.0` for `componentType=5122`, `normalized=True`), then
apply the node's world transform computed by walking the scene graph. This
was validated against a hand-computed reference (the bumper "Plane" mesh
sized out to 0.876 x 0.864 x 0.127 m, matching expectations) and used as the
authoritative path (`inventory3.py` in the scratch project). **Any future
pipeline step that reads this file must decode Draco + dequantize manually,
or use a trimesh version/config verified to do both correctly — do not trust
plain accessor bounds or a default trimesh load for this file.**

`field-2026.glb` has `extensionsUsed: []` — no Draco, no quantization, plain
float32 accessors throughout. Its numbers below were cross-checked between
pygltflib (accessor-based) and trimesh (vertex-based) and the two agreed
exactly, so it does not carry the same risk.

---

## 1. Robot-Full.glb

### Basics
| | |
|---|---|
| Size | 26.6 MB (27,890,564 bytes) |
| Node count | 2,948 |
| Mesh count | 1,075 (unique glTF meshes; some instanced by multiple nodes → 1,178 geometries in the scene graph, 3,221 after full instance expansion) |
| Total triangles | 4,592,698 |
| Extensions | `KHR_draco_mesh_compression`, `KHR_mesh_quantization` (both **required**) |
| Materials | 84 (all flat PBR base-color factors, named by RGBA hash, e.g. `0.400000_0.400000_0.400000_0.000000_0.000000`) |
| Textures / Images | 0 / 0 — no texture maps at all, pure vertex-color/flat-material CAD export |

### Node tree (depth 3, child counts, from the corrected decoder)

```
Bumper [7 children]                              <- scene root
  ClimberControlInner [145 children]              <- prismatic joint (climber inner stage)
  ClimberControlOuter [47 children]                <- prismatic joint (climber outer stage)
  FrameControl [2654 children]                     <- static chassis, everything not on a joint
  IndexWristRControl [20 children]                 <- revolute joint (intake/index wrist)
  TurretGearRControl [4 children]                  <- revolute joint (turret driven gear)
  TurretRControl [3 children]                      <- revolute joint (turret)
  <unnamed node, mesh="Plane"> [0 children]         <- bumper perimeter geometry
```

All CAD part instances are flattened as **direct children** of whichever
joint (or `FrameControl`) they're rigidly attached to — there is no deep
nesting beyond depth 1 for the bulk of the ~2900 leaf parts (bolts, bearings,
brackets, etc. from the McMaster/AndyMark/REV part library, e.g.
`Bearing_17mmID_30mmOD_6656K196_6656K196.075`, `REV-11-2159-P09_92832A108.089`).

### Rig node keyword search

Node-name substring search for `control|plane|bumper|wheel|turret|intake|climber` (case-insensitive):

| keyword | count | names |
|---|---|---|
| control | 6 | `ClimberControlInner`, `ClimberControlOuter`, `FrameControl`, `IndexWristRControl`, `TurretGearRControl`, `TurretRControl` |
| climber | 2 | `ClimberControlInner`, `ClimberControlOuter` |
| turret | 2 | `TurretGearRControl`, `TurretRControl` |
| bumper | 1 | `Bumper` (this is the scene **root** node, not a mesh — see below) |
| plane | 4 (all false positives) | `217-2724-003 Rev1_Planet_Revolving_Follower01[.001-.003]` (substring hit on "Plane**t**", unrelated part) |
| wheel | 24 | see drivetrain section below |
| intake | 0 | **no node literally contains "intake"** — see rig cross-check below |

### robot-rig.json cross-check — all 5 control nodes confirmed present

| rig joint key | expected node name | found? |
|---|---|---|
| `index_wrist` | `IndexWristRControl` | **yes** |
| `turret` | `TurretRControl` | **yes** |
| `turret_gear` | `TurretGearRControl` | **yes** |
| `climber_inner` | `ClimberControlInner` | **yes** |
| `climber_outer` | `ClimberControlOuter` | **yes** |

All 5/5 joint node names in `robot-rig.json` exist verbatim in the GLB.
Bonus node not referenced by the rig file: `FrameControl` (the static
chassis root).

**Bumper node mismatch worth flagging**: `robot-rig.json` declares
`"bumperNodes": ["Plane"]`, but there is **no node named "Plane"** — the
literal `Plane` name belongs to a **mesh**, not a node. The mesh is used by
one unnamed node (glTF node index 2947), which is a direct child of `Bumper`.
A rig loader that matches on node name will fail to find `"Plane"`; a loader
that also checks `node.mesh.name` will succeed. Recommend either renaming
the node in the source CAD/export step, or confirming the pipeline's rig
loader resolves bumper nodes via mesh name as a fallback.

### Drivetrain / wheel nodes

No node names contain "swerve" or "module." **CORRECTION (2nd pass, verified
by world-position measurement during pipeline work)**: the four
`4in Wheel Intergreated Hub 500 HEX` (.000–.003) instances are **shooter
flywheels, not drive wheels** — they sit clustered near the robot center at
height z 0.20–0.29 m, in two pairs ~26 mm apart, and pair 1:1 with the four
`am-4in-flywheel-insert` nodes (the name says it: flywheel inserts). The
wheel-keyword hits break down as:

- `4in Wheel Intergreated Hub 500 HEX` (x4) + `am-4in-flywheel-insert` (x4) — turret shooter flywheels
- `WheelShaft` (x3), `WheelPlateMotor` (x2), `WheelPlateBearing`, `WheelMotorSpacer`, `WheelSpacerTop` (x2), `WheelShield` — flywheel/mechanism mount hardware
- `IndexWheel` (x2), `IndexWheelPlate.002`, `am-2in-0.5inHex-compliantWheel.011/.020` — 2" compliant wheels in the intake/index subsystem

**No drivetrain wheels are identifiable by name in this GLB at all** (no
drive/swerve/module/tread naming, no wheel-like nodes at chassis corners
found by keyword). The drivetrain is either absent from this export or
buried under CAD part numbers. Nothing drivetrain-related is articulated in
`robot-rig.json` either way.

**"Intake" naming gap**: `robot-rig.json`'s `index_wrist` joint has
`"ntTopic": ".../IntakeSubsystem/WristPosition"` implying an intake
subsystem, but no GLB node literally contains "intake" — the mechanism is
named with an "Index" prefix instead (`IndexWristRControl`, `IndexWheel`,
`IndexWheelPlate`). This is a naming-convention note, not a missing-asset
problem — the subsystem exists, just under a different string.

### Bounding boxes (world space, corrected/dequantized)

**CORRECTION (2nd pass): the robot GLB's world frame is Z-up, not Y-up.**
The first pass assumed the glTF Y-up convention; direct measurement during
pipeline work disproved that for this file (the field file IS Y-up — the two
GLBs use different conventions). Evidence: the bumper ring lies in the X-Y
plane (thin 0.127 m along Z, at z ≈ 0.02, i.e. floor level); the frame's
square 0.72 x 0.72 footprint spans X-Y; `TurretRControl`'s rig axis
(local `[0,1,0]`) maps through its world rotation to world **-Z** (turrets
spin about vertical); the intake sits at y ≈ -0.42, *outside the frame
horizontally* (an over-bumper front intake), not "below the floor" as the
first-pass Y-up reading implied. Axis labels below are corrected.

**Overall robot bbox:**

| axis | min | max | size |
|---|---|---|---|
| X | -0.4425 | 0.4338 | **0.8763 m** |
| Y (front/back) | -0.6341 | 0.5386 | **1.1726 m** (includes intake reach) |
| Z (up) | -0.0528 | 0.7205 | **0.7734 m** |

Overall footprint (X x Y): **0.876 x 1.173 m** (Y inflated by the deployed
intake in the authored default pose). Overall default-pose height (Z):
**0.773 m**.

**Static frame only (`FrameControl` subtree — chassis, no movable
mechanism):**

| axis | min | max | size |
|---|---|---|---|
| X | -0.3651 | 0.3556 | 0.7207 m |
| Y (front/back) | -0.3529 | 0.3678 | 0.7207 m |
| Z (up) | -0.0528 | 0.5152 | **0.5680 m** |

Frame-only footprint (X x Y): 0.721 x 0.721 m. **Frame-only height (Z): 0.568 m.**
(Note: these per-axis numbers are AABB-of-transformed-AABB values and
slightly overestimate rotated parts; the pipeline's exact per-vertex chassis
bbox is 0.686 x 0.687 x 0.568 m — height identical, footprint ~35 mm tighter.)

**Per-top-level-node (= per-joint-subtree, since `Bumper` is the sole root)
bounding boxes:**

| node | size (X, Y, Z) m | center (X, Y, Z) m |
|---|---|---|
| `ClimberControlInner` | 0.281, 0.360, 0.385 | -0.005, 0.359, 0.528 |
| `ClimberControlOuter` | 0.403, 0.392, 0.157 | -0.005, 0.343, 0.101 |
| `FrameControl` | 0.721, 0.721, 0.568 | -0.005, 0.007, 0.231 |
| `IndexWristRControl` | 0.674, 0.437, 0.260 | 0.001, -0.416, 0.110 |
| `TurretGearRControl` | 0.291, 0.291, 0.076 | 0.202, 0.007, 0.327 |
| `TurretRControl` | 0.331, 0.331, 0.190 | -0.005, 0.007, 0.396 |
| bumper mesh (`Plane`, unnamed node) | 0.876, 0.864, 0.127 | -0.004, 0.007, 0.020 |

### Units sanity check

**1 unit = 1 meter, confirmed.** The dequantized, transform-applied
frame-only footprint (0.72 x 0.72 m) and frame height (0.568 m) land
squarely in expected FRC robot range. **Up-axis is Z** (corrected — see the
bounding-box section above; the first pass wrongly assumed glTF Y-up. The
rig's turret axis `[0,1,0]` is in the *control node's local frame*, which is
itself rotated so that local Y = world -Z).

### Height vs. 0.565 m trench clearance

- **Static frame height (Z): 0.568 m — 3 mm over the 0.565 m trench
  clearance**, essentially at the limit. Given this is CAD-derived geometry
  (not a physical measurement), this is close enough that it should be
  verified against the physical robot / CAD tolerance rather than treated as
  a hard fail, but it is **not safely under** the threshold as authored.
- **Overall (all mechanisms, default pose) height (Z): 0.773 m** — frame top
  0.515 plus the climber subtree reaching to z ≈ 0.72 in its authored
  default position. (First pass misreported 1.173 m as "height"; that is the
  *horizontal* Y extent, inflated by the intake extending ~0.27 m in front
  of the frame in the default pose.) This default-pose number is still
  **not** the one to compare against trench clearance — for a real
  trench-fit check, drive `index_wrist`, `climber_inner`, and
  `climber_outer` to their competition stowed positions (per
  `robot-rig.json`'s `limits`) and recompute.

### Materials

84 materials, all `pbrMetallicRoughness.baseColorFactor` only (no texture
references at all — 0 textures, 0 images in the file). Names are literal
RGBA-value strings baked in by the CAD exporter (e.g.
`0.545098_0.815686_0.564706_0.000000_0.000000` → light green,
`1.000000_0.937255_0.137255_0.000000_0.000000` → yellow). No semantically
named materials (no "aluminum", "polycarb", etc.) — colors must be mapped by
value if material-based classification is needed downstream.

### GLB → OBJ conversion smoke test (robot)

Mesh tested: the bumper mesh (`Plane`, mesh index 1074), decoded via the
corrected Draco + dequantization path, exported to OBJ, and reloaded.

| | in | out |
|---|---|---|
| Vertices | 409 | 409 |
| Faces | 810 | 810 |
| Bbox | `[-1, -0.985, -0.145] .. [1, 0.985, 0.145]` (local, pre-node-transform) | identical (`np.allclose`, atol 1e-5) |

**Geometry survives exactly** — vertex count, face count, and bbox all
match after the OBJ round-trip, once Draco decoding and quantization are
handled correctly upstream. (A naive `trimesh.load(...).export(...)` on this
mesh, without the manual Draco fix, would instead export/reload a
degenerate zero-size mesh — see the warning at the top of this document.)

---

## 2. field-2026.glb

### Basics
| | |
|---|---|
| Size | 17.34 MB (18,182,328 bytes) |
| Node count | 3,363 |
| Mesh count | 2,929 (glTF meshes; 2,967 geometries in trimesh's scene graph after instancing) |
| Total triangles | 4,276,594 |
| Extensions | none (`extensionsUsed: []`) — plain float32 accessors, no Draco, no quantization |
| Materials | 28 (flat PBR base colors, some with alpha < 1 for translucent elements) |
| Textures / Images | 0 / 0 — no texture maps, flat-material CAD export like the robot file |

This file loads correctly with a stock `trimesh.load()` / `pygltflib`
pipeline — no special handling needed, and the two libraries' bounding-box
computations agreed exactly during cross-check.

### Node tree (depth 3, truncated)

Single root node (garbled encoding in the source, likely a mojibake'd em
dash): `` FE-2026: REBUILT` Playing Field `` with **486 direct children**.
The vast majority (~440+) are individual `GE-26900: Fuel` game-piece
instances and `Gaffer Tape` / `Carpet Seaming Tape` decorative strip nodes —
these are set dressing, not structural field elements. The structurally
meaningful top-level groups (full names, with instance suffixes):

```
FE-2026: REBUILT Playing Field [486 children]
  FE-2026-01: Playing Field Carpet          (x2 instances)
  FE-2026-02: Welded Perimeter Assy <1>      [42 children]
  GE-26000: Outpost <1>, <2>                 [23 children each]
  GE-26100: Bump <1..4>                      [4 children each]
  GE-26200: Trench <1>, <2>                  [2 children each]
  GE-26300: Hub <1>, <2>                     [78 children each]
  GE-26500: Tower <1>, <2>                   [36 children each]
  GE-26600: Depot <1>, <2>                   [4 children each]
  GE-26900: Fuel                              (x~440, game pieces, ignore for collision authoring)
  Gaffer Tape / Carpet Seaming Tape strips   (~20 instances, decorative only)
```

### Keyword search

Only `wheel` matched (64 hits) — these are all `am-3155 2in 500Hex Stealth
Wheel REV2` and `2in Wheel Intergrated 0500 HEX Hub` nodes, which belong to
the `Fuel` game-piece assemblies (fuel launcher/roller props), **not** a
robot or drivetrain in the field itself. Treat as false positives for field
collision-primitive purposes. No `control`, `plane`, `bumper`, `turret`,
`intake`, or `climber` matches — expected, since those are robot-rig terms.

### Named group bounding boxes (world space, for collision-primitive authoring)

All sizes in meters, axes as (X, Y=up, Z):

| group | size (X, Y, Z) | center (X, Y, Z) |
|---|---|---|
| `FE-2026-01: Playing Field Carpet` | 22.555, 0.005, 4.572 | 0.000, -0.002, -2.286 |
| `FE-2026-02: Welded Perimeter Assy <1>` | 17.722, 1.988, 8.743 | 0.000, 0.993, 0.000 |
| `GE-26000: Outpost <1>` | 0.977, 1.991, 1.432 | -8.739, 0.995, 3.459 |
| `GE-26000: Outpost <2>` | 0.977, 1.991, 1.432 | 8.739, 0.995, -3.459 |
| `GE-26100: Bump <1>` | 1.128, 0.165, 2.233 | -3.645, 0.083, 1.635 |
| `GE-26100: Bump <2>` | 1.128, 0.165, 2.233 | -3.645, 0.083, -1.635 |
| `GE-26100: Bump <3>` | 1.128, 0.165, 2.233 | 3.645, 0.083, 1.635 |
| `GE-26100: Bump <4>` | 1.128, 0.165, 2.233 | 3.645, 0.083, -1.635 |
| `GE-26200: Trench <1>` | 1.194, 1.019, 8.372 | -3.645, 0.513, -0.069 |
| `GE-26200: Trench <2>` | 1.194, 1.019, 8.372 | 3.645, 0.513, -0.069 |
| `GE-26300: Hub <1>` | 1.484, 3.057, 1.484 | -3.516, 1.529, 0.000 |
| `GE-26300: Hub <2>` | 1.484, 3.057, 1.484 | 3.516, 1.529, 0.000 |
| `GE-26500: Tower <1>` | 1.205, 1.991, 1.251 | -7.728, 0.996, 0.289 |
| `GE-26500: Tower <2>` | 1.205, 1.991, 1.251 | 7.728, 0.996, -0.289 |
| `GE-26600: Depot <1>` | 0.686, 0.029, 1.067 | -7.928, 0.014, -1.930 |
| `GE-26600: Depot <2>` | 0.686, 0.029, 1.067 | 7.928, 0.014, 1.930 |
| `GE-26900: Fuel` (single instance, for scale reference) | 0.150, 0.149, 0.149 | 8.042, 0.075, 2.007 |

Note the `<1>`/`<2>` pairs are mirror-image duplicates across the field's
long-axis centerline (X → -X), as expected for a symmetric FRC field —
e.g. `Hub <1>` at X=-3.516 and `Hub <2>` at X=+3.516, `Bump` pairs
mirrored across both X and Z. `Tower` is the tallest at ~1.99 m, `Hub` the
next tallest (goal structure) at ~3.06 m — `Hub` is actually the tallest
single structure in the field (taller than `Tower`), height 3.057 m.

### Overall field bounding box

| axis | min | max | size |
|---|---|---|---|
| X | -11.2776 | 11.2776 | **22.5552 m** |
| Y (up) | -0.0050 | 3.0572 | **3.0622 m** |
| Z | -4.5720 | 4.5720 | **9.1440 m** |

### Units sanity check

**1 unit = 1 meter, confirmed** (game-piece "Fuel" objects are ~0.15 m —
consistent with a small ball/cube game piece at real-world scale, and the
Hub/Tower dimensions are consistent with human-scale FRC field structures).
**Up-axis is Y** (glTF standard — NOTE: this differs from the robot file,
whose world frame is Z-up; see the robot corrections above). Full-field footprint
is **22.56 x 9.14 m** (X x Z) — this is a complete, full-size FRC-style
field, not a half-field; it does not literally match "16.5 x 8 m" from the
task brief, but 9.14 m (Z) is very close to a doubled/full-width dimension
and 22.56 m (X) is the full field length. If a 16.5 x 8 m reference was
expected for a half-field or different game year, note the discrepancy —
this field's real footprint is ~22.6 x 9.1 m.

### Coordinate origin and orientation

- **Origin (0,0,0) is at field center, on the floor**: X spans symmetric
  ±11.28 m (centerline at X=0), Z spans symmetric ±4.57 m (centerline at
  Z=0), and Y (floor) sits at Y≈0 (min Y = -0.005, essentially floor level,
  max Y = 3.057 at the top of the tallest structure). This is the standard
  FRC convention (origin at field center, Z-up in game convention but here
  expressed as Y-up in glTF's Y-up world).
- **Up-axis**: Y, matching the GLB's native up-axis (glTF spec default).
  No additional axis remap needed between "GLB up" and "field up" — they
  are the same axis in this file.

### GLB → OBJ conversion smoke test (field)

Mesh tested: `REV-21-2246` (largest single mesh in the file by vertex
count), loaded directly via trimesh (no Draco involved), exported to OBJ,
reloaded.

| | in | out |
|---|---|---|
| Vertices | 75,918 | 75,615 |
| Faces | 105,408 | 105,408 |
| Bbox (local) | `[-0.0414, -0.0414, -0.00595] .. [0.0414, 0.0414, 0.00437]` | identical (`np.allclose`, atol 1e-4) |

Face count and bounding box match exactly. The ~0.4% vertex-count drop
(75,918 → 75,615) is a benign artifact of OBJ export/reload re-indexing
vertex attributes (position+normal+UV combinations get bucketed slightly
differently on round-trip) — not geometry loss, since triangle count and
bounds are unchanged.

---

## 3. Biggest conversion/pipeline risks (for MuJoCo asset authoring)

1. **Robot-Full.glb requires Draco decoding + manual `KHR_mesh_quantization`
   dequantization.** Any MuJoCo asset-conversion script (mesh baking, OBJ/STL
   export, collision hull generation) that uses a stock trimesh/pygltflib
   read path **will silently produce garbage or all-zero geometry** for this
   file unless it explicitly: (a) installs and registers a Draco decoder
   (`dracox` + `DracoPy`, and confirm `extension_draco=True` is passed), and
   (b) applies signed-normalized-integer dequantization to `POSITION` (and
   likely `NORMAL`) afterward, since trimesh 4.12.2 does not do step (b)
   automatically even with (a) enabled. Recommend writing/reusing a small
   dedicated loader (this is now implemented in `pwrdrive/assets/gltf.py` /
   `pwrdrive/assets/pipeline.py`) rather than relying on library defaults.
2. **The two GLBs use different up-axis conventions.** field-2026.glb is
   Y-up (glTF standard; field-meta.json declares the matching x+90°
   rotation), but Robot-Full.glb's world frame is **already Z-up**. Applying
   a blanket Y-up→Z-up conversion to both files tips the robot onto its
   side. The pipeline converts only the field and passes the robot through
   with identity (verified by bumper-ring plane, turret axis direction, and
   frame footprint orientation).
3. **Bumper node/mesh name mismatch**: `robot-rig.json`'s `bumperNodes:
   ["Plane"]` refers to a mesh name, not a node name — any rig-loading code
   that only checks node names will fail to find the bumper.
4. **The robot's overall/"default pose" bounding box is not its stowed
   envelope.** In the default pose the intake extends ~0.27 m in front of
   the frame (Y extent 1.173 m) and the climber reaches z ≈ 0.72 m.
   Trench-clearance and general envelope checks should pose the joints to
   their actual competition/stowed limits before measuring, not use the
   raw default-pose bbox.
5. **Frame-only height (0.568 m) is right at the 0.565 m trench threshold**
   (3 mm over) — worth a tolerance/measurement-source discussion before
   treating it as pass/fail.
6. Both files have **zero textures** — any MuJoCo material setup will need
   to derive appearance purely from the flat `baseColorFactor` values (84
   robot materials keyed by literal color-value strings, 28 field
   materials named `mat_0..27`), there's no UV/texture pipeline to carry
   over.
7. Minor encoding artifact: the field's root node name contains a mojibake'd
   character (`` REBUILT` `` — likely a corrupted em-dash or similar from a
   non-UTF-8 export step); harmless for parsing by index but may render oddly
   if displayed to users.
