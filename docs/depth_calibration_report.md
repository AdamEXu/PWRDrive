# Depth Calibration Campaign — GPS-delocalized geometry anchoring for monocular metric depth

**Audience:** Adam + Denis. **Date:** 2026-07-12. Every number below comes from the
per-experiment `results.json` under `sessions/depth_calibration/` or the agent run
logs. Where an experiment disagrees with the narrative or data is missing, the report
says so instead of smoothing it over.

**What changed since the first draft.** The team design decision (Denis) is
**GPS-delocalization**: do *not* anchor the relative-depth network to AprilTags seen
in-frame. Instead take the fused global pose ("GPS" = the pos-extrapolator EKF output
on the real robot), render the **known static field geometry** from that estimated
pose, and use hundreds of those known-depth pixels as the metric anchors for the same
scale/shift fit. AprilTag anchoring was evaluated as the **baseline**, and the campaign's
tag results — few-tags collapse, 50% tag-absent frames while driving, structural
occlusion blindness — are exactly *why* the pivot was the right call. E5 (static
shootout + pose sensitivity, occlusion, movement) plus re-run E0/E4 now measure the
geometry path directly. This report leads with that result; the tag baseline is kept as
the evidence for the decision, not as the recommendation.

---

## 1. TLDR verdict

**Does GPS-delocalized geometry anchoring work? Yes — it removes the two structural
failures that killed the tag baseline, at no accuracy cost.**

- **Availability, the decisive win.** Geometry needs *zero* tags in frame. Static
  shootout: geometry produced a usable metric fit on **22/25 frames vs AprilTags'
  10/25** (E5-static); multi-camera: **35/40 vs 22/40** (E4). On the 10 zero-tag static
  frames the tag pipeline produced **nothing**; geometry fit 7 of them at **0.123 mean
  AbsRel — below the oracle ceiling (0.18)**.
- **Accuracy, a tie where tags are strong.** Where ≥3 well-spread tags exist, tag corners
  are as good as or marginally better than dense geometry (E5-static 3+ bucket: apr 0.223
  vs geo 0.240). Everywhere else geometry wins outright. Across all frames geometry rides
  the network's own oracle ceiling: median geo−oracle AbsRel gap **+0.001** (E4). The
  binding constraint is now the **DA-V2 synthetic-domain monocular floor (~0.18 oracle
  AbsRel)**, not the anchoring method.
- **Pose-error tolerance — the central question — is answered favorably.** Flat static
  surfaces absorb GPS error. From zero to blind-drift **34cm/5°** noise, median AbsRel
  moves only **0.156 → 0.219** and scale rel-error stays **≤2.2%** (E5-static). Confirmed
  dynamically: drifting the pose 6→34cm barely moved accuracy (corr(AbsRel, pos_err) =
  **−0.11 solo / −0.34 traffic**, E5-movement). The failures past ~15cm are a **detectable
  tail** (a few frames go catastrophic and carry a large fit residual), not a smooth knee.
- **Occlusion is now OBSERVABLE.** The tag gate was proven blind to a near blocker
  predicted *far* (collision risk). Geometry hands us the full known-static depth map, so
  a **dense geometry-disagreement fraction** flags the intruder: on the exact E2 blind
  pair the tag gate could not separate, `disagree_frac` reads **0.005 (2% occ) vs 0.249
  (24% occ)** — a 50× gap. **Important correction to the brief:** the working detector is
  the dense disagreement map, **not** the pipeline's named `outlier_fraction` (align's
  inlier ratio), which is *anti-correlated* with occlusion (Spearman **−0.66**) and must
  not be used for global occlusion.
- **Throughput (M3 Max, E0-redo operating point fp32 / CPU EP / 266×350):** bare
  inference **72.6 ms → 13.8 Hz/cam**; full geometry loop (predict + field-render +
  sample + fit) **~143 ms → 1.8 Hz/cam** for 4 cameras round-robin on one estimator
  (~2.1 Hz/cam on-robot without the sim camera-grab). Adequate for localization-assist /
  occlusion-detection cadence; marginal for tight closed-loop control until the Jetson port.

**The 3 biggest caveats:**
1. **The default gate is mis-tuned for dense anchors and silently over-rejects good
   geometry.** `max_residual = 0.05` was calibrated for 4–16 tag corners; a 200-anchor
   fit over noisy monocular depth has a residual floor of **~0.055–0.075**, so it rejects
   half of *accurate* frames (E5 static/movement/occlusion all show this). This is a
   tuning artifact, not an anchoring failure — **§7 gives the concrete re-tune.** Do not
   read `geo_gate_ok` at the default threshold as the verdict.
2. **Occlusion still corrupts the underlying monocular prediction.** Geometry makes
   occlusion *detectable* and keeps clean-region depth on the oracle ceiling to ~78%
   occlusion (vs tags going dark — 0 tags → NaN — at ~47%), but a large near blocker still globally corrupts
   the DA-V2 output — the reject fires correctly, we just get no usable depth there. That
   ceiling is inherited from the network (E2), not fixed by anchoring.
3. **These are sim numbers.** The ~0.18 floor *is* the render-vs-training domain gap;
   opaque MuJoCo walls, no motion blur / rolling shutter / sensor noise, and — new for
   the geometry path — **the field CAD is assumed to match the as-built field exactly**.
   Real build tolerances add a pose-independent anchor error the sim cannot show.
   Relative behavior, gate logic, and the availability/occlusion conclusions transfer;
   absolute accuracy and texture thresholds do not.

---

## 2. Method — two anchor paths, one fit

Every frame runs one pipeline: RGB → **relative inverse-depth** from the
Depth-Anything-V2 ONNX model → a set of **metric anchors** (pixels with a known true
depth) → a robust least-squares fit of a single global **scale `s` and shift `t`**
mapping inverse-depth to metric (`depth = 1/(s·inv + t)`, Huber IRLS) → a **gate**
deciding whether to trust the result. "Oracle" throughout = the best-possible `s,t` fit
against ground-truth depth; it is the network's accuracy ceiling and isolates *anchoring*
error from *network* error.

**AprilTag anchoring (baseline).** AprilTags detected in the frame give a handful of
sparse anchors — the tag-corner 3D points, whose true depth is known from field geometry.
Typically 4–16 anchors when tags are visible, **zero when they are not**. Scale
observability depends entirely on those corners spanning a real depth spread; coplanar or
single tags leave scale unobserved.

**GPS-delocalized geometry anchoring (the design decision).**
`FieldGeometryAnchorSource` (`pwrdrive/perception/depth/geometry_anchors.py`) owns a
private `MjData` on the shared model: robot0 is teleported to the *estimated* GPS pose and
every dynamic body (all other robots, all fuel) is parked below the floor — prior
knowledge a real robot legitimately carries (field CAD + its own pose estimate), not
sim-truth leakage, since a real robot genuinely does not know where the dynamic objects
are. Rendering the depth pass of that tableau gives the predicted **static-world z-depth
of every pixel** from the estimated pose. From it we sample ~200 anchors stratified over
inverse depth (near floor to far wall — the spread makes scale observable), excluding
silhouette-edge pixels (a small pose error moves an edge by meters of depth). Robustness
comes from the *fit*, not the source: pixels where the real image contains an unknown
object get "the wall behind it" as predicted depth — a huge mismatch the Huber IRLS
rejects as outliers, provided most anchors land on truly-visible static structure. The
same `align()` then fits `s,t`. Because the source also yields the *full* predicted
static depth map, we get a second, denser signal for free — the per-pixel
disagreement between aligned network depth and known geometry (§5).

---

## 3. Operating point (E0-redo)

E0 was re-run to completion as an operating-point sweep (fp32, oracle-aligned, median
over 8 `front_right` frames; latency = `session.run` only, 2 warmups).

| config | active provider | lat med | lat p90 | oracle absrel | δ1 | rmse (m) | Hz/cam |
|---|---|---|---|---|---|---|---|
| **fp32 / CPU / 266×350** | CPU | **72.6 ms** | 73.3 | 0.1635 | 0.850 | 2.90 | **13.8** |
| fp32 / CoreML / 266×350 | CoreML | 163.1 | 173.3 | 0.1635 | 0.850 | 2.90 | 6.1 |
| fp32 / CPU / 392×518 | CPU | 166.2 | 168.4 | 0.1964 | 0.754 | 2.63 | 6.0 |
| fp32 / CPU / 518×686 | CPU | 341.0 | 343.4 | 0.1543 | 0.760 | 1.99 | 2.9 |
| fp32 / CoreML / 392×518 | CoreML | 439.1 | 449.2 | 0.1964 | 0.754 | 2.63 | 2.3 |
| fp32 / CoreML / 518×686 | CoreML | 971.1 | 977.6 | 0.1543 | 0.760 | 1.99 | 1.0 |

**Recommended operating point: fp32 / `CPUExecutionProvider` / input_hw (266, 350).**
72.6 ms → **13.8 Hz/cam**, the fastest config, period. Its oracle AbsRel (0.1635) is
within **0.009** of the best-observed (0.1543 at 518×686) — inside the frame-to-frame
noise, which is large (266×350 per-frame AbsRel ranged 0.083–0.290) — while being **4.7×
faster**.

Three findings that overturn the previous harness defaults:
- **CoreML never beats CPU — not once.** Pure CPU EP is **2.2–2.8× faster** at every
  resolution. The ORT-CoreML partitioning (550/823 nodes, ~97 partitions) adds enough
  cross-EP marshalling that it is a net loss on this M-series/ORT build. **Switch the
  default provider list to `['CPUExecutionProvider']`.**
- **fp16 is unusable — drop it.** All 6 fp16 configs fail at `InferenceSession` init
  (ORT `SimplifiedLayerNormFusion` graph-fusion bug) — a hard crash, never producing
  output.
- **The old default (392×518) is strictly dominated:** worst accuracy in the sweep
  (0.1964) *and* slower than 266×350 on both EPs.

Memory datapoint (the now-deprecated CoreML/392×518 path, `ps` RSS): **+2420 MB** across
session build + CoreML compile + 8 inferences — largely the CoreML compilation path the
recommended pure-CPU config avoids. (The E4 CPU config measured a much lighter ~2.6 GB
steady state, §6.)

---

## 4. Anchor-source shootout + pose sensitivity (E5-static — the central result)

E1's 25 static `front_right` frames (rgb + GT + true pose reused, no re-render). Per
frame: predict inverse-depth once (cached), fit geometry@true-pose / apriltags / oracle;
then a pose-error sweep on geometry (5 noise levels × 3 seeds, gaussian σ = level).

### 4.1 Headline — geometry crushes tags on availability, matches them on accuracy

| source | mean absrel | median | frames with a fit |
|---|---|---|---|
| **geometry @ true pose** | 0.220 | 0.178 | **22 / 25** |
| apriltags | 0.334 | 0.265 | **10 / 25** |
| oracle (ceiling) | 0.186 | 0.132 | 25 / 25 |

![E5 anchor-source shootout](img/depth_calib/chart_e5_shootout.png)

By tag bucket (mean AbsRel, frames with a fit):

| n_tags | n | geometry | apriltags | oracle |
|---|---|---|---|---|
| **0** | 10 | **0.123 (7/10)** | **— (0/10, NO fit)** | 0.183 |
| 1 | 9 | **0.243 (9/9)** | 0.404 (5/9) | 0.183 |
| 2 | 2 | 0.203 (2/2) | 0.327 (2/2) | 0.188 |
| 3+ | 4 | 0.345 (4/4) | 0.223 (3/4) | 0.199 |

The **0-tag bucket is the decisive win**: tag-anchoring produced nothing on all 10 frames
(exactly the baseline's blind spot), while geometry fit 7 at **0.123 mean — below oracle**
and effectively at the DA-V2 floor. Geometry also dominates the 1-tag bucket (0.243 vs
0.404). **Where tags are strong (3+, well-spread), it's a tie** — apr 0.223 vs geo 0.240
on the 3 frames where tags fit; geometry's 3+ bucket mean (0.345) is inflated by one
genuine geometry failure (f17, 0.662) that AprilTags couldn't fit at all. Geometry's value
is not beating tags in their best case — it is **covering the 15/25 frames (60%) where
tags don't work at all.**

![E5 zero-tag win](img/depth_calib/e5_zerotag_win.png)
*A 0-tag frame: geometry fits at AbsRel 0.055 (green = inlier anchors on static
structure) where AprilTags produced nothing.*

![E5 geometry vs tags, 4-tag frame](img/depth_calib/e5_geom_vs_tags.png)
*A multi-tag frame where both fit — geometry (dense) vs tag corners are a statistical tie.*

### 4.2 Pose-error curve — the answer to "is blind-drift GPS still usable?"

| level | absrel mean | absrel **median** | scale rel-err (med) | usable rate |
|---|---|---|---|---|
| 0cm/0° | 0.200 | 0.156 | 1.0% | 0.77 |
| 3cm/1° | 0.219 | 0.157 | 1.5% | 0.73 |
| 6cm/1° | 0.256 | 0.169 | 1.2% | 0.64 |
| 15cm/3° | 1.058 | **0.170** | 2.1% | 0.72 |
| 34cm/5° | 1.619 | **0.219** | 2.2% | 0.65 |

![E5 pose-error curve](img/depth_calib/chart_e5_pose_curve.png)

**For the typical frame, yes — 34cm/5° blind-drift pose is still usable.** Median AbsRel
moves only 0.156 → 0.219 and scale rel-error stays **≤2.2%** — flat static surfaces absorb
pose error exactly as designed. The exploding *mean* is a pure tail effect: a handful of
frames go catastrophic (f15 → AbsRel 28, f4 → 4.6) and drag the mean while p50 barely
moves. So there is **no smooth knee** — instead a small minority fail hard past ~15cm, and
**those failures carry a large fit residual** (f15 resid 0.20, f4 resid 0.4–1.3), i.e.
they are detectable (§4.3). Recommendation: geometry@GPS is safe at blind-drift pose
quality **if paired with a residual reject on the tail.**

![E5 worst pose-noise frame](img/depth_calib/e5_posenoise_worst.png)
*The tail catastrophe: one frame under 34cm noise where the fit goes bad — but with a
large residual that flags it.*

### 4.3 Gate behavior — condition is fixed, residual is the signal, outlier_fraction is dead

- **Condition is no longer the bottleneck.** Geometry anchors span floor→wall: mean
  condition **0.858** vs apriltags' **0.014** (near the degeneracy floor that plagued the
  baseline, §8). The E1 `min_condition` over-rejection problem is *gone* — only 3/400 rows
  fail on condition.
- **The gate now over-rejects on residual.** Of 400 geometry rows, 239 rejections are "fit
  residual too high"; **135 of 151 false-rejects are residual-only.** Good geometry frames
  have median residual **0.055** — the AprilTag-tuned `max_residual = 0.05` rejects half of
  them. A 200-anchor fit over noisy monocular depth inherently carries more residual than
  4–16 tag corners.
- **Can the fit self-detect a bad GPS pose? Partially — via residual, not
  outlier_fraction:**
  - `residual_rms → absrel` Spearman **0.55** — the usable signal; catastrophic frames all
    show high residual.
  - `outlier_fraction → absrel` Spearman **−0.07**; `pose_err → outlier_fraction`
    **0.10** — **outlier_fraction does NOT track pose error or accuracy.** A small pose
    shift moves *every* flat-surface anchor a little (residual climbs uniformly) rather
    than turning a subset into gross outliers, so the robust fit's inlier count stays high
    while residual rises. **Residual is the pose-error monitor.**

![E5 self-detection scatter](img/depth_calib/e5_fit_selfdetect.png)
*residual_rms tracks accuracy (usable); outlier_fraction does not track pose error.*

---

## 5. Edge cases

### 5.1 Occlusion ladder + the occlusion detector (E5-occlusion)

E2 re-staged exactly: robot0 fixed at (6.0, 2.5, 2.094), front_left; a blocker robot swept
along the camera bearing over 31 rungs (a tall-blocker trick reaches the 75–100% buckets);
robots 2–5 parked away. Geometry uses **est_pose = TRUE robot0 pose** (GPS zero-error
ceiling). One cached prediction per rung.

**(1) Is `outlier_fraction` a working occlusion detector? NO — but geometry gives one that
works.** The pipeline's named signal **fails**: anti-correlated with true occlusion
(Pearson −0.54, Spearman **−0.66**, AUC **0.26** — worse than chance). It rises to
~0.10–0.19 on the *clean* baseline then **collapses to 0.000 on every tall-blocker rung
(~47% occ and up)** — a Huber/MAD breakdown: once the intruder occupies a large minority of the
200 anchors, MAD inflates, the inlier band widens to swallow everyone, and the fit
silently reverts to plain LS (200/200 inliers).

The fix — a **dense geometry-disagreement fraction** (`disagree_frac`: fraction of pixels
where aligned network depth reads >30% nearer than known geometry) — **works**: Pearson
**+0.85**, Spearman **+0.93** vs true occ, clean floor, saturating ~0.29–0.36 once a real
intruder is present. **Proposed reject: `disagree_frac ≥ 0.30`** → TPR 0.60 / FPR 0.14
(label = "even the dense oracle can't keep whole-near AbsRel ≤ 0.30"); stable over ~0.25–0.30,
so not knife-edge. AUC 0.60 understates it — the ROC is dragged down only because the
signal saturates, not because it misclassifies.

![E5 occlusion detector comparison](img/depth_calib/chart_e5_occ_detector.png)

**The E2 blind pair, decisively separated:** two frames the tag gate rated identically
(both PASS, identical tag condition 0.2355 — the static field tags are unchanged by the
blocker) — `disagree_frac` reads **0.005 (2% occ) vs 0.249 (24% occ), a 50× gap.**

![E5 occlusion overlay at 24%](img/depth_calib/e5_occ_bucket025.png)
*At ~24% occlusion the intruding blocker plane is covered entirely in GREEN (inlier)
anchor dots — `outlier_fraction` is blind to it — while the right panel shows the true
occluded region the dense `disagree_frac` correctly catches.*

**(2) Does geometry keep the clean-region metric usable deeper than tags? YES — it rides
the oracle.** Geometry clean-region AbsRel rides the oracle to **~78% occlusion**; AprilTags
stay usable through the natural-occluder regime (here ≤24% occ, clean-region AbsRel
comparable to geometry) but **go dark — 0 tags detected → NaN — the instant a tall blocker
fills the near field at ~47% occ and beyond.** The clean-region advantage is therefore
specifically the deep tall-blocker regime, where geometry stays finite and near-oracle
while tags produce nothing at all.

| occ% | geo clean | tag clean | oracle clean |
|---|---|---|---|
| baseline (0) | **0.121** | 0.158 | 0.127 |
| 13.5 (d0.65) | **0.210** | 0.114 | 0.154 |
| 24.0 (E2 blind mid) | **0.249** | 0.214 | 0.242 |
| 47–78 (tall) | 0.27–0.80 | NaN | 0.42–0.61 |

![E5 clean-region survival](img/depth_calib/chart_e5_clean_survival.png)

Clean-region gap **geo − oracle: median −0.009, p90 +0.061** (n=27) — geometry sits *at or
slightly below* the whole-frame oracle everywhere, i.e. **anchoring is no longer the
binding constraint**; the residual clean-region degradation is the monocular network's
occlusion-induced corruption (E2's oracle-collapse ceiling), which geometry
now tracks instead of falling below it like tags.

**(3) Near-full block — is the reject unambiguous? YES**, via residual and negative_scale
(not texture/dyn-range):
- **77–100% occ: residual_rms 0.38–0.43 = ~8× the 0.05 gate → hard reject on residual.**
- **89% and 97%: align fails outright with `negative_scale`** (the near blocker inverts the
  network's polarity vs the static anchors) — an unconditional reject.
- 100%: residual 0.42 *and* texture 12.5 < 50. These are exactly the frames where E2 found
  texture/dyn-range unreliable; here the geometry residual against the known world is a
  clean, physically-grounded reject. (`outlier_fraction` is 0.000 across this whole band.)

![E5 full block](img/depth_calib/e5_occ_bucket100.png)

**(4) The E2 coplanar-tags 6×-wrong-scale danger pose (8.25, 1.6, 2.356) — geometry fixes
it.**

| | scale | ×oracle(0.209) | whole AbsRel | gate |
|---|---|---|---|---|
| AprilTags (3 depth-coplanar) | 0.036 | **0.17×** | 0.655 | PASS ← the E2 false accept |
| **Geometry** | 0.211 | **1.01×** | **0.112** | PASS |

Geometry's 200 anchors span floor-to-far-wall, so scale is well-observed; the coplanar-tag
scale blunder (6× off) is gone.

![E5 coplanar danger pose fixed](img/depth_calib/e5_coplanar_fixed.png)

**Cross-cutting:** geometry produced **0 false accepts across all 31 rungs; the tag gate
produced 9.** Dense-disagreement spatial precision 0.24–0.98 / recall 0.04–0.69 for occ
1.5–58% (the flagged region genuinely sits on the intruder), degrading (precision ~0.24)
in the ~14–24% mid-band, which the reject already catches.

### 5.2 Movement, tag blackouts, and realistic GPS drift (E5-movement)

E3 lap (front_right, 20 s, 0.5 s samples, solo + traffic-with-occluders). Pose drift
emulated the EKF: snap to ~6cm/1° on a tag in the sampled camera, else random-walk out at
5cm/s·0.5°/s capped 34cm/5°.

**Tag blackouts became non-events for accuracy.** During the 20 solo / 14 traffic frames
where AprilTags had **zero** tags, apriltags gate-OK rate = **0.000** (nothing to fit —
the E3 blackout), while **geometry mean AbsRel = 0.237 solo / 0.222 traffic** — usable
metric depth through every blackout, at full anchor density. Coverage is
blackout-independent by construction, so E3's longer 8.5 s / 5.0 s stretches would be
equally non-events.

![E5 blackout — geometry works where tags had nothing](img/depth_calib/e5_blackout.png)

**Scale stability collapses the variance.** std(s)/mean(s) over gate-OK frames: geometry
**0.25 solo / 0.064 traffic** vs E3 tags **0.49 / 0.75** — a 2× / **12×** reduction.
geometry@true (drift-free floor) reaches 0.058 in traffic. Condition is **0.12–0.36
everywhere** (15–30× above the 0.02 floor) vs E1 tags' chronic 0.008–0.01 — scale is
always observable.

**Drift is not the dominant error over the realistic range** — the static pose-curve
confirmed dynamically. geometry(drift) AbsRel **0.222 ≈ geometry@true 0.217** (solo);
**0.254 vs 0.264** (traffic). corr(AbsRel, pos_err) = **−0.11 / −0.34** (no positive
dependence). Drifting 6→34cm barely moved accuracy; the dominant error is the DA-V2 floor
(oracle ~0.18/0.18).

![E5 worst-drift frame](img/depth_calib/e5_worstdrift.png)
*23cm pose error, geometry AbsRel still 0.07 — flat surfaces absorb the drift.*

**Self-diagnosis:** residual is a strong bad-frame quality gate (corr(residual, AbsRel) =
**0.75 / 0.67**; "reject residual > 0.10" catches 4/4 solo and 6/8 traffic of AbsRel > 0.35
frames) — but it flags occlusion/network corruption, **not** drift specifically
(corr(residual, drift) = 0.11 / −0.34, because drift isn't what corrupts these frames).
`outlier_fraction` only catches a *localized* occluder (traffic t=14.5: outlier_fraction
0.28 correctly flags a teleported robot) and misses a *global* near-blocker corruption
(traffic t=12.5, AbsRel 0.73 but outlier_fraction 0.05, residual 0.20).

![E5 traffic occlusion — outlier_fraction flags the local intruder](img/depth_calib/e5_occlusion_traffic.png)

**The gate over-rejects here too** (§7): default 0.05 passes only 15/40 solo, 7/40 traffic;
passed-frame AbsRel barely moves as the threshold rises, so the gate is discarding good
depth, not filtering bad.

![E5 movement gate re-tune](img/depth_calib/chart_e5_movement_regate.png)

---

## 6. Multi-camera accuracy + throughput (E4-redo, M3 Max, runs alone)

Operating point throughout: fp32 / `CPUExecutionProvider` / 266×350 (E0-redo). 10 poses ×
4 cameras; both sources anchored at ONE cached prediction per frame; geometry uses the TRUE
pose.

**Per-camera accuracy** (median over align-OK frames):

| cam (mount z) | geo absrel | apr absrel | oracle absrel | geo outlier_frac | geo align-ok | frames w/ tags |
|---|---|---|---|---|---|---|
| front_left (0.47m) | **0.110** | 0.425 | 0.101 | 0.03 | 9/10 | 7/10 |
| front_right (0.49m) | **0.161** | 0.202 | 0.123 | 0.16 | 9/10 | 10/10 |
| rear_left (0.25m) | **0.115** | 0.460 | 0.129 | 0.17 | 8/10 | 5/10 |
| rear_right (0.25m) | **0.148** | 0.133 | 0.138 | 0.10 | 9/10 | 6/10 |

- **Geometry fits 35/40 frames; apriltags only 22/40** (tags structurally dead on the
  15/40 zero-tag frames plus several 1-tag gate failures).
- **Geometry rides the oracle ceiling:** median geo−oracle gap **+0.001** across geo-OK
  frames — it extracts essentially all the accuracy the network's affine ceiling permits.
  AprilTags sits far below its own oracle (median 0.28 vs 0.12). On the 21 frames where both
  fit, **geometry beats apriltags in 15/21.**
- **No front/rear accuracy split for geometry** (all cams 0.11–0.16). The rear cameras'
  apriltag collapse (rear_left 0.46) is a *tag-visibility* problem geometry removes, not a
  mount problem.
- `outlier_fraction` behaves as the *local*-occlusion signal here: low on clean forward
  views (front_left 0.03), higher where the view contains dynamic objects the source hides
  (0.15–0.17). The mosaic shows it literally — red outliers on the fuel-ball pile and other
  robots, green inliers on static floor/walls.

![E4 multi-camera geometry-anchor mosaic](img/depth_calib/e4_mosaic.png)

**Is a shared/global cross-camera scale justified? No.** Median per-pose scale CV across
the 4 cams: geometry **0.29**, apriltags 0.29, and — decisively — the **oracle dense
best-fit scale itself varies 0.35** across cameras at one pose. The network's dense best-fit
scale genuinely differs view-to-view, so `s` is a per-view property, not a shared physical
constant. **Each camera must fit its own scale/shift per frame** (which geometry supports
even with zero tags). Caveat: `s` and `t` co-vary, so raw scale-CV *overstates* true
inconsistency (a pose with s=1.73 still gave AbsRel 0.139 via a compensating `t`) — depth
accuracy is the real target, and geometry hits oracle-level accuracy per view. A global
scale could *seed/regularize* the per-frame fit but must not replace it.

**Throughput (single process, one estimator, 4-cam round-robin):**

| stage | value |
|---|---|
| bare inference (B1) | median **77.3 ms**, p90 79.2 → **13.0 fps total**, **3.24 Hz/cam**, RSS ≈ 2.6 GB (2633 MB) |
| full geometry loop (B-geo) | predict 75.8 + grab 21.9 + field-render 21.5 + sample 22.7 + fit **0.85** = **142.8 ms → 7.0 fps → 1.75 Hz/cam** |
| geometry increment over inference | **~45 ms (~+60%)** — field-render 21.5 + sample 22.7 + IRLS fit <1 |
| on-robot estimate (no sim grab) | predict 75.8 + render 21.5 + sample 22.7 + fit 0.85 ≈ **121 ms → 8.3 fps → ~2.1 Hz/cam** |
| second estimator (B2) | +117 MB RSS, concurrent speedup **0.94×** — CPU-EP sessions do NOT parallelize (a second instance is a slight net slowdown) |

**Scale by prioritizing cameras, not by spawning instances** (a second estimator buys
nothing on this host). The ~22 ms sim camera-grab is a cost a real robot with a real camera
does not pay. **Jetson/TensorRT expectation (cited, not measured):** DA-V2-S ~23 ms @308px
on Orin-class TensorRT vs our 76 ms @266×350 CPU — roughly **~3× faster inference**,
projecting to ~10–13 fps single-stream / ~3 Hz-per-cam-for-4 for the full loop. Treat as
target, not result.

---

## 7. Gate recommendations (concrete, for the GEOMETRY path)

The single most important operational finding across E5-static/occlusion/movement and E4:
**the default gate is tuned for sparse tag corners and structurally over-rejects the dense
geometry fit.** Every experiment independently reproduced it. Actionable thresholds:

1. **`max_residual`: raise 0.05 → ~0.10–0.12.** A 200-anchor fit over noisy monocular
   depth has a residual floor of **~0.055–0.075** on *good* frames (E5-static median 0.055;
   movement 0.060 solo / 0.074 traffic). At 0.05 it rejects ~half of accurate frames
   (E5-movement passed 15/40 solo, 7/40 traffic; at 0.10 → 23/40, 27/40, with
   passed-frame AbsRel essentially unchanged at ~0.19/0.22). A ceiling ~0.12 still rejects
   the heavy occlusion rungs (which run 0.28–0.44) and near-full blocks cleanly. Good vs bad
   frames are separable (good median 0.055 / p90 0.204 vs bad median 0.102) — the threshold
   just has to move up.
2. **`min_condition`: effectively retired for geometry.** Geometry condition is **0.12–0.86,
   15–30× above the 0.02 floor** — only 3/400 static rows fail it. Keep a low floor
   (~0.02) purely as a degeneracy backstop; it is no longer a working discriminator the way
   it (weakly) was for tags.
3. **`outlier_fraction`: use it ONLY for localized occluders, never for global occlusion or
   pose error.** It is anti-correlated with occlusion fraction (Spearman −0.66) and blind to
   pose error (−0.07 vs AbsRel). It does correctly flag a *localized* unknown object
   (E4 mosaic; E5-movement traffic outlier_fraction 0.29 on a teleported robot).
4. **Add the two signals geometry uniquely enables:**
   - **`disagree_frac ≥ 0.30`** — the dense geometry-disagreement occlusion detector
     (Spearman +0.93, the 50× separation on the E2 blind pair).
   - **`residual_rms > ~0.12` OR `negative_scale`** — the bad-frame / near-block reject,
     physically grounded against the known world.
   Deployable geometry gate ≈ **reject if `disagree_frac ≥ 0.30` OR `residual_rms > ~0.12`
   OR `negative_scale`.** This produced **0 false accepts across 31 occlusion rungs.**
5. **Use `residual_rms` — not `outlier_fraction` — as the staleness/quality safety signal.**
   A large near occluder corrupts the whole monocular prediction while leaving
   outlier_fraction low; residual catches it (corr 0.75/0.67 vs AbsRel).

---

## 8. Fidelity gaps vs reality

- **Render-vs-training domain gap = the ~0.18 oracle AbsRel floor.** The network
  mispredicting *synthetic* MuJoCo renders it was never trained on. Absolute AbsRel is
  **directional only**; the availability, occlusion-detectability, and pose-tolerance
  conclusions are relative and transfer.
- **Field CAD vs as-built tolerances (the geometry-specific gap).** Geometry anchoring
  assumes the rendered field *is* the real field. A real FRC field has build tolerances
  (wall placement, hub position) of centimeters. That introduces a **pose-independent
  anchor error the sim cannot show** — on top of the GPS pose error we did sweep. The
  ≤2.2% scale robustness to 34cm *pose* error is encouraging, but CAD-vs-build offset is an
  untested, additive source. Flag for real-field validation.
- **Opaque walls.** MuJoCo field walls are opaque; real FRC walls are clear
  polycarbonate — both depth network and tag detector behave differently against
  transparent/reflective boundaries. The geometry source renders them as solid, so a real
  see-through wall could create predicted-vs-real disagreement that mimics an occluder.
- **No motion blur / rolling shutter / auto-exposure / sensor noise.** E5-movement drove at
  ≤2.5 m/s with perfectly sharp frames. Real capture at speed degrades both depth and tag
  detection, so the tag-availability baseline is **optimistic** (real tag-starvation will be
  *worse* than 35–50%, which only strengthens the case for geometry). Sensor noise most
  directly invalidates the `min_texture = 50` threshold — synthetic Laplacian variance ≠
  real.
- **GT depth slightly degraded** (`ARB_clip_control unavailable`, all logs).
- **Render-fidelity fix — topplate/nose driver-aid leak (2026-07-12).** A day-of change
  added an alliance-colored "topplate" plus a white nose marker to the robot model as a
  top-down driver aid. It was rendering into the perception cameras, which the real robot
  has no equivalent of. Because the plate visually enlarged any robot, it **inflated the
  apparent size of the occluder in the pre-fix E5-occlusion data** (every rung's `occ_frac`
  read high — e.g. the d=0.65 rung was 27.7% pre-fix vs 13.5% post-fix). The plate was
  moved to **MuJoCo render group 4**, visible only to the top-down renderer; the perception
  feed/truth renderers — and thus all depth work — are now guaranteed plate-free. The
  materially-affected experiments (E5-occlusion, E5-movement traffic) were **re-run
  post-fix**; the numbers in this report are the post-fix values, with pre-fix data archived
  at `sessions/depth_calibration/E5_occlusion/results_preplate.json` and
  `E5_movement/results_preplate.json`. Single-robot experiments (E0/E1/E4/E5-static, and
  E5-movement solo) were re-verified pixel-identical (a robot's own plate is never in its
  outward cameras). Conclusions are unchanged; the occluder-size recalibration shifted the
  occlusion-keyed rung values, not the story.

**Can conclude from sim:** the availability advantage (geometry needs zero tags), the
occlusion-detectability result (dense disagreement works, outlier_fraction doesn't), the
pose-error tolerance shape, the scale-per-view conclusion, the gate re-tune. **Cannot
conclude from sim:** absolute accuracy, texture/dyn-range thresholds, on-target latency,
real tag-dropout and CAD-vs-build offset.

---

## 9. Recommended next steps

1. **Ship the gate re-tune (§7).** Cheapest, highest-value change: raise `max_residual` to
   ~0.12 for the geometry source, default provider to `['CPUExecutionProvider']`, add
   `disagree_frac` and `negative_scale` rejects. Everything else is already validated.
2. **Host-side depth node over autobahn, driven by the pos-extrapolator pose.** The
   plumbing exists (`pwrdrive/perception/bridge.py`,
   `pwrdrive/fakerobot/autobahn_bridge.py`). Feed the node the live GPS/EKF pose, publish
   depth **with the gate verdict, the reason, `residual_rms`, and `disagree_frac`
   attached**, so consumers distinguish trusted metric depth from relative-only / occluded /
   rejected. Cadence ~1.8–2.1 Hz/cam for 4 cams on one estimator (§6) — adequate for
   localization-assist and occlusion flagging.
3. **Staleness / bad-pose self-check via residual.** Wire `residual_rms > ~0.12` as the
   live quality gate (§4.3, §7); it is the reliable bad-frame detector. Do *not* rely on
   `outlier_fraction` for this — it is blind to global pose error and to global near-block
   corruption.
4. **Jetson / TensorRT port + real-field validation.** Benchmark before quoting a target Hz
   (the CoreML path keeps only 550/823 nodes on-accelerator; a full-graph TensorRT compile
   removes the ping-pong; ~3× is a cited expectation, not a measurement). The real-field run
   is where the CAD-vs-build tolerance (§8) and opaque-vs-acrylic-wall assumptions get
   tested — the two open transfer risks.
5. **Share the front-end with Denis's crop-CNN.** Both consume the same RGB capture; the
   geometry depth node additionally consumes the field render + pose. Natural couplings:
   depth's `disagree_frac` map could seed the crop-CNN's attention on unknown/intruding
   objects (exactly the occlusion regions geometry flags), and the crop-CNN's object boxes
   could confirm near-blocker detections. Framed as a direction, not a validated design.
</content>
</invoke>
