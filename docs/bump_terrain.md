# BUMP terrain — PROVISIONAL

**Nothing in this document is validated.** The team's practice field has no bump and no
trench. No log in `Logs/` contains a terrain interaction of any kind, so
`scripts/sim/replay.py` — which is what every other number in this simulator is answerable
to — cannot score a single number here. What follows is physics reasoning against the field
CAD plus the team lead's verbal account of what the real robot does. A community-field
session is the earliest any of it can be checked, and until then the whole subsystem should
be read at a different confidence from the drivetrain it sits on top of.

The drivetrain around it is measured: pooled yaw RMSE 0.322 rad/s against the Pigeon gyro
and 0.196 m/s on speed, over two logs. **Terrain numbers do not inherit that.**

Evidence generators: `uv run python scripts/sim/bump_census.py` (`--intake`, `--angled`) for
the grid, `scripts/sim/bump_probe.py` for a single crossing traced tick by tick with the
energy budget and the traction cap alongside it.
Acceptance tests: `tests/test_bump_terrain.py`, `tests/test_wheel_support.py`.

Cost of the whole subsystem, measured either side of it: replay pooled yaw RMSE 0.3225 →
0.3220 rad/s and speed 0.1955 → 0.1955 m/s (both logs, unchanged to three decimals — terrain
must not move flat-carpet driving, and does not); step rate 109.1 → 108.1 ticks/s at
6 robots / 504 balls, within run-to-run spread, with 13 rays per robot per tick removed and
one extra contact-force query per frame contact added.

---

## 1. Ground truth, such as it is

From the team lead (2026-08), verbatim where quoted:

* getting stuck on the bump is **"incredibly common"** in real matches;
* it **"slows the robot much more than is shown here"** — his estimate elsewhere is that a
  crossing costs roughly a second, and that drivers often take the trench instead;
* the robot **"kinda jumps"** on the way down, so some airtime is real;
* they cross with the intake at **MIDDLE or TOP**; **BOTTOM probably damages the intake**,
  especially the landing impact;
* the intake has been damaged **about once a competition**, and they cannot afford more —
  a replacement is not easy to make in the pit.

That last one is the only quantitative statement in the list, and it is a **rate**. It is
what the damage model is calibrated against.

---

## 2. Constants, and where each came from

| Constant | Value | Provenance |
|---|---|---|
| `model.BUMPER_CLEARANCE` | 0.06 m | **DERIVED** — 4765's 2026 frame underside; 3.5 mm below the 63.5 mm BUMPER ZONE floor the bumper's own bottom edge sits at. FRC frames run 50–75 mm. |
| `drivetrain._TREAD_TOUCH` | 0.002 m | **DERIVED** — the compiled model's own static wheel sag under m·g/4 is 1.77 mm (`model.WHEEL_SOLREF`), rounded. |
| `drivetrain._SUPPORT_TAPER` | 0.005 m | **ASSUMED** — tread + carpet pile. Only softens a 0/1 step; since the friction budget is measured it no longer sizes anything. |
| `RobotParams.bump_drag_mu` | 0.15 | **DERIVED (material pairing), NOT MEASURED** — dry aluminium/polycarbonate on HDPE runs μ 0.10–0.20; HDPE is in the field for that property, and is the standard FRC wear strip for the same reason. Against 0.35 for a frame plate on carpet (`tipped_drag_mu`). |
| `MechanismConfig.bump_strikes_to_destroy` | 6 | **VERBAL-REPORT + ASSUMED** — "about once a comp, and we can't afford more" over an ASSUMED handful of BOTTOM crossings per competition. This is the number one sentence from Adam replaces. |
| `MechanismConfig.bump_strike_j_ref` | 60 N·s | **DERIVED from this model** — the normal impulse one full-command crossing at BOTTOM delivers to the intake collider. Re-measure with `bump_census.py --intake` if the bump geometry or the intake envelope changes. |
| `sim._JACK_NZ` | 0.5 | **DERIVED** — the 45° ground/wall split, same as `drivetrain._MIN_GROUND_NZ`. A 15° ramp reads 0.966, a wall ~0. |
| BUMP geometry | see §2.1 | **CAD** — `assets/field/rebuilt_2026_v2.toml`, written by `scripts/gen_field_from_cad.py`. |
| `RobotParams.belly_drag_at_contact` | by field | True: the belly's drag acts where the belly touches. False: at the centre of mass, as in recordings made before. Unset: true on `rebuilt_2026_v2.toml`, false on `rebuilt_2026.toml`. |

Not a free parameter, and worth stating because it is the whole mechanism: a 60 mm
underside astride a 0.16542 m / 15° crest leaves the ramp **77.2 mm** below the frame at the
0.2921 m module offset. A wheel reaches 60 mm. **The real robot astride this crest is
high-centred by 17.2 mm.** That is CAD and frame geometry only.

### 2.1 The size of the bump

| | `rebuilt_2026_v2.toml`, and the CAD | manual §5.5, drawing GE-26100 | `rebuilt_2026.toml` |
|---|---|---|---|
| height | 165.4 mm | 6.51 in = 165.4 mm | 165.4 mm |
| depth, toe to toe | 1127.6 mm | 44.40 in = 1127.8 mm | 1334.7 mm |
| ramps | 15.0° | 15.0° | 15.0° |
| flat top | 8.2 mm | | 100 mm |
| lip at the toe | 15.4 mm | 0.61 in = 15.5 mm | none |
| width of the ramps | 1.856 m | 73.0 in = 1.854 m | 2.233 m |

In the old file the ramps are stretched until they meet the carpet, because the lip had been missed,
and the width comes from the ends of the bump's frame, which stand inside the HUB and the TRENCH. The
gap between HUB and TRENCH base was right (1.854 m); the bump ran 0.30 m into the one and 0.08 m
into the other, and its toes stood 7 cm out in front of both.

`rebuilt_2026.toml` is still the default, for old recordings and for drivers that learned its map.
§3 and §4 were measured on it, with the belly's drag at the centre of mass. §6 has the
crossings on the corrected bump.

---

## 3. Three things that were wrong, and were not tuning

### 3.1 The traction budget was inferred where it could be measured

The pitch/roll/tip merge gave the robot four wheel colliders at the module track and lifted
the bumper box 20 mm off the carpet. The in-flight wheel-support work had been written
against the geometry before that, and the two disagreed:

* the wheel-support rays probe from `robot_height/2` below the body centre, which the merge
  made the **wheel contact plane** rather than the frame underside. The 60 mm frame
  clearance they compared against therefore became 60 mm of *phantom reach*: a corner
  hanging 59 mm in the air read as fully loaded;
* the friction budget was μ·m·g·(fraction of corners the rays call down). Astride the crest
  the two grounded corners carry **34 N of a 559 N robot**, so the ray-derived one-half
  licensed eight times the grip those corners had. That is why the robot correctly detected
  the beached state and then drove out of it;
* the belly-line scan that inferred high-centring from penetration depth fired on any
  pitched robot — its line is 1.6× the wheelbase, so its ends dip below the carpet under 4°
  of nose-down — and zeroed all four corners against a wall.

The fix is that the wheel/frame load split is now **measured**: `_load_share` reads the
frame box's ground contacts alongside the wheels', and the budget is μ times what the wheels
carry, spread over the corners the rays say are down. On carpet the box has no ground
contact, the frame share is exactly 0, and every flat-carpet trajectory is bit-identical.
The belly scan is deleted.

**That fixed the load resting on the FRAME and left the load resting on NOTHING.** The
budget is sized by `_normal_force`, which floors at m·g·up_z for any contacted, level robot,
and the frame-share deduction cannot touch a robot whose frame share is 0 because nothing is
carrying it at all. Crossing the crest at full command the two mid contacts register
geometrically and carry **0.0 N**, `_load_share` therefore measures nothing, `_frame_share`
is 0, and the floor handed the robot the full **668 N** of traction budget — m·g of shove
applied at the contact patches of a body in free flight, which is a pitch moment as well as
a push. Measured on lane y = 2.4 at a 3.5 m/s command:

| x | measured wheel load | budget before | budget after |
|---|---|---|---|
| 4.828 | 252.9 N | 670.4 N | 303.4 N |
| 4.874 | 288.8 N | 670.9 N | 346.6 N |
| **4.920** | **0.0 N** | **668.3 N** | **0.0 N** |

The floor now also requires all four corners to have terrain in reach. Its job is the
settling case — a robot resting square on the carpet whose solver impulse has not built yet
— and that case is exactly "every wheel is down"; the airborne case has the same signature
(measured zero) and the opposite meaning. Flat carpet is still bit-identical, and
`test_the_mg_floor_does_not_license_traction_with_nothing_under_the_wheels` pins it.

### 3.2 The frame was plowing at the foot of every bump

20 mm of ground clearance is less than a 15° ramp rises in the 75 mm before the front wheels
reach it. The box therefore grounded out *at the toe*, lifting the robot off its own wheels
before it had climbed anything: measured, a 0.5 m/s approach beached at x = 3.886 — 77 mm
**short of the toe** — with all four corners reading full support and 80% of the weight on
the box. At the real 60 mm the underside only meets terrain once the wheels are genuinely
astride the crest.

Raising it also removed the launches (§4.4): the box was meeting the thin ramp plate at a
corner, which is where the solver was injecting energy.

### 3.3 Belly friction was charged at the carpet coefficient on an HDPE crest

`tipped_drag_mu = 0.35` is frame-on-carpet. Charging it to a robot bellied out on the BUMP
gives 196 N of Coulomb brake against the ~30 N its unloaded wheels can still make — which
welds a high-centred robot to the crest with no way off in any direction, including
backwards. The surrogate is now per-surface (`model.frame_drag_mu`).

---

## 4. What the model does now

Numbers are the 120-run census (5 lanes × 4 start offsets × 6 command speeds) unless stated.

### 4.1 A robot crosses at every wrist pose

87% of the grid crosses, and the figure is **identical at BOTTOM, MIDDLE and TOP** — the
wrist pose does not decide the outcome. Everything from a 1.0 m/s command up crosses 20/20;
only the 0.5 m/s crawl strands.

### 4.2 The diagnosis asked for: accessory draw or friction cap?

**Both, and neither was the main story.** Ablation on the lane that was failing
(`test_bump_crossing_full_speed_hub_side_edge`, y = 3.0), at the merge state:

| condition | final x |
|---|---|
| baseline, wrist MIDDLE | 5.478 m |
| accessory draw suppressed | 5.883 m |
| wheel-support friction cap suppressed | 6.864 m |
| both suppressed | 7.489 m |
| wrist pinned to BOTTOM (0 A) | 6.270 m |

So the friction cap cost ~1.0 m and the accessory draw ~0.4 m. But the lane itself was the
larger effect: at y = 3.0 the robot's box overlaps `hub_blue` (y ≥ 3.4376) by 19 mm and
**clips the hub corner at 3.0 m/s**, taking a 4.4 kN contact that drops it from 2.99 to
0.98 m/s before it reaches the ramp at all. It then had to climb from a near standstill, and
the test's commanded stop at tick 150 caught it mid-ramp at x = 5.15. On a clean lane the
same robot at MIDDLE crossed at full command throughout.

The accessory draw itself is **honest and was left alone**: 9.5 A at the MIDDLE hold is
measured (`PowerParams`, wrist hold current), and 50 mΩ of pack resistance turns it into
0.48 V of a 11.42 V bus — 4.2%, which is what a 4.2% weaker climb looks like. It is worth
recording that `pwrdrive/dynamics/power.py` already flags a known bias in the same
direction: it sums controller **output** currents as if they were battery current, and at
the wrist's documented 0.04 hold duty the true pack draw is far smaller. That bias makes the
model pessimistic, which is the transfer-safe side, and closing it needs a
`PowerDistribution.getTotalCurrent()` channel that does not exist yet. It is not the reason
the robot could not climb, and it was not touched.

The real reason was §3.2: the frame was plowing the ramp toe.

### 4.3 Crossing costs something, and the shape is the interesting part

2.00 m centred on the crest against 2.00 m of matched clear carpet, same command and runup:

| command | 2 m over the crest | matched flat | cost |
|---|---|---|---|
| 0.5 m/s | 6.11 s (4/20 cross) | 3.98 s | +2.13 s |
| 1.0 | 2.14 s | 2.00 s | +0.14 s |
| 1.6 | 1.34 s | 1.24 s | +0.10 s |
| 2.2 | 0.96 s | 0.90 s | +0.06 s |
| 2.8 | 0.84 s | 0.70 s | +0.14 s |
| 3.5 | 0.84 s | 0.58 s | **+0.26 s** |

Before the realism merges a full-command crossing cost **+0.060 s**, which is nothing. It is
now 4× that, and a full-command crossing loses a third of its speed at the crest.

**This is honestly short of the lead's "roughly a second", and the model does not pretend
otherwise.** The cost is not monotone in speed: a committed crossing pays a fixed toll,
while a cautious one pays with the whole approach — 2 m at a 1.0 m/s command takes 2.1 s
against 0.58 s at full command, and below that it strands. So "roughly a second" and
"drivers often take the trench instead" arrive through the *choice of speed*, not through a
penalty applied to a fast crossing.

What a fast crossing still does not pay for: contact dissipation. The shell is `condim=1`
and the far ramp is elastic in energy, so a robot with the momentum to reach the crest
coasts down the other side for free. Nothing models wheel scrub on the pitch transition, or
the inelastic toe impact beyond what the soft contact absorbs. **If the field session says a
committed crossing really does cost a second, this is where the missing 0.7 s is**, and it
should be added as measured dissipation rather than as a speed penalty.

### 4.4 Nothing launches

A prior census had **6% of straight crossings throwing the robot 1–3.9 m into the air with
|ω| up to 17.6 rad/s** — solver energy injection where the 20 mm bumper box met the thin
ramp plate at the toe. Over a 390-run grid, measured within 1.6 m of the crest:

* air above the crest ride height: median −0.029 m, p95 −0.011 m, **max −0.008 m**;
* |yaw rate| over the bump: p95 1.9 rad/s, **max 2.1** (was 17.6).

**That first metric cannot see a launch and should not be read as if it could.** It is body-
centre z against a fixed ride height, and a robot pitched 17° over the crest carries its
centre *below* that height while genuinely off the ground — the metric reports −0.008 m for
a robot in free flight. Re-measured on the honest question, "does the body have any contact
at all", over the same 120-run grid:

| | |
|---|---|
| crossings that leave the ground at all | **40%** (48/120) |
| airtime | median 0.000 s, p95 0.040 s, **max 0.040 s** |
| ballistic apex from the free-flight vertical velocity | **0.0000 m** at p95 and max |
| \|yaw rate\| | p95 1.80, max 2.02 rad/s |

So the launches really are gone — nothing in the grid rises by a measurable amount, against
1–3.9 m before — but the robot does briefly lose contact at the crest, for up to two ticks,
with no upward velocity. It is a coast, not a hop.

"Kinda jumps" is *under*-produced rather than over-produced. That is the safer error and it
is the one to revisit with real footage: a real crossing has a small hop on the descent and
this model has none.

### 4.5 High-centring is real, and it is geometry

A 0.5 m/s approach — the speed a driver uses when they are trying not to launch the frame —
grounds out on the crest at x = 4.608 with **90% of the robot's weight measured on the frame
box** and the wheels off the ramp. Three seconds of full forward command move it 5 mm.

On the old bump it is not a frozen state (on the new one it is, §6): reversing drives it off
(4.10 m back), and so does rocking at
0.5 Hz. Reversing works because it walks the CoM back off the pivot, which loads the rear
wheels, which buys the traction to keep going. Strafing alone does not free it.

Angled approaches were checked and are **not** worse: at ≥20° of yaw the crabbed footprint
gives a corner purchase earlier and a 0.5 m/s crossing succeeds where a square one strands.

### 4.6 A deployed intake fouls the bump

The BUMP is on the intake collision layer now. Measured over 15 crossings per pose:

| wrist | intake–bump contacts | peak normal force | damage per crossing |
|---|---|---|---|
| BOTTOM | 26–81 | 234–436 N | 0.167–0.207 |
| MIDDLE | 0 | — | 0 |
| TOP | 0 | — | 0 |

MIDDLE clears by dynamics, not by exemption: its CAD envelope bottoms at +0.145 m against a
0.165 m crest, so it fouls on *level* ground and clears only because the front wheels are up
the ramp and the pitch has lifted the arm by the time it is over the crest.

Damage is calibrated as a **rate**, per §1: four BOTTOM crossings leave the arm alive, six
write it off. Ordinary play — crossing at MIDDLE, leaning a deployed arm on a wall, driving
the field — costs exactly zero, and stays zero however long it lasts.

Two grading changes were needed to see any of it, both of which are corrections rather than
tuning:

* closing speed was read by projecting the **planar** velocity onto the renormalised
  in-plane contact normal, which reads a 15° ramp as a head-on hit at full ground speed and
  a flat landing as no hit at all. It is now the true 3D closing speed of the material point
  at the contact, including the angular term — the intake is 0.64 m ahead of the body, and
  pitching over a crest whips its tip down at more than a metre per second that the body
  centre never sees;
* even read correctly, a bump strike is a 0.34–0.68 m/s event however fast the robot is
  going, because the ramp is nearly parallel to the approach. A strike is not an impact, it
  is a **plow** — an 80:1 back-drivable arm levered up by a 57 kg robot, which is what puts
  the 74–125 A back-drive transients through the wrist (`intake_damage_and_trench.md` §3.4).
  Static geometry bearing on the arm through a near-vertical normal is graded on impulse; a
  wall or another robot loads it horizontally and stays on the closing-speed path.

No speed exponent was invented. The impulse saturates at every speed (135 N·s at a 1.0 m/s
command down to 60 at 3.5, because a slow plow grinds three times as long), so the model
says a BOTTOM crossing costs the same wherever you do it and only an *aborted* strike costs
less. The lead's "especially the landing impact" says fast should be worse; nothing measures
how much worse, and a guessed exponent is exactly what this calibration exists to avoid.

### 4.7 The wheels are charged the CARPET coefficient on the BUMP, and that was left alone

`wheel_cof = 1.2` is a carpet number — an untouched PathPlanner default, and every log it
was checked against is carpet — while the BUMP is the HDPE the field uses precisely because
it is slick. FRC tread on carpet runs μ ≈ 1.0–1.3 and the same tread on dry HDPE runs
≈ 0.4–0.6, so charging 1.2 on the ramps gives a robot roughly twice the climbing grip it
has. The obvious counterpart to `bump_drag_mu`, and the obvious candidate for the missing
crossing cost in §4.3.

**It was implemented, measured, and reverted.** Per-geom tread coefficient at 0.50 on the
BUMP, load-weighted across the wheels, so a robot with one axle on the ramp and one on
carpet gets the blend:

| | carpet μ on the BUMP (shipped) | HDPE μ = 0.50 |
|---|---|---|
| crossings that make it | 87% | 87% |
| cost at a 3.5 m/s command | +0.260 s | +0.260 s |
| cost at 1.0 m/s | +0.140 s | +0.200 s |
| minimum speed on the crest, full command | 2.063 m/s | 2.034 m/s |
| the y = 2.71 beach reversing off (§4.5, the pinned one) | frees, x 4.607 → 0.507 | **stuck, 4.551 → 4.541** |

Recovery was then swept only under the HDPE draw, 21 beached states over 5 lanes × 5
approach speeds: **1 escapes**, and the one that does had `frame_share` 0.000 — it stopped
short of the crest rather than high-centring on it. 40 s of 0.5 Hz rocking frees **0 of 4**
lanes. The shipped configuration was not swept the same way; what is pinned for it is the
single y = 2.71 case above.

It buys **nothing measurable** on the thing it was for — a committed crossing is not
traction-limited, because the wheels are barely loaded while the robot is going over — and
it converts high-centring from a force balance into an absorbing state. Escape needs
μ_wheel·N_wheel > μ_belly·N_belly, and beached the split is 30.9 N on the wheels against
528.3 N on the belly: 15 N of push against 79 N of Coulomb brake, which no plausible tread
coefficient closes. What actually frees the shipped model is *gravity* — the belly slides
back down the ramp — and the lower grip beaches the robot 56 mm earlier, in the flat pocket
where the ramp plate meets the crest cap, where there is no slope to slide down.

The physics of the ratio is not in doubt; the model is not yet good enough to carry it. It
should come back **together with** an escape mechanism, and the field session should settle
§5.4 first. Reverting it is recorded here rather than left as an off-by-default parameter
because a physics switch nobody turns on is worse than a documented measurement.

---

## 5. What a community-field session has to settle

In rough order of how much the model depends on it:

1. **What a crossing actually costs**, in seconds, at a known command speed — timed over a
   marked 2 m. §4.3 is 0.26 s against a verbal ~1 s and the gap is unexplained. One
   hypothesis has since been tested and rejected (§4.7: tread grip on HDPE changes it by
   0.00 s at full command), which narrows the remaining candidates to contact dissipation —
   the far ramp is elastic in energy and `condim=1` means no tangential loss anywhere, so a
   robot with the momentum to reach the crest is refunded its whole climb on the way down.
   That is where the missing ~0.7 s is, and it should be added as measured dissipation
   rather than as a speed penalty.
2. **How high the descent hop is**, from footage. The model produces none; the lead says it
   "kinda jumps". Measured honestly (§4.4) the robot does leave the ground on 40% of
   crossings, but with zero upward velocity — a two-tick coast, not a hop. If the hop is
   real the toe/crest contact is handing back energy it should be dissipating, which is the
   same defect as item 1.
3. **How often a crossing strands the robot**, and at what approach speed. The model's cliff
   is sharp — 0/20 at 0.5 m/s, 20/20 at 1.0 — and real experience will be messier.
4. **How a stranded robot gets off**, and how long it takes. On the old bump the model said reverse and
   0.5 Hz rocking work and strafing does not; `bump_drag_mu` is the constant that decides it
   and it is a materials-handbook number, not a measurement.
5. **How often the arm is really dragged over a bump**, which is the ASSUMED denominator in
   `bump_strikes_to_destroy`. One sentence from Adam replaces it and nothing else moves.
6. **Whether the frame underside is really 60 mm**, measured on the built robot with the
   battery in. The wheels hang 17 mm short of the ramps at 60 mm, and not at all from 77 mm up.

---

## 6. On the corrected bump

Same scenarios in MuJoCo on the old and the new bump, 2026-12. "Old" also had the belly's drag at
the centre of mass.

| | old | new |
|---|---|---|
| crossings at 0.5 m/s that stop on the crest | 24 of 48 | 33 of 48 |
| crossings at 1, 2 and 3 m/s that stop | 0 of 144 | 0 of 144 |
| seconds to cross at 1, 2 and 3 m/s | 2.19, 1.27, 1.01 | 2.26, 1.33, 1.07 |
| robots set down within 10 cm of the crest that no full command frees | 32 of 154 | 14 of 154 |
| robots shoved onto it that cannot leave | 0 of 48 | 0 of 48 |
| balls at 3 m/s that get over | 12 of 12 | 0 of 12 |
| balls let down on the crest that stay there | 24 of 24 | 0 of 24 |

A sharper crest reaches higher between the wheels, so more slow crossings stop: square and at 15° all
of them, at 30° half, at 45° one in eight. What the old top got wrong is where a robot can be stuck.
It held robots as far as 5 cm to either side of the middle. Now all 14 were set down on the middle
itself, and a square robot is free from about 2 cm off it.

A square crawl stops 14 mm short of the middle, inside that zone, and then neither reversing nor
rocking frees it, where on the old bump both did (§4.5). With `bump_drag_mu` at 0.10, the low end of
its range, a robot 10 mm short does come off, so this rests on a number nobody has measured.
The wheels' friction on the bump stays at 1.2 (§4.7): the only outside figure found, 0.31 for one
tread, is too weak a source to replace it.
