# REBUILT (2026 FRC) — Ground-Truth Game Facts

Single source of truth for the PWRDrive physics simulator. Extracted from the 2026
*FIRST AGE* / **REBUILT presented by Haas** Game Manual, version **TU22**, 166 pages ([PDF](https://firstfrc.blob.core.windows.net/frc2026/Manual/2026GameManual.pdf), from FIRST's [season materials](https://www.firstinspires.org/resources/library/frc/season-materials); not in this repo).
Every fact below cites the manual page it came from. Where the manual gives imperial
units, both original and metric are recorded (the manual itself usually provides both;
where it gives only one, the other is a direct conversion and is marked "(conv.)").

Conventions used in this file:
- "in" = inches, "cm"/"m" = manual-provided metric, "lb" = pounds, "kg" = manual-provided metric.
- Rule citations are the manual's rule numbers (e.g. G407) and page numbers.
- **NOT MODELED**: the sim does not simulate climbing mechanics, but the scoring/timing
  model for climbing is recorded here because it drives period timing and score totals.

---

## 1. Match Structure (p15, p39, p44, p36)

Total MATCH play time = **2 minutes 40 seconds (160 s)**. Glossary defines MATCH as
"the 2-minute and 40-second in which a ROBOT is enabled to play REBUILT" (p163).

Full MATCH cycle (wall-clock, not scored time): **7–10 minute cycles** consisting of
pre-MATCH setup, the 2:40 MATCH, and post-MATCH reset (p39).

### Periods and timers (Table 6-2, p44)

The FMS timer counts **down**. AUTO starts at 0:20 and counts to 0:00; TELEOP timer
then starts at 2:20 and counts to 0:00.

| Period | Timeframe | Duration | Timer values (countdown) |
|--------|-----------|----------|--------------------------|
| **AUTO** (Autonomous) | AUTO | 20 s | 0:20 → 0:00 |
| **TELEOP** | TRANSITION SHIFT | 10 s | 2:20 → 2:10 |
| TELEOP | SHIFT 1 | 25 s | 2:10 → 1:45 |
| TELEOP | SHIFT 2 | 25 s | 1:45 → 1:20 |
| TELEOP | SHIFT 3 | 25 s | 1:20 → 0:55 |
| TELEOP | SHIFT 4 | 25 s | 0:55 → 0:30 |
| TELEOP | END GAME | 30 s | 0:30 → 0:00 |

- AUTO = first **20 s** (p44). FMS blocks all DRIVER control during AUTO (p64, G-section intro).
- TELEOP = remaining **2:20 (140 s)** (p44). TELEOP is divided into: TRANSITION SHIFT (10s),
  four ALLIANCE SHIFTs (SHIFT 1–4, 25 s each = 100 s), and END GAME (30 s).
  10 + 100 + 30 = 140 s. ✓
- **Transition / pause between AUTO and TELEOP**: There is a **3-second delay between
  AUTO and TELEOP for scoring purposes** (p44). This is a scoring-assessment window, not
  a separate timed period — see §5 below. The TELEOP countdown displays 2:20 immediately.

### Audio cues (Table 5-4, p36) — timing markers
- MATCH start: timer 0:20 (AUTO) — "Cavalry Charge"
- AUTO ends: 0:00 (AUTO) — "Buzzer"
- TELEOP & TRANSITION begins: 2:20 — "3 Bells"
- ALLIANCE SHIFT starts at 2:10, 1:45, 1:20, 0:55 — "POWER UP – Linear Popping"
- END GAME begins: 0:30 — "Steam Whistle"
- MATCH end: 0:00 — "Buzzer"
- MATCH stopped: n/a — "Foghorn"

Note (p36): audio cues are a courtesy, NOT official markers; FIELD timers are authority.

---

## 2. Field (p18–21)

### Overall dimensions (p18, Glossary p163)
- FIELD is an approximately **317.7 in (~8.07 m) × 651.2 in (~16.54 m)** carpeted area,
  bounded by inward-facing surfaces of ALLIANCE WALLS, OUTPOSTS, TOWER WALLS, and guardrails.
- **317.7 in ≈ 8.07 m** is the short (width, wall-to-wall / scoring-table-to-far-side) axis.
- **651.2 in ≈ 16.54 m** is the long (alliance-to-alliance) axis.
- Surface: low-pile carpet, Shaw Floors Philadelphia Commercial Neyland II 20 "66561 Medallion" (p19).

### Coordinate / orientation conventions the manual uses
The manual does **not** define an explicit (x,y,z) coordinate origin. It orients the field
relative to:
- The **SCORING TABLE** side (long edge where refs/scorers sit) vs. non-scoring-table side (p18, p43).
- The **CENTER LINE**: a white line spanning the field **width** (the 317.7 in axis) that
  **bisects the NEUTRAL ZONE in half**, i.e. it separates the two alliances' halves (p21).
- Per-alliance "near / far" measured from that alliance's **ALLIANCE WALL**.
- AprilTags provide the metric ground-truth pose reference; 32 tags, IDs 1–32, 36h11
  family (p33). See §7 for AprilTag heights.

### Guardrails & gates (p19)
- Guardrails form the long edges of the FIELD. **20.0 in (50.8 cm)** tall transparent
  polycarbonate on aluminum extrusion.
- **4 gates** in the guardrail; gate passthrough when open is **38.0 in (96.5 cm)** wide.
  Gates are closed and shielded during the MATCH.

### Areas, Zones & Markings (p21, Figure 5-4; Glossary p161–165)
Default tape width is **2.0 in (5.1 cm)** gaffers tape (p20).

| Area/Zone | Dimensions | Notes | Page |
|-----------|-----------|-------|------|
| **ALLIANCE AREA** | ~360 in W × 134 in D (~9.14 m × 3.4 m), infinitely tall | Behind the ALLIANCE WALL; where DRIVE TEAM stands. Includes ALLIANCE WALL, OUTPOST, TOWER WALL, edge of carpet, ALLIANCE-colored tape perpendicular to DRIVER STATIONS | p21, p161 |
| **ALLIANCE ZONE** | 158.6 in D × 317.7 in L (~4.03 m × 8.07 m), infinitely tall | Per-alliance. Bounded by ALLIANCE WALL, TOWER WALL, guardrails. Surrounds an ALLIANCE TOWER and a DEPOT. Bounded by and **includes the ROBOT STARTING LINE**. | p21, p161 |
| **NEUTRAL ZONE** | 283 in D × 317.7 in L (7.19 m × 8.07 m), infinitely tall | Center of field. Formed by BUMPS, TRENCHES, HUBS, and guardrails. Surrounds and includes the CENTER LINE. Holds the central FUEL pile. | p21, p164 |
| **OUTPOST AREA** | 71.0 in W × 134 in D (1.8 m × 3.4 m), infinitely tall | Bounded by OUTPOST, edge of carpet, ALLIANCE + white tape. Where HUMAN PLAYERS stand. | p21, p164 |
| **CENTER LINE** | white line, spans FIELD width | Bisects NEUTRAL ZONE. | p21, p162 |
| **HUMAN STARTING LINE** | white line, spans ALLIANCE AREA up to OUTPOST AREA | Located 24.0 in (61.0 cm) from bottom square tube of ALLIANCE WALL to near edge of tape. | p21, p163 |
| **ROBOT STARTING LINE** | ALLIANCE-colored line spanning FIELD width | At edge of an ALLIANCE ZONE, in front of two BUMPS and an ALLIANCE HUB. Robots start here in AUTO. | p21, p165 |

**Dimensional cross-check**: ALLIANCE ZONE (158.6) + NEUTRAL ZONE (283) + ALLIANCE ZONE
(158.6) = 600.2 in along the long axis (< 651.2 total FIELD length; remainder is behind
the ROBOT STARTING LINEs / occupied by walls and out-of-field structure). The 317.7 in
figure recurs as the field **width** for every zone. No explicit "legal shooting zone" tape
line exists; shooting legality is defined by rule (ALLIANCE ZONE bumper position — see §6/G407).

---

## 3. Field Elements

All per-alliance counts (p18–19): **1 OUTPOST, 1 HUB, 1 TOWER per ALLIANCE; 2 DEPOTS
total (1 per alliance); 4 BUMPS; 4 TRENCHES.**

### HUB (p22–24) — the goal; per-alliance
- Two total (one per alliance). Each is a **47 in × 47 in (~1.19 m × 1.19 m)** rectangular
  prism with an extended opening at the top surface (p22, Glossary p163).
- Centered between two BUMPS, located **158.6 in (~4.03 m)** from its ALLIANCE WALL (p22, Fig 5-6).
- **Top opening is a hexagonal opening, 41.7 in (~1.06 m)** across into which ROBOTS deliver FUEL (p23, Fig 5-7).
- **Front edge of the opening is 72 in (~1.83 m) off the carpet** (p23) — this is the goal height for launched FUEL.
- **Does the HUB recirculate FUEL? YES.** FUEL processed through the HUB is distributed
  back into the NEUTRAL ZONE via **one of four exits** at the base of the HUB, facing the
  NEUTRAL ZONE (p23, Fig 5-8). Exits distribute FUEL **randomly** (p22). A net structure at
  the back prevents FUEL launched from most prohibited areas from entering the opening (p22).
- Scoring registered when FUEL "passes through the top opening of the HUB and through the
  sensor array" (p46, G6.5.1).
- HUB can be **active or inactive** (p44); only FUEL in an **active** HUB scores. See §5.

### BUMP (p25) — driven over
- **73.0 in (1.854 m) wide × 44.4 in (1.128 m) deep × 6.513 in (16.54 cm) tall** (p25, Glossary p161).
- On either side of the HUB; **ROBOTS drive over** them.
- Top surface = 0.5 in (1.27 cm) thick ALLIANCE-colored Orange-Peel-textured HDPE ramps at
  a **15-degree angle**, one ramp sloping toward NEUTRAL ZONE, the other toward ALLIANCE ZONE.

### TRENCH (p25) — driven under
- **65.65 in (1.668 m) wide × 47.0 in (1.194 m) deep × 40.25 in (1.022 m) tall** structure
  that **ROBOTS drive underneath** (p25, Glossary p166).
- Extends from guardrail to the BUMP on both sides of the FIELD.
- **Clearance underneath each TRENCH arm: 50.34 in (1.279 m) wide × 22.25 in (56.52 cm) tall** (p25).
  → This 22.25 in is the max robot height to pass under a TRENCH.
- TRENCH nearest scoring table holds electronics; the far TRENCH has a pivot arm (locked
  horizontal during MATCH; raised for post-match retrieval/reset).

### DEPOT (p26) — FUEL source; per-alliance (2 total)
- **42.0 in (1.07 m) wide × 27.0 in (68.6 cm) deep** structure along the ALLIANCE WALL (p26, Glossary p162).
- Made of 3.0 in (7.62 cm) wide, 1.0 in (2.54 cm) tall steel barriers; hook-fastener raises
  height to ~1.125 in (2.86 cm). A low bordered tray holding staged FUEL. Sits inside the ALLIANCE ZONE.
- Staged with **24 FUEL** each at match start (p42–43).

### TOWER (p26–27) — climbed (NOT MODELED mechanically); per-alliance
- **49.25 in (1.251 m) wide × 45.0 in (1.143 m) deep × 78.25 in (1.988 m) tall** (p27, Glossary p165).
  Integrated into each ALLIANCE WALL between DRIVER STATION 2 and DRIVER STATION 3.
- TOWER BASE: 39.0 in (99.06 cm) wide × 45.18 in (1.148 m) deep floor plate.
- UPRIGHTS: two, 72.1 in (1.831 m) tall, 1.5 in thick, 3.5 in deep; **32.25 in (81.92 cm) apart**.
- **Three RUNGS** (1-1/4 in Sch 40 pipe, 1.66 in / 4.216 cm OD), centered between uprights:
  - **LOW RUNG center: 27.0 in (68.58 cm) from floor**
  - **MID RUNG center: 45.0 in (114.3 cm) from floor**
  - **HIGH RUNG center: 63.0 in (1.6 m) from floor**
  - RUNGS are 18.0 in (45.72 cm) apart center-to-center.

### ALLIANCE WALL (p27–31)
- Separates ROBOTS from DRIVE TEAM. Consists of **3 DRIVER STATIONS, an OUTPOST, and a TOWER WALL** (p27).
- DRIVER STATION: 36.8 in (93.5 cm) tall diamond-plate base + 42 in (1.07 m) transparent sheet + top rail (p29).

### OUTPOST (p31–32) — FUEL entry point; 2 total (1 each end of field)
- Assembly through which HUMAN PLAYERS feed FUEL into the FIELD and ROBOTS deliver FUEL
  back to HUMAN PLAYERS. 2 OUTPOSTS, one at each end, connecting guardrail to ALLIANCE WALL (p31).
- Upper opening (human feed): **31.8 in (80.8 cm) wide × 7.0 in (17.8 cm) tall**, bottom of
  opening 28.1 in (71.4 cm) off floor.
- **CHUTE**: 15.0° sloped tunnel to the upper opening; holds ~**25 FUEL** at a time, retained
  by the CHUTE DOOR (HDPE arm, pivots ~90°, opened/closed by HUMAN PLAYER).
- Base opening (robot push-in): **32.0 in (81.3 cm) wide × 7.0 in (17.8 cm) tall**, bottom
  1.88 in (4.77 cm) off ground, split by a vertical 1.66 in OD pipe. Robots push FUEL into the CORRAL here.
- **CORRAL**: 8.13 in (20.6 cm) tall polycarbonate panels forming a **35.8 in (90.8 cm) wide ×
  37.6 in (95.5 cm) deep** floor area where FUEL can be stored.
- Reach-restriction tape: CORRAL tape near edge 12.7 in (32.3 cm) from OUTPOST field-facing
  wall; CHUTE tape near edge 12.9 in (32.8 cm) (p32).

---

## 4. Scoring Elements — FUEL (p32–33)

- Official name: **FUEL** (the only SCORING ELEMENT type in REBUILT) (p32).
- Shape: **sphere** — high-density foam ball. AndyMark part **am-5801** (p32).
- **Diameter: 5.91 in (15.0 cm)** (p32, Glossary p163).
- **Mass/weight: 0.448–0.500 lb (~0.203–0.227 kg)** (p33). (Range, not a single value.)
- Damaged/worn FUEL still counts as FUEL if it "still appears to look approximately like a
  FUEL"; small chunks do not count (p33).

### Total count & starting layout (p42–43, Fig 6-2)
- **Standard total staged per MATCH: 504 FUEL** (p43). (May increase up to **600** for District
  Championship / *FIRST* Championship events; extras go in the NEUTRAL ZONE — p43.)
- Staging breakdown (Fig 6-2, p42; list p43):
  - **24 FUEL in each DEPOT** (2 depots → 48). Layout may be non-uniform.
  - **24 FUEL in each OUTPOST CHUTE** (2 outposts → 48).
  - **Up to 8 FUEL preloaded per ROBOT** by its DRIVE TEAM, each fully supported by the robot
    (**up to 48 total** across 6 robots). Any not preloaded are instead staged in the NEUTRAL ZONE.
  - **Remaining FUEL in the NEUTRAL ZONE: 360 to 408** depending on how many were preloaded
    (48 + 48 + 48 + 360 = 504; if 0 preloaded → 408 in neutral zone). ±24 FUEL tolerance in
    the neutral-zone count is allowed (p43).
- NEUTRAL ZONE FUEL arrangement (p43, Fig 6-3): corralled within a bounding box **206.0 in
  (5.23 m) wide × 72.0 in (1.83 m) deep**, with a 2.0 in (5.08 cm) center divider (removed
  before match start) → roughly equal split across the CENTER LINE. Placement is not a
  perfect grid; expect variance (p44).

### How FUEL re-enters play (recirculation)
- Through the **HUB exits**: FUEL scored into a HUB is redistributed into the NEUTRAL ZONE
  via one of four random exits at the HUB base (p23).
- Via **HUMAN PLAYERS** through the OUTPOST CHUTE and OUTPOST bottom opening, or thrown over
  the ALLIANCE WALL from the OUTPOST AREA (p31; G425, p74).
- FUEL that leaves the FIELD (other than through the OUTPOST base opening) is placed back
  approximately at the point of exit by FIELD STAFF at the earliest safe opportunity (p53).

### Human player interaction (p31; G425/G427, p74)
- HUMAN PLAYERS feed FUEL into the CHUTE and can receive FUEL delivered by robots to the CORRAL.
- FUEL may only enter the FIELD via: (A) the CHUTE, (B) the OUTPOST bottom opening, or
  (C) thrown over the ALLIANCE WALL from the OUTPOST AREA (**G425**, MAJOR FOUL otherwise).
- **G427**: Off-FIELD FUEL may only be stored in the CHUTE and CORRAL; when both are full,
  excess must immediately be entered onto the FIELD. A HUMAN PLAYER may hold up to **2 FUEL**
  (or be making a good-faith effort to move/enter more) as an exception.

---

## 5. Scoring (p44–48)

### Point table (Table 6-4, p47)

| Task | Condition | AUTO pts | TELEOP pts |
|------|-----------|----------|-----------|
| **FUEL** | scored in an **active** HUB | **1** | **1** |
| FUEL | scored in an **inactive** HUB | 0 (no points) | 0 (no points) |
| **TOWER** | each ROBOT at LEVEL 1 (max **2 robots** in AUTO) | **15** | **10** |
| TOWER | each ROBOT at LEVEL 2 | — (n/a in AUTO) | **20** |
| TOWER | each ROBOT at LEVEL 3 | — (n/a in AUTO) | **30** |

- FUEL is worth **1 point** each in an active HUB, in both AUTO and TELEOP. Inactive HUB = 0.
- TOWER LEVEL 1 in AUTO is worth **15** (more than TELEOP's 10). Only LEVEL 1 is available in AUTO,
  and **max 2 robots** may earn AUTO TOWER points. LEVEL 2/3 are TELEOP-only.
- A ROBOT may earn TOWER points for only one LEVEL during TELEOP. A robot that scored AUTO
  TOWER (Level 1) is still eligible for additional TOWER points in TELEOP (p46).

### What counts as "scored"
- **FUEL**: scored once it passes through the top opening of the HUB **and through the sensor
  array** (p46, §6.5.1). Only counts in an **active** HUB.
- **TOWER LEVELs** (robot climbing criteria, p46 §6.5.2 — NOT MODELED mechanically):
  - LEVEL 1: robot no longer touching carpet or TOWER BASE.
  - LEVEL 2: robot's BUMPERS completely above the LOW RUNG.
  - LEVEL 3: robot's BUMPERS completely above the MID RUNG.
  - Plus: must contact ≥1 RUNG and/or UPRIGHT on their TOWER, and may only additionally
    contact TOWER WALL, support structure, FUEL, and/or another ROBOT.

### HUB active/inactive mechanics (p44, Table 6-3 p45)
- Both HUBS are **active** during **AUTO, TRANSITION SHIFT, and END GAME**.
- During the four ALLIANCE SHIFTs (SHIFT 1–4), **only one alliance's HUB is active** at a
  time; they **alternate** each shift. FUEL in an **inactive** HUB scores 0.
- Which HUB is inactive in SHIFT 1 is decided by AUTO result: **the alliance that scored the
  most FUEL during AUTO has its HUB set inactive for SHIFT 1** (opponent's active), then they
  alternate each subsequent shift (Table 6-3, p45). Tie in AUTO FUEL → FMS randomly picks an
  alliance's order.
- Full active/inactive schedule (Table 6-3, p45), from perspective "RED scored more / was
  FMS-selected":
  - AUTO: both Active. TRANSITION: both Active.
  - SHIFT 1: RED Inactive, BLUE Active.
  - SHIFT 2: RED Active, BLUE Inactive.
  - SHIFT 3: RED Inactive, BLUE Active.
  - SHIFT 4: RED Active, BLUE Inactive.
  - END GAME: both Active.

### Scoring-assessment timing (the "3-second" windows) (p44–46)
- FUEL scored in the HUB continues to be assessed for **up to 3 seconds after the ARENA
  timer displays 0:00 following AUTO** (p45, item A).
- FUEL scored continues to be assessed for **up to 3 seconds after timer 0:00 following
  TELEOP** (p45, item B).
- AUTO TOWER points assessed after timer 0:00 following AUTO (item C).
- TELEOP TOWER points assessed **3 seconds after timer 0:00 following TELEOP, or when all
  ROBOTS come to rest, whichever is first** (p46, item D).
- Also: assessment of FUEL scored in the HUB continues for **3 seconds after the HUB
  deactivates** to account for FUEL processing time (p46). → In sim: FUEL in flight/processing
  at a shift boundary can still count against the pre-boundary HUB state for ~3 s.
- Post-MATCH there is a **"Post MATCH 3 Second Scoring Assessment Period"** (Table 5-3, p24, white lights).

### Ranking Points (Table 6-4 p47; thresholds Table 6-5 p48)
- **ENERGIZED RP** (1 RP): FUEL scored in an active HUB ≥ threshold.
- **SUPERCHARGED RP** (1 RP): FUEL scored in an active HUB ≥ (higher) threshold.
- **TRAVERSAL RP** (1 RP): TOWER points scored during the MATCH ≥ threshold.
- **Win** = 3 RP; **Tie** = 1 RP (more/equal MATCH points than opponent).

BONUS RP thresholds (Table 6-5, p48):

| RP Type | Regional / District Events | District Championships | *FIRST* Championship |
|---------|---------------------------|------------------------|----------------------|
| ENERGIZED RP | 100 | 240 | 360 |
| SUPERCHARGED RP | 360 | 360 | 500 |
| TRAVERSAL RP | 50 | 50 | 50 |

(Thresholds are FUEL counts for ENERGIZED/SUPERCHARGED and TOWER points for TRAVERSAL.
District Champ / Champ thresholds may be updated via Team Updates — p48.)

### Penalties' score effects (Table 6-6, p49)
- **MINOR FOUL**: credit of **5 points** to the opponent's MATCH point total.
- **MAJOR FOUL**: credit of **15 points** to the opponent's MATCH point total.
- **YELLOW CARD**: warning; second yellow in same tournament phase → RED CARD (also automatically additive, p50).
- **RED CARD**: team DISQUALIFIED for the MATCH.
- **DISABLED**: robot's outputs deactivated for remainder of MATCH.
- **DISQUALIFIED**: 0 MATCH points and 0 RP (Qual), or causes ALLIANCE 0 MATCH points (Playoff).
- **ALLIANCE ineligible for RP**: overrides any RP otherwise earned.
- Duration language (p53): **MOMENTARY** < ~3 s; **CONTINUOUS** > ~10 s; **REPEATED** = more than once in a MATCH.

---

## 6. Rules Constraining Simulation Realism (§7.4, p64–74)

### FUEL possession / control
- **No possession limit during the MATCH**: "In REBUILT, a ROBOT may CONTROL any number of
  SCORING ELEMENTS after the start of the MATCH" (p32; also p15 game overview: "may control
  any amount of fuel at a time").
- Definition of **CONTROL**: a SCORING ELEMENT is "fully supported by or stuck in, on, or
  under the ROBOT" (p65 G408; Glossary p162).
- Preload cap is a **setup** limit only: up to **8 FUEL preloaded per robot** (§4, p43).

### Where launching/scoring is legal vs. illegal
- **G407 (p65) — Only score while in your ALLIANCE ZONE**: a ROBOT may not launch a SCORING
  ELEMENT into their HUB **unless their BUMPERS are partially or fully within their own
  ALLIANCE ZONE**. Violation: MAJOR FOUL. → **Legal shooting position = bumpers at least
  partially inside own ALLIANCE ZONE.** (The HUB net also physically blocks most FUEL launched
  from prohibited areas — p22.)
- **G405 (p65) — Keep SCORING ELEMENTS in bounds**: may not intentionally eject FUEL from the
  FIELD (directly or by bouncing off a field element/robot), except through the OUTPOST base
  opening. MINOR FOUL; REPEATED → MAJOR FOUL.
- **G404 (p65) / G424 (p74)**: neither ROBOT nor DRIVE TEAM may use a SCORING ELEMENT to ease
  or amplify a field-element challenge (e.g. launch FUEL at opponents, use FUEL to elevate a
  robot for climbing, position FUEL to impede opponent TOWER access). MAJOR FOUL.
- **G408 (p65) — Don't catch FUEL** released by the HUB: a robot may not gain greater-than-
  MOMENTARY CONTROL of, or push/redirect, HUB-released FUEL until it contacts something else.
  MINOR FOUL (MAJOR/strategic escalation). → Sim: robots can't legally "camp" the HUB exits.

### Zone / crossing restrictions
- **G403 (p64) — Limited AUTO opponent interaction**: in AUTO a ROBOT may not completely cross
  the CENTER LINE to the opponent's side (bumpers fully across). MAJOR FOUL (+ per contact).
- **ALLIANCE ZONE / NEUTRAL ZONE** boundaries drive G407 (scoring) and G415 (contact) — see below.
- **G420 (p73) — TOWER protection**: during the **last 30 seconds** (END GAME) a robot may not
  contact (directly or transitively via FUEL) an opponent robot that is in contact with an
  opponent TOWER. MAJOR FOUL; if opponent is off the ground it's awarded LEVEL 3 TOWER points.

### Contact / pinning / defense
- **G415 (p69) — Stay out of other ROBOTS**: a robot with BUMPERS completely **outside its own
  ALLIANCE ZONE** may not damage or functionally impair an opponent by contact inside the
  opponent's ROBOT PERIMETER or on its bumper backing/mounting. MAJOR FOUL + YELLOW; if opponent
  unable to drive → MAJOR FOUL + RED. (Exceptions incl. contact inside own perimeter, tipped
  opponents, AUTO contact not violating G403, cosmetic-only damage.)
- **G416 (p70) — This isn't combat robotics**: no intentional/reckless damage or functional
  impairment of an opponent. MAJOR FOUL + YELLOW (RED if opponent can't drive).
- **G417 (p71) — Don't tip or entangle**: no deliberate attaching/tipping/entangling. MAJOR
  FOUL + YELLOW (RED if CONTINUOUS or opponent can't drive). Incidental tipping from normal
  bumper contact is not a violation.
- **G418 (p72) — 3-count on PINS**: may not PIN an opponent for **more than 3 seconds**.
  PIN = preventing opponent movement by contact (direct or transitive, e.g. against a field
  element). Pin count ends when robots separate by **72.0 in (1.83 m)** for >3 s, either robot
  moves 72.0 in from pin origin for >3 s, or the pinning robot gets pinned. MINOR FOUL, +MAJOR
  FOUL for every additional 3 s uncorrected.
- **G419 (p72) — Don't collude to shut down major gameplay**: 2+ robots may not isolate/close
  off a major element of play (e.g. block both TRENCHES, block both BUMPS, block all scoring
  elements, block opponent TOWER). MAJOR FOUL, +MAJOR every 3 s uncorrected. A single robot
  blocking one area, or 2 robots independently collecting in front of a BUMP/TRENCH, is OK.

### Robot physical / safety limits relevant to geometry
- **G409 (p66) — ROBOTS must be safe**; **G410 (p66) — Keep BUMPERS low**: extensions may not
  lift bumpers out of the BUMPER ZONE.
- **BUMPER ZONE**: the space between **2.5 in (6.35 cm) and 5.75 in (14.61 cm) from the floor**
  (Glossary p161). Relevant for driving over BUMPS (6.513 in tall) and under TRENCHES (22.25 in clearance).
- **G413 (p67) — Expansion limits** per R105/R106/R107 (referenced, not in pages read — horizontal
  and vertical expansion caps; e.g. R107 = 30 in / 76.2 cm height limit referenced on p68).
- **G414 (p69) — Don't climb on each other**: robots may not fully support another robot's
  weight to climb; supported robots become ineligible for TOWER points.

### Human / drive-team restrictions (p73–74)
- **G421 No wandering**, **G422 hands off the controls**, **G423 watch your reach** (CHUTE/CORRAL
  tape lines), **G425 SCORING ELEMENT delivery** (only via CHUTE / OUTPOST bottom / thrown over
  wall from OUTPOST AREA), **G426 DRIVE COACHES don't touch FUEL**, **G427 OUTPOST storage limit**
  (only CHUTE + CORRAL; HP may hold ≤2 FUEL).

---

## 7. AprilTags (p33–36) — pose/localization ground truth

- **32 unique markers, IDs 1–32, 36h11 family** (p33).
- Each marker is **8.125 in (20.64 cm)** square, centered on a **10.5 in (26.67 cm)** square
  polycarbonate panel (p33). Located on the HUB, TOWER WALL, OUTPOST, and TRENCHES.
- **HUB AprilTags** (IDs 2,3,4,5,8,9,10,11,18,19,20,21,24,25,26,27): on all four faces of the
  HUB; two tags per face, centers **44.25 in (1.124 m) off the floor**; one centered, one
  horizontally offset (p34).
- **TOWER WALL AprilTags** (IDs 15,16,31,32): two per TOWER WALL, centers **21.75 in (55.25 cm)**
  off the floor (p34).
- **OUTPOST AprilTags** (IDs 13,14,29,30): two per OUTPOST, centers **21.75 in (55.25 cm)** off
  the floor; one centered on CHUTE/CORRAL openings, one offset (p35).
- **TRENCH AprilTags** (IDs 1,6,7,12,17,22,23,28): two per TRENCH (one facing ALLIANCE ZONE, one
  facing NEUTRAL ZONE), centered on the opening under the TRENCH arm, centers **35 in (88.9 cm)**
  off the floor (p35).
- Exact per-tag field coordinates are in the external "2026 Field Dimension Drawings" (p36),
  which is **NOT included** in this manual — see §8.

---

## 8. Facts Absent From the Pages Read (do not guess)

- **Exact per-AprilTag (x,y,z) field coordinates and orientations**: not in the manual; live in
  the external *2026 Field Dimension Drawings* / Onshape CAD (p17, p33, p36).
- **Explicit field coordinate-system origin/axes**: the manual defines orientation only
  relative to SCORING TABLE side, CENTER LINE, and per-alliance ALLIANCE WALLs (§2). No numeric origin given.
- **HUB internal geometry / launch trajectory constraints beyond the 41.7 in opening, 72 in
  front-edge height, and back net**: not detailed. FUEL-distribution examples are on the
  external Playing FIELD webpage (p23).
- **Exact number of FUEL held by the DEPOT tray geometry vs. the fixed 24-staged count**: only
  the staged count (24) is given (p42–43).
- **R105/R106/R107 robot expansion numeric limits**: referenced by G413 (p67–68) but those
  rules are in §8 ROBOT Construction Rules (outside pages read). Only R107 = 30 in height was
  mentioned in passing (p68).
- **FUEL coefficient of restitution / friction / exact single mass**: not specified; only a
  mass **range** 0.448–0.500 lb (0.203–0.227 kg) and 5.91 in diameter are given (p33).
