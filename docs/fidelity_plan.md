# Fidelity Wave — from "video game" to "our robot, simulated"

Adam's verdict (2026-07-05): the sim reads as a video game, not a simulation accurate
to the real 4765 robot. Root cause: v1 shipped with invented mechanics where real
robot constants/behavior exist in `docs/ground_truth/robot_code.md`. This plan
replaces them. Standing rule (see memory + DESIGN): mirror the real robot; when the
ground truth has a number, use it; when hardware behavior matters, ask Adam.

## Rung 1 — Real input chain (small, immediate)
Port `SwerveMoveTeleop` exactly: its deadband, axis sign conventions, percent→velocity
conversion (`fromPercentToVelocity`), heading-control semantics. Gamepad layout
already being fixed to the real one (left rotate / right translate). The sim should
steer like the robot because it runs the same shaping math.

## Rung 2 — Physical intake capture (kills the dice roll)
Replace probability-roll capture with geometry + guide force: balls that physically
enter the mouth while the wrist is down and wheels spin get drawn in by a continuous
intake force (deterministic); capture succeeds iff the ball reaches the throat.
Imperfection emerges from geometry, approach angle, and timing — not RNG. Jam model
stays statistical (Adam described it statistically: "sometimes") but jam RATES become
per-location tunables observed from real robot behavior, and jams manifest physically
(ball visibly stalled in the path).

## Rung 3 — Real mechanism timing
- Turret: slew-rate-limited tracking at TurretConstants values (4 rad/s, 4 rad/s²,
  aim-tolerance 20 ms), not instant aim.
- Shooter: spin-up gate before a ball can fire (their spun-up condition, base 25 rps,
  rpm-vs-distance model already in use for flight time).
- Intestine transit: derive from indexer speed + path length, not an invented 0.6 s.

## Rung 4 — Wheel-level swerve (the big one; drive feel becomes emergent)
Upgrade the chassis-force model to 4 module force points: per-module steering with
slew limits, per-wheel traction (μN split by weight transfer), wheel scrub when
module directions disagree with velocity, current-limit-shaped accel. Pushing
matches, wall behavior, and stops then come from the model instead of hand-tuned
brake surrogates. Keep: pinned solver, condim=1 shell (collision), determinism,
perf gate (must re-verify ≥1.5×). This voids some drive-feel band-aids — expected.

## Stays deliberately abstracted (Adam can veto)
- Hub scoring flight (ball → scheduled arrival, no projectile sim) — per original spec.
- Fuel as uniform spheres with tuned foam contact.
- Camera feeds render-only (no sensor noise) — future perception work.

## Perf constraints (from scratchpad/perf_investigation/report.md, 2026-07-05)
Current: 1.52× physics (13.12 of 13.33 ms/tick budget) — headroom 0.2 ms. The load is
the Newton solver on ~600 mostly-static pile contacts (84% of budget) + the scalar
drivetrain Python loop (1.4 ms). Mechanism/pairs exonerated (<3% combined). Therefore:
- **Perf rung (before or with rung 4)**: enable MuJoCo sleep for settled fuel
  (est. +2–4 ms back; gate behind pile/wedge + determinism A/B tests) and vectorize
  the drivetrain across robots (+1 ms back, low risk).
- **Rung 4 hard requirement**: module model vectorized (robots×modules) numpy from
  day one — scalar Python measured at +3.6–6 ms/tick, instant gate blowout — and it
  lands TOGETHER with the sleep/vectorization recovery, never alone.
- Render gate (0.81–0.96× flapping): real ~2× render-side regression vs the
  documented baseline; needs its own render profile (separate workstream, does not
  block physics rungs; physics holds 2.3× in the same scene).

## Sequencing
Current app/mechanism/drive-feel wave must land + merge green first (same files).
Then: rung 1 (teleop port — ground truth extracted) → rung 2 (geometric capture) →
rung 3 (mechanism timing) → perf rung (sleep + drivetrain vectorization) → rung 4
(module model, design at docs/design/swerve_module_model.md, vectorized, lands with
the perf recovery). Fable-led for 2 and 4. Adam-drive checkpoints after rung 2 and
rung 4; Adam's OQ-1..4 answers (swerve design §12) needed before rung 4 cutover.
