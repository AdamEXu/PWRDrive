# PWRDrive v1 — Requirements (condensed from Adam's kickoff spec, 2026-07-04)

v1 = local 3D physics sandbox for FRC 4765's 2026 REBUILT robot. NOT training. This
file is the checklist the design and implementation are reviewed against.

## Hard requirements

1. **One local process on an M3 Max** drives everything: up to 6 robots (3v3), up to 5
   simultaneous Xbox/Nintendo/generic HID controllers with hot-plug, each mapped to a
   robot. No networking.
2. **Two deployment modes from one codebase**: (a) native Apple-Silicon realtime
   sandbox; (b) future GPU-massively-parallel training on Linux/CUDA (Modal H100s as
   one happy path, no lock-in). Rules out CUDA-only/Linux-only stacks. Headless core
   must run as a plain Python package on any commodity Linux/GPU host.
3. **Headless-capable core**: physics/step loop has zero display/GPU-GUI dependencies;
   deterministic given a seed on a single machine; realtime for humans but can run
   decoupled/faster-than-real. Must be wrappable later by Gymnasium + GPU-parallel
   training without touching physics.
4. **Faithful clone of OUR robot**: geometry/joints from robot-rig.json (GLTF), swerve
   behavior seeded from SwerveConstantsTalonFX (calibratable from AdvantageScope logs
   later). Mechanisms: drivetrain + intake + shooting. NO climber (endgame period
   timing still exists).
5. **Fuel physics**: realistic 3D rigid-body fuel (rolls, bounces, collides with
   everything); correct count + starting layout per manual; driving through a pile
   shoves/scatters most of it; intake is imperfect and physical with tunable capture;
   shooting is BALLISTIC (the ball leaves the muzzle along the turret and flies; exact
   conditions tunable) — no projectile sim.
6. **Field & scoring**: static field geometry from a data file matching the real 2026
   REBUILT field (per-element cost, not binary blocked/free); scoring matches our
   real scoring logic (MatchStatusCalculator parity); match periods
   (auton/teleop/endgame) timed per the manual.
7. **Control is DIRECT-TO-PHYSICS**: no real robot Java code, no Autobahn topics, no
   SITL in v1 (future hook). Control sources per robot are swappable: human | idle |
   scripted placeholder (trained-policy and other-team-robots are future hooks).
8. **Fake camera feeds**: real 3D renders from the robot's actual camera mount poses.
   Raw feeds only — no detection outputs. Provision rendering generously (not
   Pi-constrained).
9. **Local visualizer** (not in physics hot path): readable top-down 2D field view
   (orthographic camera in the same 3D engine preferred), robots/headings/fuel/
   elements, score + time HUD; LIVE and REPLAY modes. v1 human-facing view is
   top-down only; alliance-station 3D POV windows + multi-monitor must be addable
   later without rewrite.
10. **Recording**: full session trajectories per timestep (world/robot/fuel state,
    per-robot control input, timestamp, match period) in a documented, stable schema
    (future BC data). Replayable in the visualizer.
11. **Central config**: physics constants, field file, robot def, per-robot control
    source, fuel/intake/shooting params, match timing, session settings, seed.
12. **Visual parity with dashboard**: bumper colors red 0xdd1111 / blue 0x1111dd,
    camera framing conventions — reimplemented natively (do NOT wrap Three.js).

## Explicitly out of scope for v1 (architect as additive, don't build)

RL/BC training; networking/multi-machine; other teams' robot library; perception/
detection outputs; climber mechanics; SITL; alliance-station POV windows;
multi-monitor output.

## Definition of done

Launch on M3 Max → plug in controllers → drive up to 6 robots on the REBUILT field in
top-down view through proper auton/teleop/endgame timing, one process. Fuel piles
scatter believably; some fuel gets intaken; captured fuel scores from valid positions
with clear shots; score matches real scoring logic. Robot looks/behaves like ours.
Real 3D camera feeds from real mount poses. Headless core proven on a plain
Linux/GPU host. Sessions record to documented schema and replay.

## Prime directive

V1 complete first, then iterate — but polished: this base compounds, so it must be
high quality, rigid, dependable. Ask Adam about genuine ambiguity; otherwise decide
and note it.
