# Learned driver, safety filter and routing

What the learned driver of the [dashboard simulator](dash_sim.md) does and how it was measured. Each
table dates from the change it describes, so numbers for the same driver differ between tables.

**The learned driver crashes on the 2026 field; the safety filter stops it.** Version 3 was
trained on the 2025 field only. Among human-like robots (`python -m pwrdrive.dash_sim.measure
--episodes 2000`) it ends a trip in a crash this often on its own, with this simulator's
noise-free sensing (with training's sensor noise: 55.2% and 0.8%); the hand-written planner is
beside it:

| field | version 3 crashed | arrived | planner crashed |
|---|---|---|---|
| 2026 (`assets/field/rebuilt_2026_plan.toml`) | 54.5% | 44.7% | 5.6% |
| 2025 | 0.9% | 98.6% | 3.8% |

Most 2026 crashes are into the thin trench legs. So every command of the learned driver, in FSD
and in every `/dash/path` prediction, passes the safety filter (`pwrdrive.learned_driving.shield`,
on by default, `--no-shield` turns it off), and the path shown is the one followed. Each
decision it rolls the command forward through the drivetrain, the commands still in flight
included, then brakes; a command that would come within a margin of a structure, drive into an
opponent in a protected zone, push on toward a robot we are close to being called for pinning,
or hit a partner harder than 1.0 m/s is swapped for the closest one that does not (slower,
turned, the planner's route, or a stop). Other contact with robots never makes it step in.
Stuck, it lets the planner's route drive for 2 s; finding nothing safe for 3 s, it hands FSD back
to our human until FSD comes round again. With training's sensor noise and command delays,
2000 fresh trips per field (`python -m pwrdrive.learned_driving.shield_eval`, 95% intervals):

| field | driver | crashed | arrived | timed out | time to target |
|---|---|---|---|---|---|
| 2026 | version 3 | 55.9% [53.7, 58.1] | 43.2% [41.1, 45.4] | 0.9% | 4.05 s |
| 2026 | version 3 + filter | 1.2% [0.8, 1.8] | 86.0% [84.4, 87.5] | 12.8% | 6.58 s |
| 2026 | planner | 7.5% [6.5, 8.8] | 79.1% [77.3, 80.8] | 13.4% | 5.97 s |
| 2026 | planner + filter | 1.1% [0.7, 1.6] | 81.8% [80.0, 83.4] | 17.2% | 6.35 s |
| 2025 | version 3 | 0.9% [0.6, 1.4] | 98.6% [98.0, 99.0] | 0.5% | 4.58 s |
| 2025 | version 3 + filter | 0.0% [0.0, 0.2] | 99.1% [98.5, 99.4] | 0.9% | 4.89 s |

Times are over the trips that arrived; on trips both arrived on, the filter costs version 3
0.68 s on 2026 and 0.30 s on 2025. `--record` adds `debug/path_raw`, the plan without the filter,
with every `/dash/path` at its timestamp (empty with an empty path), `debug/intervention`, each
change of what the filter does (NONE, SLOWED, STEERED, FALLBACK_PLANNER, STOPPED, SAFETY_GAVE_UP),
`debug/strategy`, the strategist's decision as JSON twice a second while enabled (mode, mark,
reason, the values weighed and the stance from `fsd.stance`; shown, not yet driven), and
`dash/boot_id`; none is on NT.
`python -m pwrdrive.dash_sim.paths` counts plans that still predict contact and how far
consecutive plans disagree: in 16 min of FSD on 2026, 8.8% of the plans shown still touch a
structure somewhere in their 3 s (38.5% without the filter), with 1 crash against 102 without
it; consecutive plans disagree by 0.036 m on average (0.046 m without).

## Trenches, bumps and routes in time

Our drive base cannot cross a 2026 bump reliably (it may stick, high-centre or tip), so
`RobotParams.bump_crossable` is false and bumps are structures to our robot: in its routing, the
learned driver's route hint and progress reward, the planner, the safety filter and target
placement. In the simulator it high-centres on one for 3 s (`arena_kernel.BUMP_STUCK_*`, an
assumption). Every other robot crosses bumps at `field.OTHER_BUMP_MPS`, 1.5 m/s, also an
assumption until measured; `RobotParams.bump_max_mps` is ours if the mechanism changes. The
plan field (`assets/field/rebuilt_2026_plan.toml`) lists the bumps as `[[terrain]]` and the trench
openings as `[[passages]]`. Routing keeps its 0.70 m circle in the open, and through a passage
our footprint (0.914 m square, 3 cm a side, `field.LANE_CLEARANCE`) fits square-on, it drives a
lane. Route costs are seconds at top speed, written as metres at that speed, so a crossable
bump costs its slow crossing plus the braking and speeding up around it; on fields without
passages or bumps (2022-2025) routes are as before. In a passage the filter keeps 5 cm to the
faces instead of its growing margin, turns the robot square, and the planner keeps to the lane's
middle. A target another robot stands on is waited for beside it, for as long as it stands
there.

`[[gaps]]` in a plan are openings no route takes: on `rebuilt_2026_v2_plan.toml` the ones between a
tower's uprights and its alliance wall, which our robot fits through with 5 cm a side. A robot
that is in one is routed straight out of the nearer end. Only routes know of them; collisions and
what a robot sees are the same. `load_field(..., gaps=False)` leaves them out.

`python -m pwrdrive.learned_driving.route_eval` measures 2000 fresh trips among human-like robots
(seeds from 400000 of "validation", training's sensing noise and delays, 95% intervals). "Before"
is the old routing and filter (`+legacy`); "as built" also leaves bumps out of the physics,
though the other robots still price them in their routes. On 2025, which has neither passages
nor bumps, outcomes with the old filter are identical to before the change on 300 fixed seeds:

| bumps | routing, filter | driver | arrived | timed out | crashed | median s | ratio median / p90 |
|---|---|---|---|---|---|---|---|
| none | as built | version 3 | 88.1% [86.6, 89.4] | 10.8% | 1.1% | 6.16 | 2.26 / 4.16 |
| none | as built | planner | 82.5% [80.8, 84.1] | 16.9% | 0.6% | 5.40 | 2.05 / 4.66 |
| closed | before | version 3 | 42.8% [40.6, 45.0] | 56.2% | 1.0% | 4.16 | 2.22 / 4.45 |
| closed | before | planner | 34.5% [32.5, 36.7] | 64.8% | 0.6% | 4.34 | 2.51 / 5.91 |
| closed | lanes, filter | version 3 | 89.5% [88.1, 90.8] | 8.5% | 2.0% | 7.29 | 2.38 / 3.89 |
| closed | lanes, old filter | version 3 | 82.1% [80.4, 83.7] | 15.6% | 2.3% | 7.15 | 2.46 / 3.95 |
| closed | lanes, filter | planner | 81.0% [79.2, 82.7] | 18.1% | 0.9% | 7.61 | 2.70 / 4.82 |
| 1.5 m/s | lanes, filter | version 3 | 88.2% [86.8, 89.6] | 10.4% | 1.3% | 6.46 | 2.30 / 4.03 |
| 1.5 m/s | lanes, filter | planner | 84.1% [82.4, 85.6] | 15.1% | 0.8% | 6.58 | 2.43 / 4.97 |

The ratio is trip time over the best possible: our robot alone, on its own route, at its top
speed and acceleration, slowing for corners and bumps. With bumps closed, version 3 behind the
filter goes through a trench on 68% of trips and fails to cross on 3% (64% before); its bumpers
touch a trench leg or wall, unpushed, on 16% of trench trips (the planner 5%), and other robots
push it onto a bump on 3.5%. Its arrived trips spend on average 2.2 s with the filter's planner
driving and 2.3 s being slowed or turned, against 2.9 s of best possible time; against a best
time that also gets past the other robots' recorded paths the median ratio is 2.27.

Retraining the learned driver for this: its progress reward is per metre of route cost, which is
now seconds of route time saved times the top speed, and its route hint runs through the trench
lanes and around closed bumps; it has never seen either. It should be trained with bumps closed,
on targets in and beyond trenches, with the reward in route seconds (`r_progress` divided by the
top speed to keep its scale), square to a passage before it enters, and ideally with the lanes in
its observation, so that the filter stops having to drive it there.

**Version 4** (`runs/learned_driving/v4/driver.npz`, `--driver` it) is version 3 trained on for
200 minutes, mostly on 2026 (`pwrdrive.learned_driving.train_2026`). Version 3 cut toward its
target and clipped the leg ends, which its rays from the robot's centre miss; version 4 also sees
how far its whole bumper can slide in each direction. On fresh seeds (`eval_2026`, noise-free,
among human-like robots, 95% intervals):

| field | v4 structure crash | v3 | v4 arrived | v3 | planner structure crash |
|---|---|---|---|---|---|
| 2026 | 1.3% [0.9, 1.9] | 54.8% [52.6, 57.0] | 97.6% | 44.6% | 5.5% |
| 2025 | 0.4% [0.2, 0.9] | 0.8% [0.5, 1.3] | 99.3% | 99.1% | 3.9% |
| dash sim 2026, taken over from our driver | 1.5% [0.7, 3.2] | 42.2% [37.5, 47.1] | 98.5% | 57.0% | - |

It touches alliance partners hard (over 1 m/s) more often than version 3, and it fails the plan's
pass rule by 0.4 points on one condition (2025 with scripted defenders: crashes counting fouls and
hard partner contact, 9.8% against 6.4%). The dashboard simulator still defaults to version 3.
Those partner numbers counted the contact point's normal speed, spin included, whoever brought
it; the arena now judges partner contact as the filter and the dashboard do (closing speed along
the line between the centres), and a hard contact is ours only when our robot brought at least
half of that speed.

**Version 5** (`runs/learned_driving/v5/driver.npz`) is version 4 trained on for 240 minutes
(`pwrdrive.learned_driving.train_v5`) on the 2026 field with the bumps closed and the trench lanes
open, as built and jittered, 30% of its targets in or past a trench, with 2025 and 2022-2024 kept
in the mix. It also sees casts that stop at closed bumps and the nearest lane. Rewards are in
route seconds at the robot's own top speed, less 1/s, with costs for structure touches, likely
fouls, running into teammates and for commands the safety filter would brake or turn
(`arena_kernel._filter_cost`). Fresh seeds (`eval_v5`, plan fixed before training), 2026, among
human-like robots with training's noise and delays, 2000 trips, 95% intervals:

| driver | arrived (reachable) | timed out | structure crash | crash incl. fouls, hard partner | trench-leg touch per trench trip | median time / best |
|---|---|---|---|---|---|---|
| version 5 | 96.5% [95.6, 97.2] | 3.4% | 0.1% [0.0, 0.4] | 2.1% [1.6, 2.8] | 4.4% [3.5, 5.6] | 1.92 [1.89, 1.95] |
| version 5 + filter | 94.5% [93.4, 95.4] | 5.3% | 0.2% [0.1, 0.5] | 3.2% [2.5, 4.1] | 3.6% [2.8, 4.7] | 2.04 [2.00, 2.07] |
| version 3 + filter | 87.6% [86.1, 89.0] | 10.3% | 2.0% [1.5, 2.7] | 7.3% [6.2, 8.5] | 15.9% [14.1, 17.9] | 2.36 [2.32, 2.43] |
| version 4 + filter | 86.0% [84.4, 87.5] | 11.9% | 2.1% [1.5, 2.8] | 8.0% [6.8, 9.2] | 16.5% [14.6, 18.6] | 2.47 [2.43, 2.51] |
| planner + filter | 79.8% [78.0, 81.5] | 19.5% | 0.7% [0.4, 1.2] | 4.2% [3.5, 5.2] | 6.7% [5.5, 8.1] | 2.65 [2.55, 2.74] |

The filter adds 0.06 s [0.04, 0.08] to version 5's median trip, but 64 timeouts against 25 it
removes, mostly where it hands a stuck robot to the planner, which then runs out of time; version 5
fails the plan's pass rule on those two counts (arrival with the filter at least 97%, no net added
timeouts) and passes the rest. On 2025 it arrives as often as version 4 (99.6% against 99.1%) but
takes longer (median ratio 1.79 against 1.65). Results: `runs/learned_driving/v5/eval/results.md`.

Version 5 now gets its own filter (`shield.LIGHT`, chosen by `shield.config_for` in `shield_eval`
and the dashboard). Of the trips the old filter turned into timeouts on validation seeds, half
were the planner driving: handed the robot after 4 s without progress, it was slower than
version 5 in traffic and could not hand back inside a trench. Restarting stalled trips from their
saved state shows the planner turns more of version 5's would-be arrivals into timeouts than it
rescues, at every trigger tried. Turning version 5 square near a passage also doubled its trench
touches. The light filter keeps margins of 0.03 m plus 0.02 m a second with no headway, leaves
the driver's turning alone until it steps in, gives the planner the robot only when the driver
keeps driving into structures or stands idle, and takes it back after 0.5 s of the driver's own
command passing or 1.5 s without the planner gaining 0.3 m. Versions 3 and 4 keep the default
filter, which they need (with the light one they hit structures twice as often). On 2000 trips
of seeds no run had used (`eval_v5 --at 100000 --guards "" +shield +before`):

| 2026 | arrived (reachable) | timed out | structure crash | trench-leg touch per trench trip | median time / best | filter timeouts +/- | filter adds s (median) |
|---|---|---|---|---|---|---|---|
| version 5 | 95.2% [94.2, 96.1] | 4.5% | 0.2% [0.1, 0.5] | 4.3% [3.4, 5.5] | 1.95 [1.92, 1.98] | | |
| version 5 + light filter | 95.3% [94.3, 96.1] | 4.5% | 0.2% [0.1, 0.5] | 1.2% [0.8, 1.9] | 1.95 [1.92, 1.98] | +18 / -19 | 0.00 [0.00, 0.00] |
| version 5 + old filter | 93.8% [92.7, 94.8] | 5.9% | 0.3% [0.1, 0.7] | 4.2% [3.2, 5.3] | 2.07 [2.03, 2.11] | +66 / -39 | 0.06 [0.04, 0.08] |

On 2025 the light filter arrives at 98.9% [98.3, 99.2] (old 99.0%, version 5 alone 99.2%).
`handoff_audit` sorts the trips a filter turns into timeouts by what held them up, and
`shield_latency` times single-row calls on replayed trips: p99 0.08 ms for the light filter, 0.13
to 0.19 ms for the old one. Results: `runs/learned_driving/shield_handoff/`.

The weights, `runs/learned_driving/v3/driver.npz`, are not in git (`runs/` is local). Ask the
maintainer for the file, or make it with `pwrdrive.learned_driving.human_train` (`train`,
then `pick`), and point `--driver` at it if it lives elsewhere.

## Goals that keep moving

A strategist that sweeps up fuel sets its goal again about every half second, 1.5 to 3 m ahead, for
the robot to drive through and not stop at. `ArenaConfig.sweeps` (`sweeps.py`) gives that task to a
share of the worlds; the default share is 0. `ArenaConfig.sensed_only` hides from the driver what no
real robot knows of itself: its launch acceleration and its touches. It is off by default too. No
trainer sets either yet.
