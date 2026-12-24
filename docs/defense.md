# Defense

What defending is worth in matches among the human-like robots of `pwrdrive.learned_driving`, and
the strategist that chooses between offense and defense for our robot. The learned driver itself is
in [learned_driving.md](learned_driving.md).

## Points denied

Each game file under `pwrdrive/learned_driving/human_play/` has a `[scoring]` table from its
manual: points per visit to a score place by skill level (2022-2025), or FUEL shot while a robot
stands loaded at its hub (2026, the hubs taking turns in the four 25 s shifts). A score counts
only if the robot stays on its spot, slow and untouched, for the whole stop: a shove pauses the
stop and costs 0.5-1.5 s to line up again, a big one sends it back to the spot, and a robot
hindered for longer than its patience may try another place. Scoring is off unless asked for
(`human_sim --scored`, `play(scored=True)`); without it every fixed-seed match plays exactly as
before, which `tests/test_defense.py` holds the judged 2022-2024 matches to.

```sh
uv run python -m pwrdrive.learned_driving.defense_eval baseline --game 2026 --game 2025
uv run python -m pwrdrive.learned_driving.defense_eval realism   # 2022-2024 against the data
```

`baseline` plays full 3v3 matches in pairs on the same seeds and robots: red's slot 0 scores
(`none`), defends all match as the recorded defenders do (`human`), or is the hand-written
`shadow` (`pwrdrive/learned_driving/defense.py`): it marks the opponent with the most points per
second so far, stands 1.1 m goal-side of it on the way to where it last scored, pushes it off its
spot at 1.5 m/s at most, lets go of a pin at 2.0 s and stays 2 m off until the count is over,
never touches an opponent in a protected zone, keeps the 2025 one-defender cap and 2026's G419,
and changes mark every 4-12 s. `gentle` is the shadow that never pushes. 600 pairs per arm,
seed 20261221, 95% intervals; denial is the opponents' points without a defender minus with
one, cost is what our alliance scores less, fouls are the defender's, and the margin is denial
minus cost minus foul points:

| game | arm | their points | denied | cost to us | fouls | foul points | margin |
|---|---|---|---|---|---|---|---|
| 2026 | none | 157.3 | | | | | |
| 2026 | human | 121.5 | 35.7 [32.8, 38.7] | 40.9 | 3.16 | 28.3 | -33.4 [-38.4, -28.3] |
| 2026 | shadow | 108.4 | 48.8 [45.7, 52.0] | 43.9 | 2.08 | 13.2 | -8.2 [-13.4, -3.0] |
| 2026 | gentle | 116.3 | 41.0 [38.1, 43.9] | 44.6 | 1.20 | 8.0 | -11.6 [-16.7, -6.5] |
| 2025 | none | 80.7 | | | | | |
| 2025 | human | 67.7 | 13.0 [12.0, 14.1] | 20.2 | 4.50 | 23.4 | -30.6 [-32.8, -28.4] |
| 2025 | shadow | 72.7 | 7.9 [6.9, 9.0] | 22.3 | 1.77 | 7.2 | -21.6 [-23.4, -19.7] |
| 2025 | gentle | 73.1 | 7.6 [6.5, 8.7] | 22.0 | 1.54 | 7.3 | -21.8 [-23.6, -19.9] |

Pushing gives 16% [11, 21] of the shadow's denial in 2026 and 5% [-8, 16] in 2025, under the
design's 30% limit. With our pushing force 0.6 to 1.6 times a drawn robot's, the shadow denies
44.9 to 50.5 points in 2026 and 7.5 to 8.6 in 2025, with push shares of 11-18% and 5-16%. A pin
count keeps running while the robots are within 72 in, so letting go at 2.0 s leaves a second to
get that far: the shadow draws 2.06 pin fouls a match in 2026 and 0.86 in 2025; letting go at 1.0 s
it draws 0.95 fouls in either and denies 41.6 and 7.2. The 2025 zone fouls looked at were
opponents driving into it at the edge of their reef zone. The 2026 and 2025 scoring tables are
guesses from the manuals, with no recordings behind them.

`realism` holds 2022-2024 with scoring against the development `check` events nobody tuned on
(300 matches, seed 77). Median cycles move from 22.0, 30.2 and 26.1 s to 22.1, 30.5 and 26.4 s
(real 21.6, 28.2 and 18.0; 2024's slow crossings were there before), and the mean distance over
every measure from 0.320, 0.383 and 0.691 to 0.319, 0.389 and 0.703. Defended robots lose a
median 1.4, 0.7 and 1.8 s per encounter (real 0.9, 1.5 and 1.7). How often a hindered robot
tries another place could not be fitted: chances from 0 to 0.9 all land within the noise, so
the game files keep the guess of 0.2-0.6.

## The strategist

`pwrdrive/learned_driving/strategist.py` decides, for our robot, between offense (its own play:
drive to a scoring or pickup point) and defense (the shadow on one opponent), one at a time.
Twice a second it weighs a plan per opponent: drive there, defend until just in time to be back
for our hub (one spell at least, 15 s from now at most), drive back. The plan gains the
opponent's observed points per second of active hub times its active seconds while defended,
times the share the shadow denies (0.71 in 2026, 0.17 in 2025, from `defense_eval calibrate`)
and a sim-to-real discount of 0.5, less the fouls it draws; it costs what our robot would have
scored in the same time, fetching game pieces while our hub is off included. The slider
`offense` biases it: with w = offense / 100 it defends when (1 - w) gain > (1 + w) cost, and at
-100 or +100 it skips the comparison. A switch needs a 25% win on two evaluations in a row (one
after a slider move of 20), spells last 4-12 s on a mark, a mark left waits 3 s, an offense leg
within 3 s of its end is finished, an errand (`fsd.goto`, a climb) comes first, and a lead larger
than 1.5 times what the opponents can still score ends defending. Rules gate every stance: no
mark in its protected zone, no post that closes a 2026 pair's second passage, none across the
2025 line while a teammate is beyond it; at -100 our robot then holds a post on our side of the
centre line. Every parameter is in `StrategyConfig`, and every decision carries a reason and the
numbers: "defending 4: worth more (denies 1.9 in 15 s, scoring 0.0)", "offense: worth more
(defending 4 denies 0.7 in 5 s, scoring 2.6)", "holding a post: the one-defender cap: a teammate
is across the line".

The shadow now lets go of a pin after 1.0 s of the count, stays away until it has been 72 in
apart for the count's wait, picks its way out anew at every decision and away from any other
robot it lets go of, and keeps its bumpers 1.5 m from the edge of a zone that protects an
opponent (2025 reef and barge zones, the 2026 tower in the last 30 s). Played all match it draws
0.46 fouls in 2026 and 0.28 in 2025, against 2.08 and 1.77 before; `baseline` above no longer
gives its table.

```sh
uv run python -m pwrdrive.learned_driving.defense_eval strategy --matches 1000 --seed 20261222
uv run python -m pwrdrive.learned_driving.defense_eval calibrate --matches 600 --seed 7
```

Numba's on-disk cache does not notice a change to a function that a cached kernel calls from
another module, and runs the old one: after editing `defense`, `human_kernel` or `strategist`,
delete the `.nbi` and `.nbc` files under `pwrdrive/**/__pycache__/`.

`strategy` pairs 1000 full matches per arm on seeds no setting was chosen on. Our robot, red's
slot 0, plays offense alone, the shadow all match, or the strategist; it climbs at the same time
as in offense alone except under the shadow. The net margin is our alliance's points less
theirs less what our robot's fouls give them, per match; fouls are our robot's, offense's
accidental ones included; 95% intervals:

| game | arm | net margin | against offense | fouls | defending s (our hub off) | switches |
|---|---|---|---|---|---|---|
| 2026 | offense | -0.8 | | 0.08 | | |
| 2026 | shadow all match | -6.6 | -5.8 [-9.7, -2.0] | 0.46 | 140 (50) | |
| 2026 | strategist -100 | -5.9 | -5.2 [-8.8, -1.6] | 0.42 | 120 (50) | 2.0 |
| 2026 | strategist -50 | 12.3 | 13.0 [10.5, 15.6] | 0.23 | 35 (32) | 4.0 |
| 2026 | strategist 0 | 10.1 | 10.9 [8.4, 13.3] | 0.17 | 24 (24) | 3.2 |
| 2026 | strategist +50 | 9.0 | 9.8 [7.4, 12.2] | 0.18 | 20 (20) | 2.9 |
| 2026 | strategist +100 | -0.8 | 0.0, the same matches | 0.08 | 0 | 0 |
| 2026 | strategist 0, no discount | 11.1 | 11.9 [9.3, 14.4] | 0.23 | 31 (30) | 3.7 |
| 2025 | offense | -1.5 | | 0.21 | | |
| 2025 | shadow all match | -19.5 | -18.1 [-19.5, -16.7] | 0.28 | 135 | |
| 2025 | strategist -100 | -19.2 | -17.7 [-19.1, -16.4] | 0.39 | 113, a post 5 s | 2.0 |
| 2025 | strategist -50 to +100 | -1.5 | 0.0, the same matches | 0.21 | 0 | 0 |

In 2026 it defends only while our hub is off: in the shifts at 10-35 s and 60-85 s of teleop it
defends up to 74% of the time, and it leaves in the last 5 s before our hub comes back. In 2025
defense never pays: the reef zone protects opponents where they score, so the shadow played
all match denies 4.2 points and costs 22.2 of ours. Pushing gives 19% [8, 30] of the strategist's denial in 2026. With
every robot's hopper size, firing rate or accuracy 30% lower or higher than the game file
guesses, while the strategist keeps its own, it gains 6.9 to 14.1 points a match over offense
in 2026 (each interval above 5), and nothing changes in 2025.

## A learned skill (2026)

`pwrdrive/learned_driving/defense_skill.py` is a small network that can stand in for the shadow
inside the strategist's defense mode. Against one mark it picks a point (an anchor anywhere on
the way from the mark to where it was last seen scoring, plus up to 3 m along and across that
way) and a closing speed of 0 to 1.5 m/s. The shadow's shield drives there, so pin release,
protected zones and G419 stay masked, in training too. `defense_spells.py` plays spells of 4-12 s
on one mark inside full human-like matches, started while the mark's hub is active, from where
our own play left our robot or 1.5-8 m away, with our pushing force 0.6-1.6 times its kind's, and
counts the 8 s after each spell, since points only put off are not denied. The opponents are the
game file's human-like robots and never learn.

```sh
sh scripts/learned_driving/train_defense.sh 180 RUN [--mode vine]   # takes the GPU lock
uv run python -m pwrdrive.learned_driving.defense_spells --skill SKILL.npz --cases 4000
uv run python -m pwrdrive.learned_driving.defense_eval skill --game 2026 --skill SKILL.npz
uv run python -m pwrdrive.learned_driving.defense_eval stage3 --game 2026 --skill SKILL.npz \
    --matches 1000 --seed 20261224
uv run python -m pwrdrive.learned_driving.defense_video --skill SKILL.npz --out DIR
```

`defense_train.py` first copies the shadow, then improves it against a reward in points: minus
what the mark banks, minus 3 times each foul's manual value, half a point per second of a pin
count against us, 0.3 per metre the mark is pushed back, and crash costs. Two improvers are
there. PPO, rewarded against a twin world in which the shadow plays the same spell, and paired
branches (`--mode vine`): the same world twice on the same random stream, the action nudged one
way and the other for half a second, both played on 6 s. Independent plays of one spell differ by
about 8 points, paired branches by about 2. Numba's parallel loop drops a store at its index into
an array unpacked from a tuple argument and reads the stored value back in its place
(`scripts/numba_prange_tuple_store_repro.py`), which broke the branch copies while their code sat
in the loop; the per-world bodies are now plain functions, a test holds that an unnudged pair
plays the same world, and `tests/test_prange_equivalence.py` holds every parallel kernel to its
serial build. The twin's copy was never hit: given our robot's controller it plays the same world
to the bit, so what it adds is the spread of two plays with different defenders, noise and no
bias. Paired branches cut pin counts by about a third but gave up denial in whole matches
(0.65-0.69 against the shadow's 0.71, 600 matches); the skill kept is PPO iteration 60 from the
copy, rewarded against the twin, which held the shadow's denial with fewer fouls on the
selection seeds.
`runs/learned_driving/defense/stage3/skill.npz` holds it; `defense/stage3/video/` has spells
of it beside the shadow.

It does not beat the shadow. Spells, 4000 fresh cases (seed 20261223); both defenders let go of
pin counts before handing back to our own play, since 84% of the shadow's spell fouls were
called after the spell, in our own play:

| arm | denial share of spell and tail | denied per s of spell | fouls per s | pin count share | push share | crashes per 100 spells |
|---|---|---|---|---|---|---|
| shadow | 0.186 [0.167, 0.205] | 0.258 [0.229, 0.288] | 0.0047 | 0.177 | 0.26 [0.19, 0.33] | 193 [188, 199] |
| skill | 0.177 [0.158, 0.196] | 0.245 [0.216, 0.276] | 0.0031 | 0.148 | 0.23 [0.16, 0.31] | 201 [196, 207] |

Fouls per second include our own play in the tail; over offense alone they are 0.0032 and
0.0017. Played all match with the shadow's choice of marks, 1000 matches (seed 20261225), the
skill denies 0.667 [0.623, 0.713] of a marked robot's points as `calibrate` counts it, the
shadow 0.675 [0.635, 0.716], 0.39 points a match fewer [-1.47, 2.26]; fouls 0.0031 per second of
defending for both, push shares 0.25 and 0.26, and the skill crashes into structures 1.2 more
times a match [0.9, 1.6] (15.0 against 13.8). In the strategist, with its priors from
`calibrate` on seed 7 (denied 0.672, 0.0034 fouls per s), 1000 fresh matches (seed 20261224),
net margin against offense alone:

| stance | stage 2 (shadow) | skill | skill over stage 2 | fouls, stage 2 / skill |
|---|---|---|---|---|
| 0 | 7.4 [5.0, 9.8] | 7.6 [5.2, 10.0] | 0.2 [-2.2, 2.6] | 0.23 / 0.20 |
| -50 | 10.7 [8.1, 13.2] | 11.3 [8.8, 13.7] | 0.6 [-1.8, 3.0] | 0.30 / 0.23 |
| -100 | -8.7 [-12.3, -5.1] | -7.5 [-11.2, -3.8] | 1.2 [-1.2, 3.6] | 0.46 / 0.41 |

These seeds give stage 2 at 0 only 7.4 over offense, against 10.9 on stage 2's own seeds:
compare arms only on the same seeds. Pushing gives 26% [14, 37] of the skill's denial at 0. The
strategist's `release_first` (getting clear of a pin count before leaving defense) changes its
margin by -0.2 [-2.0, 1.6] and is off by default, so the strategist plays stage 2 exactly. In
2025 the skill denies 0.031 points per second of defending (the shadow 0.030), far below the
0.2 at which defense would pay there.
