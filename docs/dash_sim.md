# Dashboard simulator

How `python -m pwrdrive.dash_sim` behaves, in detail. The short version is in the
[README](../README.md#dashboard-simulator); what drives the robot is in
[learned_driving.md](learned_driving.md).

A fake robot for the team dashboard (`PinewoodRobotics/dashboard`, app `apps/comp-gpui`): an NT4
server that publishes the `/dash/*` contract (dash/1.3, `caps` 127: FSD, ROBOTS, FSD_CMD,
PATH_META, REFUSALS, FSD_ENGAGE, FSD_CANCEL; no FUEL, as it keeps no fuel map) as our robot would, on the 2026 field among five human-like robots. A
human-like driver has our robot in HUMAN, with `/dash/path` the learned driver's grey ghost; in FSD the learned
driver (version 3) drives to pickup and scoring spots in turn, or to a target tapped on the
dashboard. `/dash/path` is the learned driver rolled 3 s forward in the simulator, other robots
included, and `/dash/path/meta` goes with every path value at the same timestamp: the first
predicted contact (a structure, a likely foul on a robot, or a partner closing faster than
1.0 m/s), the strongest step-in of the safety filter since the last meta, and how far the plan
moved. `/dash/robots` is what our cameras make of the other robots at 10 Hz: noise growing with
distance, robots hidden behind hubs and towers or for a while, tracks dropped after 1.5 s unseen
that come back under a new id, a few false tracks, heading only from close up
(`--perfect-perception` sends the truth).

```sh
uv run python -m pwrdrive.dash_sim        # 127.0.0.1:5810; then: comp-gpui --nt-host=127.0.0.1
```

`--cycle HUMAN:15,REST:15,FSD:30` (the default) sets the stretches: PARKED (disabled; auto.select
is accepted only then), AUTO (the learned driver plays an auto, without the filter), HUMAN (our
simulated driver drives, and lets go when a tap comes, which engages FSD), REST
(enabled, hands off: a tap engages FSD) and FSD (engaged by the driver's own control). `fsd.goto`
from HUMAN is a go-to-then-stop trip, docking at rest on the target and handing back with REACHED;
while FSD drives it is an errand. `fsd.clear` and `fsd.stance` follow section 11.4;
the stance is stored and echoed and changes nothing yet. When an FSD stretch ends our driver
takes over (`--takeover fast|hold|button`), and after a hand-back the robot started, a stick
resting past the deadband is held at zero until it centres. `--scenario NAME` scripts taps,
takeovers, refusals and timeouts (`tap-goto`, `errand`, `takeovers`, `refusals`, `no-route`,
`covered`, `settle-timeout`, `safety-gave-up`, `auto`); the commands go out on the robot's own `/dash/cmd`.
`--game 2025` uses the 2025 field, `--teleop-clock 140` adds a practice countdown that runs while
enabled and holds while disabled, `--no-fsd-caps` (`caps` 10) and `--fault <name>` (see `--help`)
test the dashboard's failure handling (`planner-stops` ends FSD with INPUT_LOST). The contract lives in
`pwrdrive/dash_sim/contract.py`, FSD's rules in `fsd.py` (a pure calculator), the tracker in
`perception.py`.

**A goal is never refused for where it is.** A point the robot cannot stand on, or cannot get to
from where it is, becomes the nearest spot it can, and `/dash/fsd` shows that spot. An asked heading
is kept, so the spot is one where it fits and the safety filter lets the robot turn to it: none in a
passage unless the heading is square to it. If the robot still comes to rest on the spot for 3 s and
turns no further, it has arrived, and `/dash/fsd` shows the heading it has. If another robot stands
on the goal when ours is within 3 m of it, ours waits beside it, shown as the target, for as long as
it takes, and goes on once the goal has been clear for 1 s. Waiting is not arriving. If the way to
the goal closes, the goal is placed again from the point that was asked. FSD engages from anywhere
in HUMAN and refuses (ack 1) only when the robot is not in HUMAN or FSD, or FSD's inputs are
missing. The `refusals` and `settle-timeout` scenarios use the stricter rules section 11.4 allows
(the engage check, no engage while a stick is past 15%, NO_ROUTE when a trip does not settle), so
that a dashboard can be tested against them.

**`fsd.engage` starts FSD's own play**, as a double press of the trim wheel does. It takes no
arguments and has its own capability bit, FSD_ENGAGE (32). While FSD drives, whatever it is doing, it
is answered 0 and changes nothing. In HUMAN it engages at once, and with `--check-driver-engage`
or the stricter rules behind the engage check (6 if that refuses). It never enables the robot:
outside HUMAN, tipped over or without FSD's inputs it is answered 1 and forgotten. Unlike the
driver's own control it is also refused while the driver has the robot, and when it comes late, by
the rules for a `fsd.goto` below. Two more make it late: it was sent more than 1 s before it is
read, or no later than the last loop that ended with FSD on, the robot not in HUMAN or FSD's inputs
missing. So a tap from before the robot was enabled does not start it afterwards.

**`fsd.cancel` hands the robot back**, as one press of the trim wheel does: own play, an errand, a
trip or an engage still being checked ends, with `DRIVER_TAKEOVER`. It takes no arguments and has its
own capability bit, FSD_CANCEL (64). The stick, missing inputs and the engage check never refuse it.
While FSD is off it is answered 0 and changes nothing, whoever or whatever has the robot.

- Only one from before FSD was started is refused (1, and not on `/dash/fsd/refusal`): its NT
  timestamp is earlier than that of the `fsd.engage` or `fsd.goto` that started FSD or, after the
  driver's own control, not after the last loop before that. It has no greatest age, and a new goal
  while FSD drives is no new start.
- It counts from when it was sent, not read. An `fsd.engage` or `fsd.goto` sent no later is refused
  (1) if it is read after the cancel, and one sent later engages, also when both are read in one
  loop. A cancel sent since the last loop also stops the driver's own engage of this loop.
- A cancel with a timestamp in the future stops FSD and blocks nothing read in a later loop. If a
  start has one, any cancel sent since the loop before it stops it. If the server's clock went back,
  any cancel stops the FSD that was on.
- With the stick centred FSD can start again at once. If it is not centred, the dashboard has to
  wait until it has been, and two presses of the wheel engage at once.

**A person's stick always wins.** While a stick is past 15%, and after any takeover or cancel until
the stick has been centred (every axis inside 8%, no driving button), a `fsd.goto` is answered 1 and
forgotten. No goal is ever kept for later: the driver's own engage control, which works at once
whatever the stick does, starts FSD's own play. Once the stick is centred the next `fsd.goto`
engages again. After a cancel with the stick already centred that is the next one that comes. A
`fsd.goto` read in the same loop as a cancel is answered 1. So is one that comes late: its NT
timestamp is not after the last loop in which the driver had the robot, by a takeover until the
stick was centred or by a cancel of the driver's own. It does not redirect a trip engaged since either. `fsd.clear` is
no such moment. The MuJoCo app has the same rules. The simulated human driver lets go for a tap
whenever it was sent, and for an `fsd.engage` that is not late.

`/dash/fsd/refusal` (section 9.6) carries every engage refused in HUMAN: a counter, the reason as
an ack code (1 not allowed now, 6 the engage check) and the source (0 the driver's own control,
1 `fsd.goto` or `fsd.engage`, at its ack's timestamp). The counter is 1 for a boot's first refusal and wraps from
255 to 0; until then the topic is not published. A cancelled check, a replayed nonce, answers 2 to
5 and anything outside HUMAN but a late `fsd.goto` publish nothing, and neither does `--no-fsd-caps`.

**Version 3 fails the engage check on most first plans on 2026.** From where the human-like
driver leaves the robot, a go-to-then-stop tap about 3 m away was refused on 18 of 36 tries, 16
of them because the filter had to stop or replace the plan to keep it off a structure; FSD's own
play from a random start was refused 14 times in 19. The filter keeps the robot off the structure
either way, so FSD engages without the check (a "should" in the spec); `--check-driver-engage`
puts it before the driver's own engage control.

`--stick` puts a person on our robot: the flightstick (10f5:7055, F2 firmware, PC mode) drives it
instead of the human-like driver. The stick takes FSD back by the takeover rule (15% for 100 ms,
50% at once), so `--takeover` and `--scenario` do not apply, and the cycle (default `HUMAN:3600`)
takes PARKED, AUTO and HUMAN only. The bindings are 2026Rebuilt's `SwerveMoveTeleop` on one
stick, field relative: forward is -axis 1, left -axis 0, counter-clockwise -axis 2 (the robot
turns with its left stick), and the driving deadband is the robot's 5%, rescaled to full
deflection as its `LocalMath.deadband` does (`--stick-deadband`). No button drives: on the robot
B5 and B6 (0-based 4 and 5) re-zero the driver-relative heading, which a field-relative sim has
no use for. FSD's takeover rule and no-drift latch read the raw stick, the latch with its own 8%
deadband. `--stick-forward-axis`, `--stick-strafe-axis` and `--stick-twist-axis` move an axis,
and `--stick-flip-forward`, `--stick-flip-strafe` and `--stick-flip-twist` negate one.

The trim wheel is FSD's own control, after Tesla's double press of the right scroll wheel. Its
press is button 14 (PWRUPCore's `SCROLLPRESS`). Two presses at most 0.45 s apart
(`--stick-double-press-s`) engage FSD's own play from HUMAN at the first plan, as `fsd.goto`
does. A lone press does nothing. While FSD is engaged, or an engage is pending, one press ends it
with `DRIVER_TAKEOVER` (or cancels the engage), whatever started it, and a `fsd.goto` read in the
same loop is answered 1. Presses come in bursts, each within the window of the one before. A burst
that has cancelled cannot engage, and the presses right after a burst's own engage do not cancel
it, but any press cancels what the dashboard started, even between two presses. Both presses of
an engage must come from one unbroken stream of reports, the second no more than 100 ms ago; a
cancel counts however late it is read. The stick takes over at any time. With `--no-fsd-caps` the
wheel does nothing. A refused engage goes out on `/dash/fsd/refusal` with source 0 and
changes nothing else on NT; the reason in words goes to the log and, with `--record`, to
`debug/stick`. The dashboard's `fsd.goto` still engages a go-to-then-stop trip.
The switch bounces, so a press within 40 ms of the last release is not one.

Rolling the wheel sets the stance at any time, as `fsd.stance` does (0 again whenever the robot is
PARKED), by `--stick-stance-step` points a detent (5, so 40 detents from full defense to full
offense; negative reverses it). UP is defense. The wheel is an endless counter on axis 7 (the Dial,
`--stick-trim-axis`) that the stick itself miscounts: rolled DOWN it also counts backwards, the more
the faster. `pwrdrive/trim_wheel.py`, which the MuJoCo simulator's `--flightstick` uses too,
therefore reads a roll as strokes, which end after 120 ms without a change. A stroke is DOWN if at
least 30% of its changes are, whatever their sum. DOWN shows as it rolls; UP shows when the stroke
ends, or after 8 changes if none counted DOWN. A lost stick or 100 ms without a report ends the
stroke, and what the wheel did meanwhile is not counted. The stance is echoed on `/dash/fsd` and
changes nothing in how FSD drives. Version 3's own play, once engaged, ran 30 s from
each of 24 spots our human-like driver left it, with no crash and no end.

A thread reads every report (`pwrdrive/dash_sim/stick.py`). Each 20 ms loop takes all of them at
once, so that axes and presses are of one moment, and drives by the newest, zero input if it is
older than 100 ms. That command goes to the robot every loop, as on the real one, and is what the
learned driver sees as the last action when FSD engages. The stick is opened
shared, so the dashboard reads it at the same time (on macOS hidapi seizes a device unless told
not to), and only read: nothing in the simulator can send it an output or feature report, as the
dashboard must stay the stick's only sender. Unplugged, the robot gets zero input, a line on
stderr says so, and the stick is tried every 0.5 s until reports come again.
`python -m pwrdrive.dash_sim.stick` prints the report rate, axes and buttons for 5 s.

```sh
uv run python -m pwrdrive.dash_sim --host 0.0.0.0 --stick
```

`--record PATH.wpilog` logs the run for replay, through ntcore's own entry data log: every `/dash`
topic and every `/.schema/struct:*` schema, each value at its NT timestamp (integer µs, the same
number a client reads as the value's server time), `/dash/cmd` as received and `/dash/ack` as
answered, and `NTConnection` for connects and disconnects. Entries are named as WPILib's
DataLogManager names them, `NT:` + the topic (`NT:/dash/motion`); an NT `int[]` is `int64[]` in
the log, and timestamps are as published, faults included (`stale-path`, `timestamps-x1000`).
Records need not be in timestamp order. AdvantageScope opens the file; `dash_sim.record.read(path)`
reads it back in Python.

```sh
uv run python -m pwrdrive.dash_sim --seed 1 --cycle PARKED:8,HUMAN:24,FSD:46,HUMAN:16 \
    --teleop-clock 140 --seconds 94 --record runs/dash_sim/sample_seed1.wpilog   # 94 s, 270 KB
```

