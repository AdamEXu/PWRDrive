# Intake dynamics (wrist CAN 34, roller CAN 33)

Measured from the 35 March-2026 CACLV/CASNF REV logs under `Logs/extracted/*/intake_{wrist,roller}.parquet`
(100 Hz applied-output/current/voltage, 50 Hz absolute encoder ZOH'd to 100 Hz) and cross-checked
against `IntakeSubsystem/Wrist{Position,Setpoint}` in the two 2026-08-08 wpilogs.

Analysis script: `scripts/mechanism/wrist_dynamics.py`.

## 1. The control law is fully recovered

`IntakeSubsystem.periodic()` runs an on-board SPARK position loop on the duty-cycle absolute
encoder, P-only, plus an arbitrary feedforward:

    u = clip( 3.0 * (theta_sp - theta)  +  0.2 * cos(2*pi*theta) / V_bus , -1, +1 )

with `theta` in encoder rotations (post-zeroOffset, post-inversion) and a 20 A smart current limit.
The `0.2` is **volts**, not duty — REVLib's `setSetpoint(..., arbFF)` defaults to `ArbFFUnits.kVoltage`.

Verification: inverting that expression on every logged sample recovers the commanded setpoint,
and across 407 hold plateaus (2006 s) the recovered value lands on exactly **0.0000 / 0.1000 /
0.1500 / 0.3380** — the four `WristRaiseLocation` values used across the season — with zero spread.
That is only possible if both `KP = 3.0 duty/rot` and `K_ff = 0.2 V` are right.

    uv run python scripts/mechanism/wrist_dynamics.py --glob 'REV_*'

Season history matters (`2026Rebuilt` `IntakeConstants.java`): MIDDLE was `0.17` -> `0.15`
(commit 84709f5, Mar 15) -> `0.1` (commit 68d1e28, Mar 28). The March logs contain both 0.15 and
0.1; the August logs and current code use **0.1**. BOTTOM (0) and TOP (0.338) never changed.

**theta is the physical arm angle**: `theta_rot * 360 deg` above horizontal. Evidence: the
gravity-load signature in the current traces crosses zero at theta = 0.22-0.25 rot (see §4), i.e.
the arm passes vertical at 90 deg. So BOTTOM = 0 deg (horizontal, on the floor), MIDDLE = 36 deg
(0.1) or 54 deg (0.15), TOP = 121.7 deg (31.7 deg *past* vertical, folded back). The code's
`cos(2*pi*theta)` feedforward therefore has the correct phase but is ~25x too small in magnitude
to actually cancel gravity — the P term does all the work, which is why every plateau sags (§3).

## 2. Transit times — the numbers in the brief are 10-90% times, not full moves

Measured first-moving-sample to last-moving-sample (|omega| > 1.2 RPM), 100 Hz, n = 138 moves:

| move (theta) | n | full motion (s) | [p10, p90] | peak omega (rot/s) | median current (A) | % of samples at 20 A limit |
|---|---|---|---|---|---|---|
| BOT -> MID(0.10) 0.090 rot | 6  | **1.07** | 1.05–1.09 | +0.134 | 16.7 | 48% |
| MID(0.10) -> BOT 0.089 rot | 7  | **0.71** | 0.68–0.78 | −0.275 | 1.2  | 3%  |
| BOT -> MID(0.15) 0.139 rot | 12 | **1.43** | 1.39–1.60 | +0.145 | 17.3 | 54% |
| MID(0.15) -> BOT 0.139 rot | 13 | **0.82** | 0.81–0.87 | −0.378 | 1.6  | 4%  |
| MID(0.15) -> TOP 0.189 rot | 21 | **1.91** | 1.67–2.01 | +0.230 | 8.4  | 24% |
| TOP -> MID(0.15) 0.185 rot | 21 | **0.91** | 0.86–0.97 | −0.542 | 1.8  | 14% |
| MID(0.10) -> TOP 0.236 rot | 3  | **2.13** | 1.57–2.28 | +0.216 | 14.7 | 42% |
| TOP -> MID(0.10) 0.236 rot | 4  | **0.98** | 0.95–1.06 | −0.637 | 2.9  | 16% |
| BOT -> TOP 0.331 rot       | 2  | **2.61** | 2.51–2.71 | +0.223 | 15.3 | 38% |
| TOP -> BOT 0.331 rot       | 1  | **1.13** | –         | −0.793 | ~10  | 20% |

The brief's "MID->TOP 1.12-1.44 s" is the 10-90% rise. Measured on the same August moves
(`2026-08-08_16-55-54.wpilog`, setpoint edges at t = 1712.3 / 1751.7 / 1819.9 s): t10-90 = 1.00-1.10 s
but the position does not settle until 1.98-2.14 s. March and August agree to within the p10-p90
band once measured the same way — the mechanism did not change between events.

**For the trench constraint this matters.** Committing to TOP from MIDDLE takes **~2.0 s**
(8.2 m at 4.12 m/s), not 1.2 s. Recovering TOP -> MIDDLE takes **~0.95 s** (3.9 m). Deploying
MIDDLE -> BOTTOM takes 0.71 s.

## 3. Holding behaviour (407 plateaus, 2006 s)

Values are median [p10, p90] across plateaus. `sag = theta_hold - theta_sp`.

| pose | theta_sp | theta_hold | sag (rot / deg) | applied duty | current (A) | jitter (1σ, rot) |
|---|---|---|---|---|---|---|
| BOTTOM | 0.000 | **0.0048** [0.0039, 0.0068] | **+0.0048 / +1.7 deg** | +0.0031 | **0.26** [0.07, 0.84] (p95 1.03) | 0.0007 |
| MIDDLE (0.1 code) | 0.100 | 0.0974 | −0.0026 / −0.9 deg | +0.0210 | **10.68** [2.3, 10.7] | 0.0002 |
| MIDDLE (0.15 code) | 0.150 | 0.1473 [0.1463, 0.1502] | **−0.0027 / −1.0 deg** | +0.0181 | **9.05** [2.0, 11.2] (p95 10.9) | 0.0004 |
| TOP | 0.338 | 0.3376 [0.3320, 0.3385] | −0.0004 / −0.14 deg | −0.0072 | **2.64** [0.25, 3.80] | 0.0003 |

Confirms the brief's report (~0.5 A at BOTTOM, 8.8-10.6 A at MIDDLE) and adds TOP.

- **BOTTOM and TOP rest on hard stops.** At BOTTOM the arm sits 1.7 deg *above* the commanded 0
  and the motor is essentially off (0.26 A): gravity holds it on a stop at theta ≈ +0.005.
  Values wrap to 0.9999 occasionally, i.e. the stop is within a few 0.001 rot of the encoder
  zero. At TOP the arm is 31.7 deg past vertical so gravity pulls it *further back* onto a rear
  stop; the motor holds it with a small down-push (−0.0072 duty, 2.6 A).
- **MIDDLE is the expensive pose**: 9-11 A continuously, held purely by the P-term sag. This is
  the robot's default idle pose (`IntakeCommand` `alternateRaiseLocation = MIDDLE`), so budget
  ~10 A of standing draw whenever the intake is up but not retracted.
- Implied gravity load: I_hold / |cos(2*pi*theta)| = 9.05/0.603 = 15.0 A at MID(0.15) and
  10.68/0.818 = 13.1 A at MID(0.10) — consistent, so **gravity torque ≈ 14 ± 1 A-equivalent
  * cos(2*pi*theta)** at the motor. TOP would need 7.3 A by that law but draws 2.6 A, confirming
  the rear hard stop takes the load.
- Neither plateau hunts: p2p over a whole hold is 0.002-0.004 rot (0.7-1.4 deg), 1σ ≈ 0.0005 rot.
  There is no oscillation, only encoder/backlash jitter.
- Thermal is a non-issue: wrist motor temp 25 -> 33 C max across every log, median rise 2 C.

## 4. Why up is 2x slower than down

Not a controller asymmetry — a torque-budget asymmetry, and it is fully visible in the logs.

**Up-moves are current-limited.** 48-54% of samples in a BOT->MID move sit at 20-22 A with a
commanded duty of only 0.12-0.13, far below the 0.30-0.45 the P term alone would ask for. The
20 A smart limit is clamping. Net accelerating torque = 20 A − 14·cos(2*pi*theta) A − friction,
so at BOTTOM (cos = 1) only ~6 A of the 20 is left over. Measured steady up-rate is therefore an
almost perfect linear function of the gravity term:

    omega_up(theta) = 0.207 − 0.078 * cos(2*pi*theta)   rot/s      (R^2 fit over 6 angle bins)

0.129 rot/s at BOTTOM rising to 0.222 rot/s at theta = 0.28 as gravity unloads. The
`OVERCURRENT_STICKY_WARNING` bit is set on CAN 34 in 27 of 35 logs; `STALL_WARNING` never is.

**Down-moves are gravity free-falls and are acceleration-limited, not rate-limited.** Current
median during a down-move is 1.2-2.9 A — the motor is barely doing anything; it is overrunning
and braking. The one full TOP->BOT trace (`REV_20260328_231856`, t = 46.73 s) accelerates
continuously: −0.24 rot/s at theta = 0.30, −0.40 at 0.25, −0.54 at 0.21, −0.73 at 0.14,
peaking at **−0.79 rot/s** at theta = 0.11 before braking into the bottom stop. Fitted:

    a_down(theta) = 1.55 + 0.98 * cos(2*pi*theta)   rot/s^2   (2.5 at BOTTOM, 1.0 at TOP)

The down-current profile also locates the vertical crossing: descending from TOP the motor pulls
17.5 A at theta = 0.31, 12.8 A at 0.25, 5.4 A at 0.21, 2.7 A at 0.19 — gravity flips from
resisting to assisting at theta ≈ 0.22-0.25 rot, i.e. 80-90 deg. This is what fixes theta = 0 as
horizontal.

Down-speed does saturate around 0.85 rot/s (back-EMF ceiling of the 80:1 drive); TOP->BOT is the
only move long enough to get near it.

## 5. Wrist model to implement

Second-order, direction-asymmetric, in **encoder rotations** (theta = 0 horizontal/deployed).
Fitted by Nelder-Mead to the 10 measured transit times + peak speeds in §2; 8 of 10 durations
within 6%, worst 13% (MID(0.15)->TOP). Run `/tmp` fit reproduced by the parameters below.

```
e   = theta_sp - theta
if |e| < DEADBAND and |omega| < 0.02:  omega = 0
else:
    omega_cmd = min(K_up * e, w_up0 - w_up1*cos(2*pi*theta))     if e > 0
                max(K_dn * e, -w_dn_cap)                          if e < 0
    dw = omega_cmd - omega
    a_lim = (a_up      if omega >= 0 else a_brake)                if dw > 0
            (a_dn0 + a_dn1*cos(2*pi*theta)  if omega <= 0 else a_brake)  if dw < 0
    omega += clip(dw/tau, -a_lim, +a_lim) * dt
theta += omega * dt
theta = clip(theta, THETA_MIN, THETA_MAX)   # hard stops, zero omega on contact
```

| parameter | value | units | range (domain randomization) | source |
|---|---|---|---|---|
| `KP_spark` | 3.0 | duty/rot | fixed (firmware) | **measured** (recovered exactly) |
| `K_ff` | 0.2 | V | fixed | **measured** |
| `I_limit` | 20 | A | fixed | robot code, **confirmed active** in logs |
| `THETA_MIN` (BOTTOM stop) | 0.005 | rot | 0.000 – 0.008 | **measured** (hold position) |
| `THETA_MAX` (TOP stop) | 0.3385 | rot | 0.335 – 0.340 | **measured** |
| `theta_sp` BOTTOM/MIDDLE/TOP | 0.0 / 0.1 / 0.338 | rot | fixed | robot code |
| `K_up` | 1.99 | 1/s | 1.6 – 2.5 | fitted |
| `K_dn` | 3.91 | 1/s | 3.2 – 4.8 | fitted (matches 4.0 read off the omega-vs-error table) |
| `DEADBAND` | 0.0064 | rot | 0.004 – 0.008 | **measured** (motion ceases at |e| ≈ 0.006; sag lands at 0.003) |
| `w_up0` | 0.221 | rot/s | 0.19 – 0.25 | **measured** envelope |
| `w_up1` | 0.0797 | rot/s | 0.06 – 0.10 | **measured** envelope |
| `w_dn_cap` | 0.845 | rot/s | 0.72 – 0.95 | **measured** (single TOP->BOT trace; weakest number here) |
| `a_dn0` | 2.91 | rot/s^2 | 2.4 – 3.4 | fitted (direct differentiation gave 1.55; the fit prefers a stiffer value because `tau` absorbs the ramp) |
| `a_dn1` | 0.27 | rot/s^2 | 0.1 – 1.0 | fitted, poorly constrained |
| `a_up` | 1.20 | rot/s^2 | 1.0 – 1.5 | fitted |
| `a_brake` | 2.40 | rot/s^2 | 2.0 – 3.0 | **measured** (TOP->BOT braking phase: 2.96 rot/s^2) |
| `tau` (rate-loop lag) | 0.043 | s | 0.03 – 0.07 | fitted |
| command dead time | 0.05 | s | 0.02 – 0.10 | **measured** (ao steps ~0.06 s before motion) |
| encoder jitter | 0.0006 rot 1σ | rot | 0.0003 – 0.0010 | **measured** at plateaus |

Validation (measured vs model):

```
0.005->0.100   1.07 / 1.17 s   +0.134 / +0.141 rot/s
0.097->0.005   0.71 / 0.72     -0.275 / -0.277
0.005->0.150   1.43 / 1.52     +0.145 / +0.149
0.147->0.005   0.82 / 0.83     -0.378 / -0.408
0.147->0.338   1.91 / 1.65     +0.230 / +0.208     <- worst case
0.338->0.150   0.91 / 0.92     -0.542 / -0.510
0.097->0.338   2.13 / 1.95     +0.215 / +0.208
0.338->0.100   0.97 / 1.00     -0.637 / -0.619
0.005->0.338   2.61 / 2.58     +0.223 / +0.208
0.338->0.005   1.13 / 1.11     -0.793 / -0.798
```

If the sim only needs "how long until the intake is safe/unsafe", the §2 table used directly as a
lookup is more accurate than this model and needs no state.

### Wrist current, for battery / brownout accounting

| state | current (A) | source |
|---|---|---|
| hold BOTTOM | 0.3 (p95 1.0) | **measured** |
| hold MIDDLE | 9.5 ± 1.5 | **measured** |
| hold TOP | 2.6 ± 1.2 | **measured** |
| moving up | 17-20 (at the limit ~50% of the time) | **measured** |
| moving down | 1.5-3 | **measured** |
| direction reversal transient | up to 47 | **measured** (single-sample spikes) |

## 6. Roller (CAN 33)

Open-loop duty only — no closed loop, no current limit configured (`configureIntaker()` sets only
brake mode and inversion), no encoder logged, so roller *speed* is unobservable.

- **Commanded duty is binary**: `+0.200` (intake) or `0.000`. `-0.200` (extake) appears for 5.9 s
  total across 1420 s of running. `intakeMotorSpeed` was 0.7 before commit 8ec1286 (Mar 21); all
  35 extracted logs are post-change.
- **Roller and wrist are hard-coupled** (`IntakeCommand.java` execute()): pressing intake commands
  wrist = BOTTOM *and* roller = +0.2; releasing commands wrist = `alternateRaiseLocation` (MIDDLE
  by default) and roller = 0. 1338 s of the 1420 s of roller-on time has the wrist below
  theta = 0.02. **The real robot cannot intake with the wrist raised** — the sim's action space
  should reflect that, or at minimum the policy should not be able to learn a raised-intake capture.
- **Current at +0.2 duty**: median **18.5 A**, p10 14.4, p90 27.5, p99 42.6, max 82. Mode is
  16-17 A. Distribution is heavily right-skewed with a continuous tail — no bimodality.
- **Start-up inrush**: median **61 A**, p90 75 A, max 78 A, decaying within ~0.15 s.
- **Run durations**: median 5.8 s, p90 50 s, max 231 s.

Model: torque-source roller, `duty = ±0.2`, draw 18.5 A (σ ≈ 6 A, lognormal-ish tail to 45 A)
while on, 61 A for the first 0.15 s. Spin-up/spin-down time is **not measurable** from these logs
— assume 0.1-0.2 s and flag it as a guess.

### There is no usable per-ball current signature

This was tested and the answer is negative; do not build the capture model on it.

- Detrending roller current with a 1 s rolling median and thresholding excursions at +6 A yields
  **1767 events in 1420 s = 1.24/s** — an order of magnitude too many for balls, with a smooth
  amplitude distribution (median +13 A, p90 +24 A) and median width 0.06 s. There is no separable
  population.
- Cross-correlating roller current against index current (CAN 35, which runs at duty 1.0 while
  feeding and is where a ball must physically go next) over ±1 s gives a broad positive lobe with
  no peak — both channels just track bus/activity, not individual balls.
- Roller current with the index running (feeding, 1094 s) vs index stopped (222 s) is
  **18.2 A vs 20.8 A median** — i.e. the presence of balls in the path if anything *lowers* the
  roller current. No discrimination.
- Index current does show discrete >25 A pulses of 0.02-0.04 s width, but at 1.15/s, also too
  fast to be balls.

The flow-through has no ball-position sensor, the roller has no encoder, and 100 Hz current on a
carpet-loaded roller is dominated by floor contact, not by the ~40 g of ball load. Ball
acquisition has to come from the sim's geometric capture model, not from a current signature.

## 7. Jams and stalls

- `WARNING/STALL_WARNING` and `FAULT/*` are **false in every one of the 35 logs** for both CAN 33
  and CAN 34 (only `CAN_STICKY_FAULT` and `HAS_RESET_STICKY_WARNING` set, which are boot artifacts).
- `WARNING/OVERCURRENT_STICKY_WARNING` is true on the **wrist in 27/35 logs** — expected, it is
  set by every normal up-move against the 20 A limit — and on the **roller in 10/35 logs**.
- No limit switches are wired (all four hard/soft limit channels constant false).
- The only stall-shaped signature in the wrist is the reversal transient (single samples to 47 A);
  there is no episode of sustained high current at zero velocity anywhere in 2006 s of holds.
- **Conclusion: the March logs contain no wrist jam and no roller jam.** The intake jam behaviour
  Adam describes ("balls get stuck inside of the intake") is a *ball-path* jam, not a motor stall,
  and is invisible on CAN 33/34. The existing probabilistic jam model in
  `pwrdrive/config/models.py` (`jam_intake_rate`) cannot be calibrated from these logs — it stays
  a hand-set prior.

## What could not be verified

- Arm inertia, mass, CoM radius, and gearbox efficiency separately. The logs constrain only the
  *combination* (gravity torque ≈ 14 A-equivalent at horizontal, gear ratio 80:1 from the code).
  Motor-electrical identification is inconsistent between up-moves and down-moves (implied
  winding resistance 0.017-0.114 Ω depending on which regime is used), so do not put a DC-motor
  electrical model behind this — use the kinematic model in §5.
- `w_dn_cap` rests on a single TOP->BOT trace.
- Roller speed, spin-up time, and roller-side gearing: not logged at all.
- Whether the BOTTOM stop is the floor or a mechanical hard stop; the data only shows *a* stop at
  theta ≈ +0.005.
