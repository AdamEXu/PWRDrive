"""Everything that draws from the pack and is not a drive module.

The drivetrain's own supply current stays in `swerve._torque_law`, which is where the bus
lives. This file is the other side of that ledger — wrist, roller, index, shooter flywheel,
climber — summed into the single ``accessory_current`` number ``step_modules`` accepts, in
amps. Without it the pack sees a robot whose intake, shooter and climber are free, and the
sag that removes a policy's authority is the drivetrain's alone.

Every array carries an arbitrary leading batch shape, same convention as `swerve.py`:
numpy only, no config, no RNG, no host assumptions.

UNITS, and the one place this model is knowingly inconsistent. Every current below is a
``getOutputCurrent()`` reading — controller OUTPUT current — and they are summed here as if
they were battery current. At the duties these mechanisms run (the wrist holds at 0.04, the
roller commands 0.2) the true pack draw is smaller. It is left uncorrected because the pack
resistance that pairs with these numbers is not the one the drivetrain uses:
docs/mechanism_parameters.md §6 regresses 12.5 mOhm of R_int against exactly this sum of
output currents, against the 50 mOhm `RobotParams.battery_r_pack` fits to drivetrain SUPPLY
current. ``PowerParams.scale`` is the one knob that reconciles them, and it cannot be set
honestly until a `PowerDistribution.getTotalCurrent()` channel is logged
(docs/collection_protocol_v2.md §0.2b). Until then it is 1.0 and the model errs toward more
sag than the robot has, which is the side a transferable policy should be trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wrist import WristParams
from .wrist import hold_current as wrist_current

FLOAT = np.float64

__all__ = [
    "FlywheelState",
    "PowerParams",
    "accessory_current",
    "gross_current",
    "step_flywheel",
]


@dataclass(frozen=True, slots=True)
class PowerParams:
    """Measured mechanism loads. Provenance is docs/mechanism_parameters.md §§2-5 and
    docs/intake_dynamics.md §§5-6; anything unmeasured is marked GUESS here as well."""

    # Roller (CAN 33), open-loop at a binary +-0.200 duty. Median 18.5 A over 1420 s of
    # roller-on time, with a 61 A inrush that decays inside ~0.15 s.
    roller_i_a: float = 18.5
    roller_inrush_i_a: float = 61.0
    roller_inrush_s: float = 0.15
    # Index (CAN 35) runs at duty 1.0 whenever it is feeding. Its current column exists but
    # carries no median anywhere in the analysis -- only ">25 A pulses at 1.15/s". GUESS.
    index_i_a: float = 12.0

    # Shooter. The ramp is current-limited, so the ramp rate and the stator limit together
    # fix the current at any point on it: i = i_limit * (commanded accel / ramp).
    flywheel_setpoint_rpm: float = 2355.0  # median Shooter/VelocityRPM, 17-17-19
    flywheel_ramp_rpm_s: float = 5813.0
    flywheel_tau: float = 0.099  # s, first-order tail onto the setpoint
    flywheel_decay: float = 0.197  # 1/s viscous free-coast (tau = 5.1 s)
    flywheel_shot_loss: float = 0.127  # fraction of speed lost per ball, scale-free
    flywheel_i_limit_a: float = 60.0

    # Climber (SPARK CAN 46). Not an action and not commanded anywhere, but it is active on
    # 14.1% of all logged samples at a median of 15.6 A, which is a standing endgame load.
    # Modelled as that duty-weighted mean rather than as a commanded mechanism.
    climber_i_a: float = 15.6
    climber_duty: float = 0.141

    scale: float = 1.0  # see the module docstring

    # The load `RobotParams.battery_v_oc` ALREADY ABSORBS, and therefore the reference this
    # model is a departure FROM rather than an addition TO. v_oc is the measured
    # drivetrain-idle bus, 11.42 V, and its own comment says why it is not an open-circuit
    # voltage: no pack-current channel exists to separate the standing mechanism draw out of
    # it. Returning the gross sum would count that draw twice and the shipped robot would
    # idle 0.7 V low and brown out on a plain full-throttle launch, which it does not.
    #
    # WHICH standing state, and why this one: 5.0 A is the wrist resting on its bottom hard
    # stop (0.3) plus the flywheel holding setpoint (4.7). That is the pose the logs' idle
    # samples are dominated by -- 1338 s of the 1420 s of roller-on time has the wrist below
    # theta = 0.02 -- and it is the pose `Sim.reset` leaves the arm in, so the identified
    # drivetrain response is reproduced at the state it was identified at. Referring instead
    # to the MIDDLE hold would credit a stowed robot with 0.46 V of bus above the measured
    # idle, i.e. invent drivetrain authority out of an unmeasured accessory split.
    # The consequence is the census's headline: raising the intake off its stop to the
    # DEFAULT idle pose costs ~9 A continuously, and now that costs bus.
    standing_a: float = 5.0

    @property
    def steady_rpm(self) -> float:
        """Where the loop actually parks: the setpoint less the error the viscous drag
        needs to be held against."""
        return self.flywheel_setpoint_rpm / (1.0 + self.flywheel_tau * self.flywheel_decay)


@dataclass(slots=True)
class FlywheelState:
    """(*B,) shooter speed in RPM and (*B,) seconds of roller inrush left.

    One flywheel per robot, not two. The pair diverges by up to 435 RPM in transients
    (docs/mechanism_parameters.md §3) and that matters for the IsSpunUp gate, which this
    model does not implement -- it exists to spend amps, not to gate shots.
    """

    rpm: np.ndarray
    roller_t: np.ndarray

    @classmethod
    def idle(cls, batch: tuple[int, ...], p: PowerParams, dtype=FLOAT) -> FlywheelState:
        """Spinning, not stopped. `battery_v_oc` is the bus measured with the shooter up --
        Shooter/VelocityRPM never reaches zero while enabled -- and ``standing_a`` is
        referred to the same state, so a pack initialised to v_oc and a flywheel initialised
        to zero would disagree by a 60 A spin-up the real robot was not doing either."""
        return cls(
            rpm=np.full(batch, p.steady_rpm, dtype),
            roller_t=np.full(batch, p.roller_inrush_s, dtype),
        )

    def reset_where(self, mask: np.ndarray, p: PowerParams) -> None:
        self.rpm[...] = np.where(mask, p.steady_rpm, self.rpm)
        self.roller_t[...] = np.where(mask, p.roller_inrush_s, self.roller_t)


def step_flywheel(
    state: FlywheelState,
    spin: np.ndarray,
    shots: np.ndarray,
    p: PowerParams,
    dt: float,
) -> np.ndarray:
    """Advance the flywheel by ``dt`` and return its (*B,) stator current in amps.

    ``spin`` (*B,) bool is whether the shooter is commanded up; ``shots`` (*B,) is how many
    balls left the turret this step, each costing ``flywheel_shot_loss`` of speed.

    The motor can only ADD speed: the down path is the measured viscous coast, never a
    braked descent, so releasing the shooter costs nothing and a shot's recovery costs the
    full current limit. Current is the fraction of the current-limited ramp the loop is
    asking for, which makes spin-up 60 A, a steady hold ~4.7 A and a post-shot recovery
    60 A again -- all three out of the same two measured numbers.
    """
    state.rpm *= (1.0 - p.flywheel_shot_loss) ** np.maximum(shots, 0.0)
    target = np.where(spin, p.flywheel_setpoint_rpm, 0.0)
    drive = np.clip((target - state.rpm) / p.flywheel_tau, 0.0, p.flywheel_ramp_rpm_s)
    state.rpm += (drive - p.flywheel_decay * state.rpm) * dt
    return p.flywheel_i_limit_a * drive / p.flywheel_ramp_rpm_s


def gross_current(
    *,
    wrist_u: np.ndarray,
    wrist_w: np.ndarray,
    wrist_p: WristParams,
    roller_on: np.ndarray,
    indexing: np.ndarray,
    flywheel_i: np.ndarray,
    climbing: np.ndarray,
    state: FlywheelState,
    p: PowerParams,
    dt: float,
) -> np.ndarray:
    """(*B,) total amps drawn by everything that is not a drive module.

    The roller's inrush timer is the only state advanced here; it re-arms on every rising
    edge of ``roller_on`` because the measured 61 A is a start-up transient, not a duty.
    """
    on = np.asarray(roller_on, bool)
    state.roller_t[...] = np.where(on, np.maximum(state.roller_t - dt, 0.0), p.roller_inrush_s)
    roller = np.where(on, np.where(state.roller_t > 0.0, p.roller_inrush_i_a, p.roller_i_a), 0.0)
    total = (
        wrist_current(wrist_u, wrist_w, wrist_p)
        + roller
        + np.where(indexing, p.index_i_a, 0.0)
        + flywheel_i
        + np.where(climbing, p.climber_i_a * p.climber_duty, 0.0)
    )
    return p.scale * total


def accessory_current(**kwargs) -> np.ndarray:
    """``gross_current`` referred to the idle load `battery_v_oc` already contains.

    This, not the gross sum, is what the pack may be told about — see
    ``PowerParams.standing_a``. It is signed: a stowed intake with the shooter coasting is
    genuinely less load than the bus was measured at, and the bus rises.
    """
    return gross_current(**kwargs) - kwargs["p"].standing_a
