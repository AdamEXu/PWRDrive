"""The shared intake-wrist model — the one implementation, batched over any leading shape.

State is the absolute-encoder angle `u` in ROTATIONS on the unwrapped axis, with u = 0 the
arm horizontal and deployed and u = 0.338 retracted 121.7 deg past horizontal onto a rear
stop. The rig joint is `q = -2*pi*u` rad.

Travel is direction-asymmetric because gravity is: the up-rate carries an explicit
`-w_up1*cos(2*pi*u)` gravity term and is clamped by the 20 A smart-current limit, while the
down-travel is a braked gravity fall capped only by the 80:1 drive's back-EMF ceiling. That
is the whole reason 0.005 -> 0.100 takes 1.07 s and 0.097 -> 0.005 takes 0.71 s.

Fitted and validated in `scripts/mechanism/wrist_model.py` against 10 measured transits;
`step` here is that scalar model, vectorised element-for-element. Parameter provenance is
`MechanismConfig` and only there (docs/mechanism_parameters.md §1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FLOAT = np.float64
_TWO_PI = 2.0 * np.pi
_SETTLE_W = 0.02  # rot/s below which a within-deadband arm counts as parked

__all__ = [
    "WristParams",
    "WristState",
    "hold_current",
    "step",
    "time_to_cross",
    "transit",
]


@dataclass(frozen=True, slots=True)
class WristParams:
    """Defaults mirror `MechanismConfig`; `from_mechanism_config` is the only legal
    constructor for anything that runs inside a simulator (see `dynamics/params.py`)."""

    u_bottom: float = 0.005
    u_mid: float = 0.100
    u_top: float = 0.338
    u_ceiling: float = 0.3385
    u_trench_safe: float = 0.175
    tolerance: float = 0.0139
    deadband: float = 0.0064
    k_up: float = 1.99
    k_down: float = 3.91
    w_up0: float = 0.2214
    w_up1: float = 0.0797
    w_down_cap: float = 0.845
    a_down0: float = 2.91
    a_down1: float = 0.27
    a_up: float = 1.20
    a_brake: float = 2.40
    tau: float = 0.043
    deadtime: float = 0.05
    current_limit_a: float = 20.0
    hold_i_bottom_a: float = 0.3
    hold_i_mid_a: float = 9.5
    hold_i_top_a: float = 2.6


def step(
    u: np.ndarray,
    w: np.ndarray,
    u_sp: np.ndarray,
    dt: float,
    p: WristParams,
) -> tuple[np.ndarray, np.ndarray]:
    """One integration step of the rate loop. Arrays broadcast; returns (u, w)."""
    e = u_sp - u
    cos_u = np.cos(_TWO_PI * u)
    up = e > 0.0

    w_cmd = np.where(
        up,
        np.minimum(p.k_up * e, p.w_up0 - p.w_up1 * cos_u),
        np.maximum(p.k_down * e, -p.w_down_cap),
    )
    dw = w_cmd - w
    # Braking (the rate loop pulling |w| down) is a different authority from driving, and
    # driving down is a different authority again from driving up: gravity supplies the
    # down torque, the 20 A limit caps the up torque.
    a_down = np.maximum(p.a_down0 + p.a_down1 * cos_u, 0.2)
    a_lim = np.where(
        dw > 0.0,
        np.where(w >= 0.0, p.a_up, p.a_brake),
        np.where(w <= 0.0, a_down, p.a_brake),
    )
    w_new = w + np.clip(dw / p.tau, -a_lim, a_lim) * dt

    parked = (np.abs(e) < p.deadband) & (np.abs(w) < _SETTLE_W)
    w_out = np.where(parked, 0.0, w_new)
    u_out = u + w_out * dt

    # u_bottom is the HARD STOP the arm rests on, not a setpoint: a BOTTOM command of
    # 0.000 lands here, 0.005 short, and every `u == 0` test in the project is dead code.
    below = u_out <= p.u_bottom
    above = u_out >= p.u_ceiling
    u_out = np.where(below, p.u_bottom, np.where(above, p.u_ceiling, u_out))
    w_out = np.where(below, np.maximum(w_out, 0.0), np.where(above, np.minimum(w_out, 0.0), w_out))
    return u_out, w_out


@dataclass(slots=True)
class WristState:
    """Batched wrist over any leading shape. `sp` lags `sp_cmd` by the measured command
    dead time, which is transport, not dynamics: the applied output steps ~0.06 s before
    the arm moves, so a supervisor that budgets from the command instant and a model that
    integrates from motion onset differ by exactly this."""

    u: np.ndarray
    w: np.ndarray
    sp: np.ndarray
    sp_cmd: np.ndarray
    dead_t: np.ndarray

    @classmethod
    def at(cls, shape: tuple[int, ...], u0: float, dtype=FLOAT) -> WristState:
        full = np.full(shape, u0, dtype)
        return cls(
            u=full.copy(),
            w=np.zeros(shape, dtype),
            sp=full.copy(),
            sp_cmd=full.copy(),
            dead_t=np.zeros(shape, dtype),
        )

    def copy(self) -> WristState:
        return WristState(
            self.u.copy(), self.w.copy(), self.sp.copy(), self.sp_cmd.copy(), self.dead_t.copy()
        )

    def command(self, u_sp: np.ndarray, p: WristParams) -> None:
        changed = u_sp != self.sp_cmd
        self.dead_t[...] = np.where(changed, p.deadtime, self.dead_t)
        self.sp_cmd[...] = u_sp

    def advance(self, dt: float, p: WristParams) -> None:
        self.dead_t -= dt
        self.sp[...] = np.where(self.dead_t <= 0.0, self.sp_cmd, self.sp)
        self.u, self.w = step(self.u, self.w, self.sp, dt, p)

    def at_target(self, p: WristParams) -> np.ndarray:
        return np.abs(self.u - self.sp_cmd) <= p.tolerance

    def deployed(self, p: WristParams) -> np.ndarray:
        """On the floor. The arm rests at u_bottom = 0.005, not at the commanded 0.000."""
        return self.u <= p.u_bottom + p.tolerance

    def stowed(self, p: WristParams) -> np.ndarray:
        return self.u >= p.u_top - p.tolerance

    def trench_safe(self, p: WristParams) -> np.ndarray:
        return self.u <= p.u_trench_safe

    def encoder_raw(self) -> np.ndarray:
        """What the robot code reads: rotations on [0, 1) with the wrap boundary INSIDE
        the bottom plateau, so a raw 0.998 is slightly PAST fully-down."""
        return np.mod(self.u, 1.0)


def hold_current(u: np.ndarray, w: np.ndarray, p: WristParams) -> np.ndarray:
    """Wrist stator current, in amps.

    Raising is current-limited by construction, so a rise draws the 20 A smart limit (this
    is not a modelling choice: 48-54% of BOTTOM->MIDDLE samples sit at 20-22 A with a
    commanded duty of 0.12-0.13). Holding is gravity: the torque scales as cos(2*pi*u), and
    the constant is pinned by the MIDDLE hold, the only pose where the arm hangs in free
    space. BOTTOM and TOP both rest on a hard stop that takes the load, which is why they
    draw 0.3 A and 2.6 A instead of the 11.7 A and -6.2 A the gravity term alone predicts.
    """
    i_grav = (p.hold_i_mid_a / np.cos(_TWO_PI * p.u_mid)) * np.cos(_TWO_PI * u)
    i = np.where(
        w > _SETTLE_W,
        p.current_limit_a,
        np.clip(i_grav, 0.0, p.current_limit_a),
    )
    on_bottom = u <= p.u_bottom + p.tolerance
    on_top = u >= p.u_top - p.tolerance
    moving = np.abs(w) > _SETTLE_W
    i = np.where(on_bottom & ~moving, p.hold_i_bottom_a, i)
    return np.where(on_top & ~moving, p.hold_i_top_a, i)


def transit(u0: float, u_sp: float, p: WristParams, dt: float = 0.002) -> tuple[float, float]:
    """(motion duration, peak rate) for one move, integrated from rest with no dead time.

    Duration is first-motion to last-motion, which is what `scripts/mechanism/
    wrist_dynamics.py` segments out of the logs; settle and 10-90% rise are different
    statistics and are NOT interchangeable with it (docs/mechanism_parameters.md §1.4).
    """
    u = np.asarray(float(u0))
    w = np.asarray(0.0)
    sp = np.asarray(float(u_sp))
    t = last = peak = 0.0
    while t < 6.0:
        u, w = step(u, w, sp, dt, p)
        t += dt
        wv = float(w)
        if abs(wv) > _SETTLE_W:
            last = t
        if abs(wv) > abs(peak):
            peak = wv
    return last, peak


def time_to_cross(
    u0: float, u_sp: float, u_cross: float, p: WristParams, dt: float = 0.002
) -> float:
    """Seconds from COMMAND (dead time included) until `u` first crosses `u_cross`.

    This is the trench safety timing, and it must be recomputed whenever `u_mid` is
    randomized: the descent decelerates into its target, so the closer MIDDLE sits to
    u_safe the later the crossing (0.48 s to a MIDDLE of 0.11, 0.57 s to 0.16).
    """
    u = np.asarray(float(u0))
    w = np.asarray(0.0)
    sp = np.asarray(float(u0))
    down = u_sp < u0
    t = 0.0
    while t < 6.0:
        t += dt
        if t >= p.deadtime:
            sp = np.asarray(float(u_sp))
        u, w = step(u, w, sp, dt, p)
        if (float(u) <= u_cross) if down else (float(u) >= u_cross):
            return t
    return float("inf")
