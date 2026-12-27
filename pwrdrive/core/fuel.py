"""Fixed fuel pool state machine (DESIGN §3.6).

The MJCF body pool is fixed at compile time (`fuel.pool_size`, default 504). Fuel is
never created or destroyed at runtime — balls transition through states:

    IN_PLAY       free body on the field
    HOPPERED      in a robot's FLOW-THROUGH PATH (owner = robot). The enum value is kept
                  for wire/schema stability, but there is no hopper: the real robot has a
                  flow-through "intestine" that intakes then immediately shoots (mechanism
                  rebuild, Adam's spec). See intake.py for the transit/jam/auto-fire model.
    IN_FLIGHT     abstracted shot in the air (owner = shooter; arrival scheduling in shooting)
    CHUTE_QUEUED  outpost chute reservoir, fed onto the field by a scripted policy

DEPOT staging and robot preloads are not distinct states: depot balls are IN_PLAY
initial placements inside the depot tray; preloads start HOPPERED (see reset()).

Parking mechanism (the "physically inert AND cheap" requirement)
----------------------------------------------------------------
Parked balls (HOPPERED / IN_FLIGHT / CHUTE_QUEUED) are teleported to a fixed
out-of-play grid below the carpet plane (model.parking_pos), their velocity zeroed,
their contacts disabled by zeroing geom contype/conaffinity, and gravity cancelled
exactly with body_gravcomp = 1. Chosen over the alternatives because:

  * contype/conaffinity = 0 removes the ball from broadphase entirely — parked balls
    contribute ZERO contacts, so solver cost is independent of the parked count.
  * gravcomp cancels gravity with the same m*g the pipeline applies, so a parked
    ball's qacc is exactly zero: qpos/qvel stay bit-identical forever with no
    per-tick maintenance writes. This preserves the §3.1 bit-determinism contract
    (the mutation sequence is a pure function of seed + controls).
  * Welds can't be created at runtime in MuJoCo, and mocap bodies can't be converted
    back into free dynamic bodies — both would require pre-allocating constraints
    that cost solver time even when unused.

Parked balls still carry 6 dof of trivial diagonal integration; at 504 balls that is
noise next to contact solving. The parking grid sits below the floor plane so no
camera (top-down now, robot cams in step 5) ever sees parked balls.

Stable ids: ball id == pool index for the whole session; the id -> initial-placement
mapping is a pure function of config (see reset()), so recordings are fixed-width.

RNG contract (DESIGN §3.1): every draw comes from the single injected numpy
Generator, in documented call order — reset(): depot-blue jitter, depot-red jitter,
neutral-zone jitter (one uniform(size=(n,2)) each); runtime: chute-release velocity
jitter per released ball. Capture/extake draws are documented in intake.py.

Purity: mujoco + numpy + config only.
"""

from __future__ import annotations

import enum
import math

import mujoco
import numpy as np

from pwrdrive.config.models import Config
from pwrdrive.core.model import FieldData, parking_pos


class FuelState(enum.IntEnum):
    """Fuel state enum (DESIGN §3.2/§3.6). Values are the recorded wire format."""

    IN_PLAY = 0
    HOPPERED = 1
    IN_FLIGHT = 2
    CHUTE_QUEUED = 3


# Legal transitions (DESIGN §3.6). Anything else is a programming error and raises.
_LEGAL: frozenset[tuple[FuelState, FuelState]] = frozenset(
    {
        (FuelState.IN_PLAY, FuelState.HOPPERED),  # intake capture
        (FuelState.HOPPERED, FuelState.IN_PLAY),  # extake
        (FuelState.HOPPERED, FuelState.IN_FLIGHT),  # abstracted shot (step 3)
        (FuelState.IN_FLIGHT, FuelState.IN_PLAY),  # hub recirculation (step 3)
        (FuelState.CHUTE_QUEUED, FuelState.IN_PLAY),  # human-player chute feed
        (FuelState.IN_PLAY, FuelState.CHUTE_QUEUED),  # left the field -> human player
        (FuelState.IN_PLAY, FuelState.IN_FLIGHT),  # loose ball into a hub's opening
    }
)

_QUAT_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

# Contact margin that switches an explicit robot<->ball pair off. MuJoCo only emits a contact
# when the narrowphase distance is below the margin, and the deepest a 0.075 m ball can sit
# inside a 0.9144 m robot box is ~0.53 m, so a metre of required penetration is unreachable.
_PAIR_OFF_MARGIN = -1.0


class FuelTransitionError(RuntimeError):
    """Raised on an illegal fuel state transition."""


class FuelSystem:
    """Owns the fuel pool: staging, state machine, parking, physical activation.

    Array-oriented over the pool (no per-ball Python objects); MuJoCo handles are
    resolved once at construction. One instance per Sim.
    """

    def __init__(self, model: mujoco.MjModel, config: Config, field: FieldData):
        self._model = model
        self._config = config
        self._field = field
        self._n_robots = config.num_robots
        self._pool = config.fuel.pool_size
        self._radius = config.fuel.diameter / 2.0

        # Resolve MuJoCo addresses; fuel joints are contiguous (model.py adds them
        # last), which lets state extraction be a single reshape.
        self._geom_ids = np.empty(self._pool, dtype=np.int32)
        self._body_ids = np.empty(self._pool, dtype=np.int32)
        for b in range(self._pool):
            self._geom_ids[b] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fuel{b}_geom")
            self._body_ids[b] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"fuel{b}")
        jid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "fuel0_free")
        self._qpos0 = int(model.jnt_qposadr[jid0])
        self._dof0 = int(model.jnt_dofadr[jid0])
        if self._pool > 1:
            jid_last = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"fuel{self._pool - 1}_free"
            )
            expected = self._qpos0 + 7 * (self._pool - 1)
            if int(model.jnt_qposadr[jid_last]) != expected:
                raise RuntimeError("fuel joints are not contiguous in qpos")

        # Pool state arrays (the recording-facing truth).
        self.state = np.full(self._pool, FuelState.IN_PLAY, dtype=np.uint8)
        self.owner = np.full(self._pool, -1, dtype=np.int16)
        # Per-robot flow-through PATH: FIFO of ball ids, front (index 0, nearest the turret)
        # to back (the intake mouth). Bounded by mechanism.path_capacity. The IntakeSystem
        # owns the per-ball transit/jam substate; FuelSystem only owns the FIFO + wire state.
        # (Attribute kept named ``hoppers`` for internal-call stability; there is no hopper —
        # HOPPERED means "in the path", mechanism rebuild.)
        self.hoppers: list[list[int]] = [[] for _ in range(self._n_robots)]
        # Per-outpost chute reservoirs (0 = blue end, 1 = red end): FIFO ball ids.
        self.chutes: list[list[int]] = [[], []]

        # Stable parking poses per ball id.
        self._park = np.array([parking_pos(b) for b in range(self._pool)])

        # The MJCF declares an explicit robot_box <-> fuel_geom contact pair per (robot, ball)
        # to soften the 265:1 mass ratio (model.py). Explicit pairs BYPASS contype filtering,
        # so zeroing contype does not take a ball out of the physics — which used to be
        # harmless (parked balls sat metres below the carpet) and no longer is, because a
        # HOPPERED ball now rides INSIDE its robot's collision box. Driving those pairs'
        # margin far negative is the per-pair equivalent of contype 0: a contact would need a
        # metre of penetration to be generated at all.
        self._ball_of_geom = {int(g): b for b, g in enumerate(self._geom_ids)}
        self._pairs: list[list[int]] = [[] for _ in range(self._pool)]
        for p in range(model.npair):
            for g in (int(model.pair_geom1[p]), int(model.pair_geom2[p])):
                if g in self._ball_of_geom:
                    self._pairs[self._ball_of_geom[g]].append(p)
        self._pair_margin0 = np.array(model.pair_margin, copy=True)

    # -- address helpers ---------------------------------------------------------------

    def qpos_slice(self, ball: int) -> slice:
        a = self._qpos0 + 7 * ball
        return slice(a, a + 7)

    def dof_slice(self, ball: int) -> slice:
        a = self._dof0 + 6 * ball
        return slice(a, a + 6)

    @property
    def pool_size(self) -> int:
        return self._pool

    @property
    def model(self) -> mujoco.MjModel:
        """The compiled model this pool lives in. This system owns every runtime mutation of
        it that concerns fuel (contype, gravcomp, robot-ball pair margins), so it is also the
        handle callers use when they need to realize fuel qpos writes."""
        return self._model

    def positions(self, data: mujoco.MjData) -> np.ndarray:
        """(P, 3) ball positions straight from qpos (parked balls -> parking pose)."""
        return data.qpos[self._qpos0 : self._qpos0 + 7 * self._pool].reshape(self._pool, 7)[:, :3]

    @property
    def ball_bodies(self) -> np.ndarray:
        return self._body_ids

    def velocities(self, data: mujoco.MjData) -> np.ndarray:
        """(P, 3) ball linear velocities from qvel (parked balls -> zeros)."""
        return data.qvel[self._dof0 : self._dof0 + 6 * self._pool].reshape(self._pool, 6)[:, :3]

    def hopper_counts(self) -> np.ndarray:
        """(N,) count of balls currently in each robot's flow-through path (the ``robot_hopper``
        State field; name kept for schema stability — it is a path-occupancy count now)."""
        return np.array([len(h) for h in self.hoppers], dtype=np.int16)

    # -- physical park / activate primitives -------------------------------------------

    def _park_ball(self, data: mujoco.MjData, ball: int) -> None:
        """Make a ball physically inert at its stable parking slot (see module doc)."""
        q = self.qpos_slice(ball)
        data.qpos[q.start : q.start + 3] = self._park[ball]
        data.qpos[q.start + 3 : q.stop] = _QUAT_IDENTITY
        data.qvel[self.dof_slice(ball)] = 0.0
        gid = self._geom_ids[ball]
        self._model.geom_contype[gid] = 0
        self._model.geom_conaffinity[gid] = 0
        self._model.body_gravcomp[self._body_ids[ball]] = 1.0
        self._model.pair_margin[self._pairs[ball]] = _PAIR_OFF_MARGIN

    def _activate_ball(
        self,
        data: mujoco.MjData,
        ball: int,
        pos: np.ndarray,
        vel: np.ndarray | None = None,
    ) -> None:
        """Return a ball to physical play at `pos` (world), optional linear velocity."""
        q = self.qpos_slice(ball)
        data.qpos[q.start : q.start + 3] = pos
        data.qpos[q.start + 3 : q.stop] = _QUAT_IDENTITY
        d = self.dof_slice(ball)
        data.qvel[d] = 0.0
        if vel is not None:
            data.qvel[d.start : d.start + 3] = vel
        gid = self._geom_ids[ball]
        self._model.geom_contype[gid] = 1
        self._model.geom_conaffinity[gid] = 1
        self._model.body_gravcomp[self._body_ids[ball]] = 0.0
        pairs = self._pairs[ball]
        self._model.pair_margin[pairs] = self._pair_margin0[pairs]

    # -- state machine ------------------------------------------------------------------

    def _transition(self, ball: int, new: FuelState) -> None:
        old = FuelState(self.state[ball])
        if (old, new) not in _LEGAL:
            raise FuelTransitionError(f"fuel{ball}: illegal transition {old.name} -> {new.name}")
        self.state[ball] = new

    def capture(self, data: mujoco.MjData, ball: int, robot: int) -> None:
        """IN_PLAY -> HOPPERED: intake capture into the flow-through path (mechanism rebuild;
        HOPPERED now means "in the robot's path", not "in a hopper"). Appends to the BACK of
        the path FIFO. Caller enforces path capacity + jam/transit bookkeeping; the guard here
        allows the IntakeSystem's one extra shove slot on a jammed path (see
        ``IntakeSystem._has_room``) and only catches a genuinely runaway caller."""
        if len(self.hoppers[robot]) > self._config.path_limit(robot):
            raise FuelTransitionError(f"robot{robot} path full")
        self._transition(ball, FuelState.HOPPERED)
        self.owner[ball] = robot
        self.hoppers[robot].append(ball)
        self._park_ball(data, ball)

    def extake_front(
        self, data: mujoco.MjData, robot: int, pos: np.ndarray, vel: np.ndarray
    ) -> int:
        """HOPPERED -> IN_PLAY: reverse-eject the FRONTMOST path ball (the Unclog) at pos/vel.
        Returns id. Front = ``hoppers[robot][0]`` (nearest the turret)."""
        if not self.hoppers[robot]:
            raise FuelTransitionError(f"robot{robot} path empty")
        ball = self.hoppers[robot].pop(0)
        self._transition(ball, FuelState.IN_PLAY)
        self.owner[ball] = -1
        self._activate_ball(data, ball, pos, vel)
        return ball

    def extake_back(
        self, data: mujoco.MjData, robot: int, pos: np.ndarray, vel: np.ndarray
    ) -> int:
        """HOPPERED -> IN_PLAY: reverse-eject the ball CLOSEST TO THE MOUTH at pos/vel.
        Returns id. Back = ``hoppers[robot][-1]``.

        This is what the Unclog does. Reversing the feed (`IntakeCommand.java:71-72` for the
        roller, `ContinuousShooter.java:110-112` / `Unclog.java:25` for the index) drives the
        whole column back toward the intake, so the ball nearest the mouth is the one that
        comes out; the ball at the muzzle end would have to travel the entire intestine
        backwards first."""
        if not self.hoppers[robot]:
            raise FuelTransitionError(f"robot{robot} path empty")
        ball = self.hoppers[robot].pop()
        self._transition(ball, FuelState.IN_PLAY)
        self.owner[ball] = -1
        self._activate_ball(data, ball, pos, vel)
        return ball

    # Legacy alias (kept so any external caller of the pre-rebuild name still works).
    extake = extake_front

    def stow(self, data: mujoco.MjData, ball: int) -> None:
        """Put an IN_FLIGHT ball out of sight at its parking slot — it is inside the HUB,
        waiting out the processing delay before it recirculates."""
        self._park_ball(data, ball)

    def drop_in(self, data: mujoco.MjData, ball: int) -> None:
        """IN_PLAY -> IN_FLIGHT: a loose ball that dropped into a hub's opening."""
        self._transition(ball, FuelState.IN_FLIGHT)
        self._park_ball(data, ball)

    def begin_flight(self, robot: int) -> int:
        """HOPPERED -> IN_FLIGHT: the FRONTMOST path ball leaves the muzzle. It keeps the
        contact-free, gravity-compensated parking treatment so it costs the solver nothing,
        but the ShootingSystem writes its qpos along the real arc every tick, so it is a
        visible object the whole way."""
        if not self.hoppers[robot]:
            raise FuelTransitionError(f"robot{robot} path empty")
        ball = self.hoppers[robot].pop(0)
        self._transition(ball, FuelState.IN_FLIGHT)
        return ball

    def recirculate(self, data: mujoco.MjData, ball: int, pos: np.ndarray, vel: np.ndarray) -> None:
        """IN_FLIGHT -> IN_PLAY: hub exit ejection (step 3 picks exit/velocity)."""
        self._transition(ball, FuelState.IN_PLAY)
        self.owner[ball] = -1
        self._activate_ball(data, ball, pos, vel)

    def release_chute(self, data: mujoco.MjData, outpost: int, rng: np.random.Generator) -> int:
        """CHUTE_QUEUED -> IN_PLAY: feed one ball from an outpost chute onto the field
        with a small seeded velocity (2 uniform draws). Returns the ball id."""
        if not self.chutes[outpost]:
            raise FuelTransitionError(f"chute {outpost} empty")
        ball = self.chutes[outpost].pop(0)
        self._transition(ball, FuelState.IN_PLAY)
        self.owner[ball] = -1
        pos, direction = self._chute_exit(outpost)
        speed = 1.0 + 0.4 * rng.uniform(-1.0, 1.0)
        lateral = 0.3 * rng.uniform(-1.0, 1.0)
        vel = np.array(
            [
                direction[0] * speed - direction[1] * lateral,
                direction[1] * speed + direction[0] * lateral,
                0.0,
            ]
        )
        self._activate_ball(data, ball, pos, vel)
        return ball

    def recover_out_of_bounds(self, data: mujoco.MjData) -> list[int]:
        """IN_PLAY -> CHUTE_QUEUED for every ball that has left the field. Returns the ids.

        A ball can genuinely leave: three robots closing on a 504-ball pile lob one over the
        0.508 m guardrail on a clean ballistic arc (measured z = 1.78 m at the crossing), and
        the alliance walls do not enclose the top of the field. Without this the ball stayed
        IN_PLAY forever, sitting outside the field, and the match slowly ran out of game
        pieces -- over a 150 s match that is a scoring economy the real game does not have.
        On a real field it is handed to the human player, so it goes to the chute of the end
        it left from and re-enters through the existing scripted chute policy.

        Draws no random numbers, so an episode where nothing leaves is bit-identical to one
        without this path."""
        pos = self.positions(data)
        margin = self._config.fuel.out_of_bounds_margin
        if margin < 0.0:
            return []
        out = (
            (self.state == FuelState.IN_PLAY)
            & (
                (pos[:, 0] < -margin)
                | (pos[:, 0] > self._field.length + margin)
                | (pos[:, 1] < -margin)
                | (pos[:, 1] > self._field.width + margin)
                | (pos[:, 2] < -margin)
            )
        )
        ids = [int(b) for b in np.flatnonzero(out)]
        if not ids:
            return ids
        # positions() is a VIEW on qpos, and _park_ball rewrites it, so the end each ball
        # left from has to be read before the first park.
        end = (pos[:, 0] >= self._field.length / 2.0).astype(np.int8).copy()
        for ball in ids:
            self._transition(ball, FuelState.CHUTE_QUEUED)
            self.owner[ball] = -1
            self._park_ball(data, ball)
            self.chutes[int(end[ball])].append(ball)
        return ids

    def _chute_exit(self, outpost: int) -> tuple[np.ndarray, np.ndarray]:
        return self._field.chute(outpost, self._radius)

    # -- staging (reset) -----------------------------------------------------------------

    def reset(
        self,
        data: mujoco.MjData,
        rng: np.random.Generator,
        robot_xy: np.ndarray | None = None,
    ) -> None:
        """Deterministic staging per manual.md §4 (p42-43) and DESIGN §3.6.

        Ball id layout (pure function of config -> stable for the session):
            [0, depot)                depot blue      IN_PLAY in the blue tray
            [depot, 2*depot)          depot red       IN_PLAY in the red tray
            [2d, 2d + neutral)        neutral zone    IN_PLAY, staging box, jittered
            [.., + chute)             chute blue      CHUTE_QUEUED (parked)
            [.., + chute)             chute red       CHUTE_QUEUED (parked)
            [.., + preload each)      robot preloads  HOPPERED (owner = robot)

        Preload deviation, stated honestly: DESIGN treats preloads as IN_PLAY initial
        placements, but a preload must be "fully supported by the robot" (manual p43)
        and the v1 robot collider is a solid box — free balls cannot rest on or in it.
        Preloads therefore start HOPPERED (in the hopper, owner = robot), which is the
        physically coherent reading and matches gameplay (8 shots ready in AUTO).

        RNG call order: depot-blue jitter, depot-red jitter, neutral jitter (uniform
        (n,2) each). Chute/preload staging draws nothing.

        robot_xy: (N, 2) robot start positions — neutral-zone lattice cells that
        would overlap a robot footprint are skipped (a robot configured to start in
        the staging box must not compile balls into its collider). Deterministic:
        a pure function of config poses.
        """
        fc = self._config.fuel
        self.state[:] = FuelState.IN_PLAY
        self.owner[:] = -1
        self.hoppers = [[] for _ in range(self._n_robots)]
        self.chutes = [[], []]

        # Re-park EVERYTHING first so repeated resets of one Sim re-baseline the model
        # mutations (contype/gravcomp) identically regardless of prior session state.
        for b in range(self._pool):
            self._park_ball(data, b)

        next_id = 0
        depots = self._field.raw.get("depots", [])
        for depot in depots[:2]:
            ids = range(next_id, next_id + fc.depot_count)
            self._stage_depot(data, depot, list(ids), rng, robot_xy)
            next_id += fc.depot_count

        # Preload is clamped to the flow-through path capacity (a robot can't hold the
        # manual's 8-ball rules ceiling — Adam: "we don't have a hopper"). The un-loaded
        # remainder stages in the neutral zone per the normal staging rules.
        eff_preload = self._config.effective_preload
        n_preload = self._n_robots * eff_preload
        n_neutral = self._pool - 2 * fc.depot_count - 2 * fc.chute_count - n_preload
        neutral_ids = list(range(next_id, next_id + n_neutral))
        self._stage_neutral(data, neutral_ids, rng, robot_xy)
        next_id += n_neutral

        for outpost in (0, 1):
            for b in range(next_id, next_id + fc.chute_count):
                self.state[b] = FuelState.CHUTE_QUEUED
                self.chutes[outpost].append(b)
            next_id += fc.chute_count

        for robot in range(self._n_robots):
            for b in range(next_id, next_id + eff_preload):
                self.state[b] = FuelState.HOPPERED
                self.owner[b] = robot
                self.hoppers[robot].append(b)
            next_id += eff_preload
        assert next_id == self._pool

    def _keep_clear_radius(self) -> float:
        """Distance from a robot's start XY inside which a staged ball would compile into
        its collider: circumradius + ball + jitter headroom."""
        rp = self._config.robot_params
        return (
            math.hypot(rp.bumper_length, rp.bumper_width) / 2.0
            + self._radius
            + self._config.fuel.stage_jitter
            + 0.01
        )

    def _stage_depot(
        self,
        data: mujoco.MjData,
        depot: dict,
        ids: list[int],
        rng: np.random.Generator,
        robot_xy: np.ndarray | None = None,
    ) -> None:
        """Grid-fill the depot tray (24 fits a 6x4 layer at the default pitch), spilling
        into extra layers if configured beyond one layer's capacity.

        Cells inside a robot's start footprint are skipped, exactly as the neutral pile does
        it. Without this a robot configured to start on its own depot compiled the tray
        INSIDE its collision box, where the balls sit behind the intake roller forever: they
        can never be captured (the roller is outboard of them) and never be pushed out (the
        box has no gap), so the robot looks like an intake that simply does not work."""
        fc = self._config.fuel
        cx, cy = depot["center"]
        step_x = step_y = fc.stage_pitch
        spread = fc.stage_jitter
        if "inside" in depot:
            x0, y0, x1, y1 = depot["inside"]
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            cols, rows = int((x1 - x0) / fc.diameter), int((y1 - y0) / fc.diameter)
            step_x = min(step_x, (x1 - x0 - fc.diameter) / max(cols - 1, 1))
            step_y = min(step_y, (y1 - y0 - fc.diameter) / max(rows - 1, 1))
            spread = min(spread, max(min(step_x, step_y) - fc.diameter, 0.0) / 2.0)
        else:
            usable_hx = depot["tray_x"] / 2.0 - depot["curb_thickness"] - self._radius
            usable_hy = depot["tray_y"] / 2.0 - depot["curb_thickness"] - self._radius
            cols = max(int(2 * usable_hx / fc.stage_pitch) + 1, 1)
            rows = max(int(2 * usable_hy / fc.stage_pitch) + 1, 1)
        keep_r = self._keep_clear_radius() if robot_xy is not None and len(robot_xy) else 0.0
        cells = []
        for layer in range((len(ids) + cols * rows - 1) // (cols * rows)):
            z = self._radius + 0.001 + layer * fc.diameter * 0.9
            for r in range(rows):
                for c in range(cols):
                    x = cx + (c - (cols - 1) / 2.0) * step_x
                    y = cy + (r - (rows - 1) / 2.0) * step_y
                    if keep_r and any(
                        math.hypot(x - rx, y - ry) <= keep_r for rx, ry in robot_xy
                    ):
                        continue
                    cells.append((x, y, z))
        if not cells:
            cells = [(cx, cy, self._radius + 0.001)]
        jitter = rng.uniform(-spread, spread, size=(len(ids), 2))
        for k, ball in enumerate(ids):
            x, y, z = cells[k % len(cells)]
            self._activate_ball(data, ball, np.array([x + jitter[k, 0], y + jitter[k, 1], z]))

    def _stage_neutral(
        self,
        data: mujoco.MjData,
        ids: list[int],
        rng: np.random.Generator,
        robot_xy: np.ndarray | None = None,
    ) -> None:
        """Neutral-zone pile: hex lattice inside the 5.23 x 1.83 m staging box centered
        on the field center, filled center-outward so the center line splits the pile
        roughly evenly (manual Fig 6-3: divider removed -> equal halves). Overflow
        beyond one layer stacks a second jittered layer that settles during reset."""
        fc = self._config.fuel
        cx, cy = self._field.center  # box centered on field center; x crosses the line
        half_x = fc.neutral_box_deep / 2.0 - self._radius
        half_y = fc.neutral_box_wide / 2.0 - self._radius
        pitch = fc.stage_pitch
        row_pitch = pitch * math.sin(math.pi / 3.0)

        rows = int(2 * half_x / row_pitch) + 1
        cols = int(2 * half_y / pitch) + 1
        y_base = cy - (cols - 1) / 2.0 * pitch
        cells: list[tuple[float, float]] = []
        for r in range(rows):
            x = cx + (r - (rows - 1) / 2.0) * row_pitch
            # True hex phase: odd rows shift +pitch/2 from the SAME base as even rows
            # (independently re-centering odd rows would cancel the offset and leave
            # adjacent rows only row_pitch < diameter apart -> interpenetration).
            y_off = (pitch / 2.0) if (r % 2) else 0.0
            for c in range(cols):
                y = y_base + y_off + c * pitch
                if abs(y - cy) <= half_y:
                    cells.append((x, y))
        # Skip cells that would compile a ball inside a robot's start footprint
        # (conservative: robot circumradius + ball radius + jitter headroom).
        if robot_xy is not None and len(robot_xy):
            keep_r = self._keep_clear_radius()
            cells = [
                (x, y)
                for x, y in cells
                if all(math.hypot(x - rx, y - ry) > keep_r for rx, ry in robot_xy)
            ]
        # Deterministic center-out fill: distance from the center line first, then
        # distance from the box mid, then coordinates as tiebreak.
        cells.sort(key=lambda p: (round(abs(p[0] - cx), 9), round(abs(p[1] - cy), 9), p))

        layer_cap = len(cells)
        jitter = rng.uniform(-fc.stage_jitter, fc.stage_jitter, size=(len(ids), 2))
        for k, ball in enumerate(ids):
            layer, cell = divmod(k, layer_cap)
            x, y = cells[cell]
            z = self._radius + 0.001 + layer * fc.diameter * 0.95
            self._activate_ball(data, ball, np.array([x + jitter[k, 0], y + jitter[k, 1], z]))
