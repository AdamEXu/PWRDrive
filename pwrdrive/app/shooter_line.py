"""What our shooter is doing, in one plain line: scoring, passing or holding, and why."""

from __future__ import annotations

import math

from pwrdrive.fsd import shifts

SAID_TICKS = 50  # after a shot during which it is still told
SHORT_WAIT = 15  # ticks: the turret and the wheels often need less, and nobody reads that fast
WHY = {
    "roof": "under the trench roof, drive out",
    "line": "too close to our zone to pass, drive into it or further out",
    "hub": "a hub is in the way, drive to the side",
    "close": "too close to our zone to pass, drive into it or further out",
    "far": "too far away to pass, drive closer to our zone",
    "aim": "the turret is still turning",
    "stray": "the turret and wheels are not ready for a pass yet",
    "spinup": "the wheels are speeding up",
}
PLACE = ("roof", "line", "hub", "close", "far")


class ShooterLine:
    def __init__(self, sim, robot: int):
        self.sim, self.robot = sim, robot
        self.side = 0 if sim.robot_alliance_names[robot] == "red" else 1
        self.reset()

    def reset(self) -> None:
        self._left, self._waited = -(10**9), 0

    def line(self, state, pulled: bool, running: bool) -> str | None:
        """`pulled`: the driver, or self-driving, wants the next balls shot. `running`: what is
        inside leaves by itself. Call once per tick."""
        now, i = self.sim.shooting.aiming, self.robot
        inside, tick = int(state.robot_hopper[i]), int(state.tick)
        if state.robot_shot_exit[i]:
            self._left = tick
        self._waited = self._waited + 1 if now.held and running else 0
        if int(state.match.match_state) == 3 or not (running or pulled):
            return None
        if inside and (now.blocked or self._waited > SHORT_WAIT):
            balls = "1 ball" if inside == 1 else f"{inside} balls"
            return f"HOLDING {balls}: {WHY[now.blocked or now.held]}"
        shooting = inside > 0 or tick - self._left < SAID_TICKS
        if not (shooting or pulled):
            return None
        if now.blocked and not shooting:
            return f"CANNOT SHOOT FROM HERE: {WHY[now.blocked]}"
        if not now.home:
            why = "outside our zone a shot at the hub is illegal"
            return f"{'PASSING' if shooting else 'READY TO PASS'} to our side: {why}"
        if shifts.pays(state.match, self.side, now.flight):
            return "SCORING in our hub" if shooting else "READY TO SCORE in our hub"
        left = math.ceil(shifts.hub(state.match, self.side).left)
        return f"SHOOTING at our hub, but it is off: no points for {left} s"
