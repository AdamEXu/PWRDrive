"""Drives the MuJoCo sim headless with six robots and records its `/dash` feed to a wpilog.

uv run python -m scripts.record_dash_feed OUT.wpilog [--seconds 30] [--port N]

Our robot laps the field over the bumps in HUMAN drive while the five others play by their
scripts. Box build, real time, starting where TELEOP does.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable
from pathlib import Path

import ntcore

from pwrdrive.app.cli import _build_auton_sources, _build_sources, _controls_from_sources
from pwrdrive.config.loader import load_config
from pwrdrive.config.models import Config
from pwrdrive.config.models import ControlSource as Source
from pwrdrive.core.match import TICK_HZ
from pwrdrive.core.sim import Sim, State
from pwrdrive.fakerobot.dash_feed import TELEOP
from pwrdrive.fakerobot.nt_server import FakeRobotNTServer

BATTLEROOM = Path(__file__).resolve().parents[1] / "configs" / "battleroom.toml"
LAP = ((13.6, 2.4), (3.0, 2.4), (3.0, 5.67), (13.6, 5.67))
REACHED_M = 0.5
TURN = 0.6  # rad/s
TICK_US = 1_000_000 // TICK_HZ


def six_robots() -> Config:
    config = load_config(BATTLEROOM)
    robots = tuple(
        r if r.control == Source.HUMAN else r.model_copy(update={"control": Source.SCRIPTED})
        for r in config.robots
    )
    return config.model_copy(
        update={
            "robots": robots,
            "render": config.render.model_copy(update={"meshes": False}),
            "fuel": config.fuel.model_copy(
                update={"pool_size": 120, "depot_count": 12, "chute_count": 12, "preload": 3}
            ),
        }
    )


class Session:
    """A match whose human robot stands still in AUTO, then follows LAP."""

    def __init__(self, config: Config) -> None:
        self.config, self.sim = config, Sim(config)
        self.state = self.sim.reset(config.seed)
        self.sources = _build_sources(config, keyboard=None)
        self.autons = _build_auton_sources(config)
        self.us = next(i for i, r in enumerate(config.robots) if r.control == Source.HUMAN)
        self.corner = 0
        self.sim.start_match()

    def step(self) -> State:
        controls = _controls_from_sources(
            self.sources, self.state, self.config.num_robots, self.autons
        )
        teleop = self.state.match.match_state >= TELEOP
        controls.chassis[self.us] = self._lap() if teleop else (0.0, 0.0, 0.0)
        self.state = self.sim.step(controls)
        return self.state

    def _lap(self) -> tuple[float, float, float]:
        x, y = map(float, self.state.robot_pose[self.us, :2])
        gx, gy = LAP[self.corner]
        if math.hypot(gx - x, gy - y) < REACHED_M:
            self.corner = (self.corner + 1) % len(LAP)
            gx, gy = LAP[self.corner]
        speed, bearing = self.config.robot_params.max_vel, math.atan2(gy - y, gx - x)
        return speed * math.cos(bearing), speed * math.sin(bearing), TURN

    def to_teleop(self) -> None:
        while self.state.match.match_state < TELEOP:
            self.step()


def realtime(ticks: int, tick: Callable[[int], None]) -> int:
    """``tick(deadline)`` at 50 Hz; ``deadline`` is the NT time it is due. Returns the late ones."""
    start, late = ntcore._now(), 0
    for k in range(ticks):
        deadline = start + k * TICK_US
        wait = deadline - ntcore._now()
        late += wait < -TICK_US
        if wait > 0:
            time.sleep(wait / 1e6)
        tick(deadline)
    return late


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--port", type=int, default=5899)
    args = p.parse_args()

    session = Session(six_robots())
    session.to_teleop()
    server = FakeRobotNTServer(session.sim, port=args.port, dash=True, dash_record=args.out)
    server.start()

    def tick(deadline: int) -> None:
        state = session.step()
        server.dash.now = lambda: deadline
        server.publish(state)

    try:
        late = realtime(round(args.seconds * TICK_HZ), tick)
    finally:
        server.close()
    print(f"{args.out}: {args.seconds:g} s, {late} ticks more than one tick late")


if __name__ == "__main__":
    main()
