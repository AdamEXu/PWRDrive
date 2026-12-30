"""Plays 90 s of a match with self-driving and records its `/dash` feed to a wpilog, with the times
of what happened in it beside it as text.

uv run python -m scripts.record_fsd_feed OUT.wpilog

As in the app, the learned strategist v4 drives, on configs/battleroom-v4.toml. The hand-written
planner drives with `--strategist handwritten` or without v4's files, on battleroom-boxes.toml.
`--strategist v4.0` is v4 with its first ball map.

A scripted person holds a made-up flightstick, which goes through the real source and the real
trim wheel decoder. The clock is virtual: 20 ms a tick, however long the tick takes.
"""

from __future__ import annotations

import sys

from pwrdrive.fsd import v4_files

if __name__ == "__main__" and v4_files.v4_drives(["--fsd", *sys.argv[1:]]):
    v4_files.one_blas_thread()

import argparse
import math
from pathlib import Path

import ntcore
import numpy as np

from pwrdrive.app.cli import (
    _auto_human_drive_mask,
    _build_auton_sources,
    _build_sources,
    _controls_from_sources,
)
from pwrdrive.config.loader import load_config
from pwrdrive.config.models import Config, ControlSource
from pwrdrive.control.flightstick import WHEEL, FlightstickSource
from pwrdrive.control.stick import Sample
from pwrdrive.core.sim import Sim, State
from pwrdrive.dash_sim import contract as c
from pwrdrive.dash_sim import record
from pwrdrive.fakerobot.dash_feed import DashFeed
from pwrdrive.fsd.strategist import Strategist
from pwrdrive.fsd.switch import MakePilot, Switch, hand_written

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TICK_US = 20_000
START_US = 1_000_000_000
REPORT_MS = 5
MS = 1_000_000
LAP = ((13.6, 2.4), (9.6, 2.4), (8.3, 5.67), (13.6, 5.67))
REACHED_M = 0.6
SMOOTH = 0.12  # of the way to where the hand wants the stick, per tick


class MadeUpStick:
    """What `FlightstickSource` asks of a `StickReader`, four reports a tick. `press` holds the
    trim wheel down for some ticks from the next one on."""

    def __init__(self) -> None:
        self.now, self.reports = 1_000_000 * MS, 0
        self.axes = [0.0] * 8
        self.held = 0
        self.new: list[Sample | None] = []
        self.newest: Sample | None = None

    def clock(self) -> int:
        return self.now

    def latest(self) -> Sample | None:
        return self.newest

    def take(self) -> list[Sample | None]:
        out, self.new = self.new, []
        return out

    def press(self, ticks: int = 3) -> None:
        self.held = ticks

    def report(self, down: bool, after_ms: float = REPORT_MS) -> None:
        self.now += round(after_ms * MS)
        self.newest = Sample(self.now, tuple(self.axes), int(down) << WHEEL)
        self.new.append(self.newest)
        self.reports += 1

    def tick(self) -> None:
        for _ in range(4):
            self.report(self.held > 0)
        self.held = max(self.held - 1, 0)


class Match:
    """The app's loop without its window: our robot on the made-up stick, `Switch` and `DashFeed`
    called in the app's order."""

    def __init__(self, config: Config, inst: ntcore.NetworkTableInstance | None = None, *,
                 fsd: bool = True, boot: int | None = None, out: Path | None = None,
                 robots_truth: bool = False, make_pilot: MakePilot = hand_written):  # fmt: skip
        if fsd:
            us = next(i for i, r in enumerate(config.robots) if r.control == ControlSource.HUMAN)
            shooting = config.shooting.model_copy(update={"manual_fire": True, "legal_robot": us})
            config = config.model_copy(update={"shooting": shooting})
        self.config, self.sim = config, Sim(config)
        self.state: State = self.sim.reset(config.seed)
        self.us = next(i for i, r in enumerate(config.robots) if r.control == ControlSource.HUMAN)
        self.red = self.sim.robot_alliance_names[self.us] == "red"
        self.stick = MadeUpStick()
        self.source = FlightstickSource(config.robot_params, self.stick, red=self.red)
        self.sources = _build_sources(config, keyboard=self.source)
        self.autons = _build_auton_sources(config)
        self.human_in_auto = _auto_human_drive_mask(config, self.sources)
        self.switch = Switch(self.sim, self.us, make_pilot) if fsd else None
        self.now = START_US
        self.feed = None
        if inst is not None:
            self.feed = DashFeed(inst, self.sim, now=lambda: self.now, boot=boot, record=out,
                                 driver=self.switch, robots_truth=robots_truth)  # fmt: skip
        self.said: list[tuple[int, str]] = []

    def tick(self) -> State:
        self.stick.tick()
        controls = _controls_from_sources(
            self.sources, self.state, self.config.num_robots, self.autons, self.human_in_auto
        )
        if self.switch is not None:
            self.switch.apply(controls, self.state, self.source)
        self.state = self.sim.step(controls)
        if self.switch is not None:
            self.switch.settle(self.state)
            self.said += [(self.now, text) for text in self.switch.said]
            self.switch.said.clear()
        if self.feed is not None:
            self.feed.publish(self.state, self.human_in_auto)
        self.now += TICK_US
        return self.state

    def reset(self) -> None:
        self.state = self.sim.reset(self.config.seed)
        if self.switch is not None:
            self.switch.reset()


class Driver:
    """A person's hand: laps through the neutral zone, over the bumps, the stick never jumping."""

    def __init__(self, match: Match):
        self.m, self.corner = match, 0
        self.hand = np.zeros(3)

    def tick(self, driving: bool) -> None:
        m, want = self.m, np.zeros(3)
        if driving:
            x, y = map(float, m.state.robot_pose[m.us, :2])
            gx, gy = LAP[self.corner]
            if math.hypot(gx - x, gy - y) < REACHED_M:
                self.corner = (self.corner + 1) % len(LAP)
            way = math.atan2(gy - y, gx - x)
            side = -1.0 if m.red else 1.0
            want[:] = side * 0.8 * math.cos(way), side * 0.8 * math.sin(way), 0.12
        self.hand += SMOOTH * (want - self.hand)
        m.stick.axes[1], m.stick.axes[0], m.stick.axes[2] = (-v for v in self.hand)


START_S, TELEOP_S = 5.0, 28.0
SCRIPT = {
    "engage": (37.98, 38.18),  # the two presses of the trim wheel
    "takeover": 68.4,
    "engage again": (75.98, 76.18),
    "cancel": 84.0,
}
END_S = 90.0


def play(match: Match, tick_done=lambda _k: None, seconds: float = END_S) -> None:
    driver = Driver(match)
    at = lambda s: round(s / c.LOOP_S)  # noqa: E731
    presses = {at(s) for s in (*SCRIPT["engage"], *SCRIPT["engage again"], SCRIPT["cancel"])}
    for k in range(at(seconds)):
        if k == at(START_S):
            match.sim.start_match()
        if k in presses:
            match.stick.press()
        t = k * c.LOOP_S
        driver.tick(TELEOP_S < t < 37.0 or SCRIPT["takeover"] <= t < 75.0)
        match.tick()
        tick_done(k)


def events(path: Path) -> list[str]:
    """What the recording itself says happened, seconds from its first `/dash/state`."""
    log = record.read(path)
    states = [(t, c.unpack_state(v)[0]) for t, v in log["NT:" + c.STATE].records]
    fsd = log["NT:" + c.FSD].records
    start = states[0][0]
    rows = [(t, f"/dash/state drive = {c.Drive(d).name}") for t, d in states]
    for t, v in fsd:
        f = c.unpack_fsd(v)
        rows.append((t, f"/dash/fsd status {c.Status(f.status).name}, trip {c.Trip(f.trip).name}, "
                        f"offense {f.offense}, ended {c.Ended(f.ended).name}"))  # fmt: skip
    paths = [(t, len(v) // c.DASH_PATH_POINT.size) for t, v in log["NT:" + c.PATH].records]
    rows += [(t, f"/dash/path first of a run, {n} points") for (t, n), (_, was) in
             zip(paths, [(0, 0), *paths], strict=False) if n and not was]  # fmt: skip
    rows += [(t, "/dash/path empty") for (t, n), (_, was) in
             zip(paths, [(0, 1), *paths], strict=False) if was and not n]  # fmt: skip
    periods, last = [], None
    for t, v in log["NT:" + c.CLOCK].records:
        period = c.unpack_clock(v)[0]
        if period != last:
            periods.append((t, f"/dash/clock period = {c.Period(period).name}"))
        last = period
    return [f"{(t - start) / 1e6:7.2f} s  {t:>13d} us  {text}"
            for t, text in sorted(rows + periods, key=lambda r: r[0])]  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--seconds", type=float, default=END_S)
    v4_files.add_options(p)
    args = p.parse_args()
    folder = v4_files.folder_of(args)
    config = CONFIGS / f"battleroom-{'v4' if v4_files.usable(folder) else 'boxes'}.toml"
    version = v4_files.version_of(args)
    make_pilot = Strategist(folder, version) if folder is not None else hand_written
    ntcore._setNow(START_US)  # for what ntcore stamps itself, like the start of a log entry
    inst = ntcore.NetworkTableInstance.create()
    match = Match(load_config(config), inst, out=args.out, make_pilot=make_pilot)
    for line in getattr(make_pilot, "said", ()):
        print(line)
    try:
        play(match, lambda _k: ntcore._setNow(match.now), args.seconds)
    finally:
        match.feed.close()
        ntcore.NetworkTableInstance.destroy(inst)
    lines = [
        f"{args.out.name}: {args.seconds:g} s of {config.name}, dash/1.3, "
        f"boot_id {match.feed.boot}, caps {match.feed.caps}",
        "Seconds from the first /dash/state value, NT timestamp, what changed:",
        *events(args.out),
    ]
    args.out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
